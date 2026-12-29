/* Illustration of how cocoa finds labels that two datasets share, for docs/aligning.md.

`align` follows cocoa/mapping.py for two datasets with one type and one name in the other dataset per
neuron. tests/test_website.py checks that both give the same result. */

(() => {
"use strict"

const DATASETS = ["hemibrain", "malecns"]
const byName = (a, b) => (a < b ? -1 : a > b ? 1 : 0)

/** The parts of a compound label. See `split` in cocoa/labels.py. */
function split(label) {
  const parts = label.split(",").map(x => x.trim()).filter(Boolean)
  return label.startsWith("(") || label.startsWith("CB.") || parts.some(x => x.length === 1) ? [] : parts
}

/** Names from the other dataset that do not fit the type of a neuron. See `GraphMapper._fitting`. */
function misfits(rows, minShare) {
  const count = test => rows.filter(test).reduce((n, r) => n + r.n, 0)
  return rows.filter(row => {
    if (!row.type || !row.other) return false
    const sameName = r => r.dataset === row.dataset && r.other === row.other && r.type
    const n = count(r => sameName(r) && r.type === row.type)
    const ofType = count(r => r.dataset === row.dataset && r.type === row.type)
    const ofName = count(sameName)
    // Neurons of the types that the name is common for
    const types = [...new Set(rows.filter(sameName).map(r => r.type))].map(t => count(r => sameName(r) && r.type === t))
    const main = types.filter(x => x >= 0.05 * ofName).reduce((sum, x) => sum + x, 0)
    const elsewhere = (Math.max(...types) > ofName / 2 && n < 2) || (main > ofName / 2 && n < ofType / 2)
    const same = `${row.type}_`.startsWith(`${row.other}_`) // "FB4P" is right for "FB4P_a"
    return n < minShare * ofName && (n < minShare * ofType || elsewhere) && !same
  })
}

/** Neurons with the same labels are one node, and labels are the others. */
function makeGraph(rows, ignored) {
  const nodes = new Map(), edges = new Map(), firstIds = new Map(), rowsOf = new Map()
  const connect = (a, b, weight) => {
    const key = a + "\n" + b
    edges.set(key, { a, b, weight: (edges.get(key)?.weight ?? 0) + weight })
  }
  const compounds = new Map()
  let id = 10000
  for (const row of rows) {
    const first = id
    id += row.n
    const labels = [...new Set([row.type, ignored.includes(row) ? "" : row.other].filter(Boolean))].sort(byName)
    if (!labels.length) continue
    const same = JSON.stringify([row.dataset, labels])
    if (!firstIds.has(same)) firstIds.set(same, `group_${row.dataset}:${first}`)
    const group = firstIds.get(same)
    if (!nodes.has(group)) nodes.set(group, { name: group, dataset: row.dataset, size: 0 })
    nodes.get(group).size += row.n
    rowsOf.set(group, [...(rowsOf.get(group) ?? []), row])
    for (const label of labels) {
      nodes.set(label, { name: label })
      connect(group, label, row.n)
      if (label.includes(",")) compounds.set(label, (compounds.get(label) ?? 0) + row.n)
    }
  }
  for (const [label, n] of compounds) for (const part of split(label)) {
    if (!nodes.has(part)) nodes.set(part, { name: part })
    connect(label, part, n)
  }
  return { nodes, edges: [...edges.values()], rowsOf }
}

const part = (G, names) => ({
  nodes: new Map([...names].sort(byName).map(n => [n, G.nodes.get(n)])),
  edges: G.edges.filter(e => names.has(e.a) && names.has(e.b)),
})

function neighborsOf(G) {
  const next = new Map([...G.nodes.keys()].map(n => [n, []]))
  for (const { a, b } of G.edges) { next.get(a).push(b); next.get(b).push(a) }
  return next
}

function sizes(G, names) {
  const n = {}
  for (const name of names) {
    const node = G.nodes.get(name)
    if (node.dataset) n[node.dataset] = (n[node.dataset] ?? 0) + node.size
  }
  return n
}

/** Everything that is connected, whichever datasets it has neurons of. */
function pieces(G) {
  const next = neighborsOf(G), seen = new Set(), found = []
  for (const start of [...G.nodes.keys()].sort(byName)) {
    if (seen.has(start)) continue
    const names = new Set([start])
    for (const n of names) for (const m of next.get(n)) names.add(m)
    names.forEach(n => seen.add(n))
    found.push(part(G, names))
  }
  return found
}

const isShared = G => Object.keys(sizes(G, G.nodes.keys())).length === DATASETS.length

/** Only what is on a shortest path from neurons of one dataset to those of the other. */
function withoutDeadEnds(G) {
  const next = neighborsOf(G), keep = new Set()
  for (const [start, { dataset }] of G.nodes) {
    if (!dataset) continue
    const distance = new Map([[start, 0]]), before = new Map([[start, []]])
    for (const n of distance.keys()) {
      if (n !== start && G.nodes.get(n).dataset) continue // not through other neurons
      for (const m of next.get(n)) {
        if (!distance.has(m)) { distance.set(m, distance.get(n) + 1); before.set(m, []) }
        if (distance.get(m) === distance.get(n) + 1) before.get(m).push(n)
      }
    }
    for (const end of distance.keys()) {
      const other = G.nodes.get(end).dataset
      if (!other || other === dataset) continue
      const way = new Set([end])
      for (const n of way) before.get(n).forEach(m => way.add(m))
      way.forEach(n => keep.add(n))
    }
  }
  return part(G, keep)
}

/** Greedy modularity, down to two communities. The same as in networkx, also for ties. */
function halve(G) {
  const total = G.edges.reduce((sum, e) => sum + e.weight, 0)
  if (!total) return [...G.nodes.keys()].map(n => new Set([n]))
  const q0 = 1 / total, a = new Map(), gain = new Map(), groups = new Map()
  for (const n of G.nodes.keys()) { a.set(n, 0); gain.set(n, new Map()); groups.set(n, new Set([n])) }
  for (const e of G.edges) for (const [u, v] of [[e.a, e.b], [e.b, e.a]]) {
    a.set(u, a.get(u) + e.weight)
    gain.get(u).set(v, e.weight)
  }
  for (const [n, degree] of a) a.set(n, degree * q0 * 0.5)
  for (const [u, row] of gain) for (const [v, w] of row) row.set(v, q0 * w - (a.get(u) * a.get(v) + a.get(u) * a.get(v)))
  while (groups.size > 1) {
    let best = null
    for (const [u, row] of gain) for (const [v, dq] of row) {
      if (!best || dq > best.dq || (dq === best.dq && (byName(u, best.u) || byName(v, best.v)) < 0)) best = { u, v, dq }
    }
    if (!best || (best.dq < 0 && groups.size <= 2)) break
    const { u, v } = best
    const ofU = gain.get(u), ofV = gain.get(v)
    for (const w of new Set([...ofU.keys(), ...ofV.keys()])) {
      if (w === u || w === v) continue
      let dq
      if (ofU.has(w) && ofV.has(w)) dq = ofV.get(w) + ofU.get(w)
      else if (ofV.has(w)) dq = ofV.get(w) - (a.get(u) * a.get(w) + a.get(w) * a.get(u))
      else dq = ofU.get(w) - (a.get(v) * a.get(w) + a.get(w) * a.get(v))
      ofV.set(w, dq)
      gain.get(w).set(v, dq)
    }
    for (const w of ofU.keys()) gain.get(w).delete(u)
    gain.delete(u)
    groups.set(v, new Set([...groups.get(u), ...groups.get(v)]))
    groups.delete(u)
    a.set(v, a.get(v) + a.get(u))
  }
  return [...groups.values()]
}

/** Split in two, again and again, as long as both halves have neurons of both datasets, in similar
 * proportions. */
function splitUp(G) {
  const ratio = n => Math.max(...Object.values(n)) / Math.min(...Object.values(n))
  const whole = sizes(G, G.nodes.keys()), halves = halve(G)
  if (halves.length < 2) return [G]
  for (const half of halves) {
    const n = sizes(G, half), change = ratio(n) / ratio(whole)
    if (Object.keys(n).length < Object.keys(whole).length || !(change >= 1 / 2.5 && change <= 2.5)) return [G]
  }
  return halves.flatMap(half => splitUp(part(G, half)))
}

/** The simplest of the labels, without those that hardly any of the neurons have. */
function nameOf(G) {
  const all = [...G.nodes.values()].filter(n => !n.dataset).map(n => n.name)
  const commas = x => x.split(",").length
  const next = neighborsOf(G), sum = (list, f) => list.reduce((total, x) => total + f(x), 0)
  const having = x => sum(next.get(x), n => G.nodes.get(n).size ?? 0)
  // Neurons with a compound label also count for its parts
  const inCompounds = x => sum(next.get(x).filter(c => !G.nodes.get(c).dataset && commas(c) > commas(x)), having)
  const neurons = new Map(all.map(x => [x, having(x) + inCompounds(x)]))
  const labels = all.filter(x => !neurons.get(x) || neurons.get(x) >= 0.1 * Math.max(...neurons.values()))
  return labels.sort((a, b) => commas(a) - commas(b) || byName(a, b))[0]
}

/** All steps, from rows with `dataset`, the number of neurons `n`, `type`, and name in the `other` dataset. */
function align(rows, minShare = 0.05) {
  const ignored = misfits(rows, minShare)
  const graph = makeGraph(rows, ignored)
  const connected = pieces(graph)
  const usable = connected.filter(isShared)
  const shared = usable.flatMap(G => pieces(withoutDeadEnds(G)).filter(isShared))
  const groups = shared.flatMap(splitUp).map(G => ({ name: nameOf(G), nodes: [...G.nodes.keys()] }))
  return { all: makeGraph(rows, []), ignored, graph, connected, usable, shared, groups }
}

if (typeof module !== "undefined") module.exports = { align }
else globalThis.cocoaAlign = align
})()
