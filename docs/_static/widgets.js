/* What is seen of the interactive tools: <cocoa-align> and <cocoa-builder>. The browser starts them
   wherever they are in a page. The work is done in align.js and builder.js. */

(() => {
"use strict"

function make(create, tag, settings, children) {
  const node = create(tag)
  for (const [key, value] of Object.entries(settings ?? {})) {
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value)
    else if (key in node && typeof value === "boolean") node[key] = value
    else if (value !== null && value !== undefined && value !== false) node.setAttribute(key, value)
  }
  node.append(...children.flat().filter(x => x !== null && x !== undefined && x !== false))
  return node
}
const h = (tag, settings, ...children) => make(t => document.createElement(t), tag, settings, children)
const svg = (tag, settings, ...children) =>
  make(t => document.createElementNS("http://www.w3.org/2000/svg", t), tag, settings, children)

/** Rebuild a part, and return to the control in the same place, for those who use the keyboard. */
function keepFocus(root, rebuild) {
  const all = () => [...root.querySelectorAll("button, select, input, summary")]
  const at = all().indexOf(document.activeElement)
  rebuild()
  if (at >= 0) all()[Math.min(at, all().length - 1)]?.focus()
}

function choice(options, value, change, label) {
  const node = h("select", { onchange: e => change(e.target.value), "aria-label": label },
    options.map(([v, text]) => h("option", { value: v }, text)))
  node.value = value
  return node
}

/* -------------------------------------------------------------------- aligning labels */

const TITLES = { hemibrain: "hemibrain", malecns: "male CNS" }
const hb = (n, type) => ({ dataset: "hemibrain", n, type, other: "" })
const mcns = (n, type, other = "") => ({ dataset: "malecns", n, type, other })
const EXAMPLES = {
  "Different names": [
    hb(2, "Giant Fiber"), hb(4, "FC1A"), hb(3, "FC1B"), hb(5, "FB4P"),
    mcns(2, "DNp01", "Giant Fiber"), mcns(4, "FC1A"), mcns(4, "FC1B"), mcns(3, "FB4P_a", "FB4P"),
    mcns(2, "FB4P_b", "FB4P"), mcns(3, "CB0001"),
  ],
  "Types merged in one dataset": [
    hb(2, "PS008"), hb(2, "PS009"), hb(3, "PS010"), mcns(4, "PS008,PS009"), mcns(3, "PS010"),
  ],
  "Types split in both datasets": [
    hb(2, "PS008"), hb(2, "PS009"), mcns(2, "PS008", "PS008,PS009"), mcns(2, "PS009", "PS008,PS009"),
  ],
  "A mislabelled neuron": [
    hb(30, "LT1"), hb(8, "LC4"), mcns(30, "LT1", "LT1"), mcns(39, "LC4", "LC4"), mcns(1, "LC4", "LT1"),
  ],
}

const FIELDS = { type: "type", other: "hemibrainType" } // the columns of the annotations

const count = (n, what) => `${n} ${what}${n === 1 ? "" : "s"}`
const percent = x => `${(100 * x).toFixed(x < 0.1 ? 1 : 0)}%`

/** What is unusual about the one label that does not fit, with numbers. */
function explainMistake(r, rows, minShare) {
  const row = rows.find(x => x.other && x.type !== x.other && rows.some(y => y.type === x.other && y.other === x.other))
  if (!row) return "None of the labels in this example look like a mistake. All of them are used."
  const same = rows.filter(x => x.other === row.other).reduce((n, x) => n + x.n, 0)
  return `${same} male CNS neurons have the ${FIELDS.other} ${row.other}. Of these, ${same - row.n} have the type ${row.other} ` +
    `and ${row.n} has the type ${row.type} (${percent(row.n / same)}). ` + (r.ignored.length
    ? `This is below the threshold of ${Math.round(100 * minShare)}%, so cocoa considers the label a mistake and ignores it (red).`
    : `This is not below the threshold of ${Math.round(100 * minShare)}%, so the label is used. It connects ${row.other} with ${row.type}.`)
}

const STEPS = [
  ["Build graph", () =>
    "Each circle represents neurons with the same labels. The number gives the neuron count. Lines connect neurons to their " +
    "labels. The small text on a line gives the annotation field that contains the label. Compound labels such as “PS008,PS009” " +
    "are also connected to their parts."],
  ["Ignore mistakes", explainMistake],
  ["Find connected components", r =>
    `The graph has ${count(r.connected.length, "connected component")}. ` + (r.usable.length === r.connected.length
      ? "All of them contain neurons from both datasets."
      : `${r.usable.length} of them contain neurons from both datasets. The others have no match and are not used.`)],
  ["Remove dead ends", () =>
    "Labels that are not on a shortest path between neurons of the two datasets are removed. They do not contribute to the match."],
  ["Split", r =>
    "Each component is split in two by greedy modularity, which keeps strongly connected nodes together. This is repeated as " +
    "long as both halves contain neurons from both datasets in similar proportions. " + (r.groups.length
      ? `The result is ${count(r.groups.length, "shared label")}. A group is named after its simplest label.`
      : "There are no shared labels.")],
]

class Align extends HTMLElement {
  connectedCallback() {
    if (this.started) return
    this.started = true
    this.example = Object.keys(EXAMPLES)[0]
    this.step = 0
    this.minShare = 0.05
    this.build()
  }

  load() {
    this.rows = EXAMPLES[this.example]
    // The threshold only makes a difference for this example
    this.slider.hidden = !this.example.includes("mislabelled")
    this.update()
  }

  build() {
    this.steps = STEPS.map(([name], i) =>
      h("button", { type: "button", onclick: () => { this.step = i; this.update() } }, `${i + 1}. ${name}`))
    this.text = h("p", { class: "cocoa-text", "aria-live": "polite" })
    this.picture = h("div", { class: "cocoa-picture" })
    this.result = h("div")
    const value = h("output", {}, `${Math.round(100 * this.minShare)}%`)
    this.slider = h("label", {}, "Threshold for mistakes (", h("code", {}, "min_share"), ") ", h("input", {
      type: "range", min: 0, max: 20, value: this.minShare * 100,
      oninput: e => { this.minShare = e.target.value / 100; value.textContent = `${e.target.value}%`; this.update() },
    }), value)
    this.replaceChildren(
      h("div", { class: "cocoa-row" },
        h("label", {}, "Example ", choice(Object.keys(EXAMPLES).map(x => [x, x]), this.example, x => {
          this.example = x
          this.load()
        })),
        this.slider),
      h("div", { class: "cocoa-steps", role: "group", "aria-label": "Steps" }, this.steps),
      this.text, this.picture, this.result)
    this.load()
  }

  update() {
    const r = globalThis.cocoaAlign(this.rows, this.minShare)
    this.steps.forEach((b, i) => b.setAttribute("aria-pressed", i === this.step))
    this.text.textContent = STEPS[this.step][1](r, this.rows, this.minShare)
    this.picture.replaceChildren(this.draw(r))
    const neurons = (group, dataset) => {
      const rows = group.nodes.flatMap(n => r.graph.rowsOf.get(n) ?? []).filter(x => x.dataset === dataset)
      const types = new Map()
      for (const x of rows) types.set(x.type || x.other, (types.get(x.type || x.other) ?? 0) + x.n)
      return [...types].map(([type, n]) => `${n} × ${type}`).join(", ")
    }
    this.result.replaceChildren(...(this.step < STEPS.length - 1 || !r.groups.length ? [] : [h("table", {},
      h("thead", {}, h("tr", {}, ["Shared label", ...Object.values(TITLES)].map(x => h("th", {}, x)))),
      h("tbody", {}, r.groups.map(g => h("tr", {}, h("td", {}, h("strong", {}, g.name)),
        Object.keys(TITLES).map(d => h("td", {}, neurons(g, d)))))))]))
  }

  /* Everything keeps its place in all steps, in the order of the final groups. */
  draw(r) {
    const shared = new Set(r.shared.flatMap(p => [...p.nodes.keys()]))
    const blocks = []
    for (const piece of [...r.connected].sort((a, b) => r.usable.includes(b) - r.usable.includes(a))) {
      const groups = r.groups.filter(g => piece.nodes.has(g.nodes[0]))
      const rest = [...piece.nodes.keys()].filter(n => !groups.some(g => g.nodes.includes(n)))
      groups.forEach(g => blocks.push({ piece, group: g, nodes: g.nodes }))
      if (rest.length) blocks.push({ piece, nodes: rest })
    }
    // Labels that only ignored names have are in no piece
    const lost = [...r.all.nodes.values()].filter(n => !n.dataset && !r.graph.nodes.has(n.name)).map(n => n.name)
    if (lost.length) blocks.push({ nodes: lost })

    const at = new Map(), X = { hemibrain: 45, label: 165, compound: 300, malecns: 465 }, HIGH = 42
    let y = 44
    for (const block of blocks) {
      const columns = { hemibrain: [], label: [], compound: [], malecns: [] }
      for (const n of block.nodes) {
        const node = r.graph.nodes.get(n)
        if (node?.dataset) columns[node.dataset].push(...r.graph.rowsOf.get(n))
        else columns[n.includes(",") ? "compound" : "label"].push(n)
      }
      const place = n => columns.label.indexOf(n)
      for (const d of Object.keys(TITLES)) columns[d].sort((a, b) => place(a.type) - place(b.type) || this.rows.indexOf(a) - this.rows.indexOf(b))
      // Compound labels get rows of their own if lines from neurons to other labels would run behind them
      const above = columns.malecns.some(row => [row.type, row.other].some(x => columns.label.includes(x))) ? columns.compound.length : 0
      const most = Math.max(...Object.entries(columns).map(([name, c]) => above && name === "compound" ? 0 : c.length), 1)
      for (const [name, column] of Object.entries(columns)) {
        const first = above && name === "compound" ? 0 : above + (most - column.length) / 2
        column.forEach((n, i) => at.set(n, { x: X[name], y: y + HIGH * (first + i + 0.5) }))
      }
      const bottom = y + HIGH * (above + most)
      Object.assign(block, { top: y, bottom })
      y = bottom + 14
    }

    const shorten = n => n.length > 14 ? n.slice(0, 13) + "…" : n
    const width = n => 16 + 7.4 * shorten(n).length
    const taken = [...at].map(([n, p]) => ({ ...p, wide: typeof n === "string" ? width(n) : 28, high: 24 }))
    /** A line with the name of a field, where the name covers nothing else if possible. */
    const nameLine = (p, q, text, kind) => {
      const wide = 5.2 * text.length, slope = (q.y - p.y) / (q.x - p.x)
      const free = t => {
        const spot = { x: p.x + t * (q.x - p.x), y: p.y + t * (q.y - p.y), wide: wide + 6, high: 11 + Math.abs(slope) * wide }
        return taken.some(o => Math.abs(o.x - spot.x) < (o.wide + spot.wide) / 2 && Math.abs(o.y - spot.y) < (o.high + spot.high) / 2)
          ? null : spot
      }
      const spots = [0.5, 0.45, 0.4, 0.35, 0.3, 0.55, 0.6, 0.25, 0.65, 0.2, 0.7].map(free)
      const spot = spots.find(Boolean) ?? { x: (p.x + q.x) / 2, y: (p.y + q.y) / 2 }
      taken.push(spot)
      // The line has a gap for the name
      const half = (wide / 2 + 3) / Math.hypot(1, slope), side = Math.sign(q.x - p.x) * half
      const part = (x1, y1, x2, y2) => svg("line", { x1, y1, x2, y2, class: kind })
      return [
        part(p.x, p.y, spot.x - side, spot.y - side * slope), part(spot.x + side, spot.y + side * slope, q.x, q.y),
        svg("text", { x: spot.x, y: spot.y, class: `cocoa-field ${kind}`,
          transform: `rotate(${Math.atan(slope) * 180 / Math.PI} ${spot.x} ${spot.y})` }, text),
      ]
    }

    const box = (top, bottom, i, title) => svg("g", { class: `cocoa-box cocoa-box${i % 6}` },
      svg("rect", { x: 4, y: top - 3, width: 502, height: bottom - top + 6, rx: 8 }), title && svg("title", {}, title))
    const boxes = []
    if (this.step === 2 || this.step === 3) {
      r.usable.forEach((piece, i) => {
        const own = blocks.filter(b => b.piece === piece)
        boxes.push(box(own[0].top, own.at(-1).bottom, i))
      })
    } else if (this.step === 4) blocks.filter(b => b.group).forEach((b, i) => boxes.push(box(b.top, b.bottom, i, b.group.name)))

    const inUsable = new Set(r.usable.flatMap(p => [...p.nodes.keys()]))
    const nodeOf = new Map([...r.graph.rowsOf].flatMap(([n, rows]) => rows.map(row => [row, n])))
    const faded = n => (this.step === 2 && !inUsable.has(n)) || (this.step >= 3 && !shared.has(n))
    const groupOf = n => r.groups.findIndex(g => g.nodes.includes(n))
    const line = (from, to, a, b, ignored, fields) => {
      if (!at.has(from) || !at.has(to) || (ignored && this.step > 1)) return null
      const cut = this.step === 4 && groupOf(a) !== groupOf(b)
      const kind = ignored && this.step === 1 ? "cocoa-ignored" : faded(a) || faded(b) || cut ? "cocoa-faded" : ""
      const p = at.get(from), q = at.get(to)
      return fields ? nameLine(p, q, fields, kind) : svg("line", { x1: p.x, y1: p.y, x2: q.x, y2: q.y, class: kind })
    }
    const lines = this.rows.flatMap(row => [...new Set([row.type, row.other].filter(Boolean))].map(label =>
      line(row, label, nodeOf.get(row), label, r.ignored.includes(row) && label === row.other && label !== row.type,
        Object.keys(FIELDS).filter(f => row[f] === label).map(f => FIELDS[f]).join(", "))))
    lines.push(...r.graph.edges.filter(e => !r.graph.nodes.get(e.a).dataset).map(e => line(e.a, e.b, e.a, e.b)))

    const marks = [...at].map(([n, { x, y }]) => {
      if (typeof n !== "string") {
        return svg("g", { class: `cocoa-neurons cocoa-${n.dataset} ${faded(nodeOf.get(n)) ? "cocoa-faded" : ""}` },
          svg("title", {}, `${count(n.n, "neuron")} of ${TITLES[n.dataset]}: ${Object.keys(FIELDS).filter(f => n[f]).map(f => `${FIELDS[f]} ${n[f]}`).join(", ")}`),
          svg("circle", { cx: x, cy: y, r: 14 }), svg("text", { x, y }, n.n))
      }
      const short = shorten(n)
      const wide = width(n)
      const named = this.step === 4 && r.groups.some(g => g.name === n)
      return svg("g", { class: `cocoa-label ${faded(n) ? "cocoa-faded" : ""} ${named ? "cocoa-named" : ""}` },
        svg("title", {}, n), svg("rect", { x: x - wide / 2, y: y - 12, width: wide, height: 24, rx: 5 }),
        svg("text", { x, y }, short))
    })
    const summary = r.groups.map(g => g.name).join(", ") || "none"
    return svg("svg", { viewBox: `0 0 510 ${y}`, role: "img", "aria-label": `Neurons and their labels. Shared labels: ${summary}` },
      [[X.hemibrain, "hemibrain"], [(X.label + X.compound) / 2, "labels"], [X.malecns, "male CNS"]].map(([x, text]) =>
        svg("text", { x, y: 18, class: "cocoa-title" }, text)),
      boxes, lines.flat(), marks)
  }
}

/* ------------------------------------------------------------------- building the code */

const WAYS = { prefix: "type starts with", type: "type is", superclass: "superclass is", ids: "IDs" }
const OUTPUTS = {
  clusters: "Clusters", map: "UMAP embedding", dendrogram: "Dendrogram", table: "Table as a CSV file",
  save: "Save the project", show: "Open in bigclust (browser)",
}

class Builder extends HTMLElement {
  connectedCallback() {
    if (this.started) return
    this.started = true
    this.datasets = [this.fresh("flywire"), this.fresh("malecns")]
    this.sides = true
    this.n = null
    this.outputs = new Set(["clusters", "map", "show"])
    this.build()
  }

  fresh(key) {
    return { key, by: "prefix", value: globalThis.cocoaBuilder.DATASETS[key].example, file: false }
  }

  build() {
    keepFocus(this, () => this.rebuild())
  }

  rebuild() {
    const { DATASETS } = globalThis.cocoaBuilder
    const free = Object.keys(DATASETS).filter(k => !this.datasets.some(d => d.key === k))
    const tick = (text, on, change, type = "checkbox", name = null) => h("label", { class: "cocoa-tick" },
      h("input", { type, name, checked: on, onchange: e => { change(e.target.checked); this.update() } }), " ", text)
    this.code = h("code")
    this.notes = h("ul", { class: "cocoa-notes", "aria-live": "polite" })
    const copy = h("button", { type: "button", onclick: async () => {
      try {
        await navigator.clipboard.writeText(this.code.textContent)
        copy.textContent = "Copied"
      } catch {
        getSelection().selectAllChildren(this.code)
        copy.textContent = "Press Ctrl+C or ⌘C"
      }
      setTimeout(() => { copy.textContent = "Copy" }, 2000)
    } }, "Copy")
    const number = h("input", { type: "number", min: 2, max: 9999, value: this.n ?? 10, "aria-label": "Number of clusters",
      oninput: () => { if (this.n) { this.n = clusters(); this.update() } } })
    const clusters = () => Math.min(9999, Math.max(2, Math.round(+number.value) || 2))

    this.replaceChildren(
      h("fieldset", {}, h("legend", {}, "1. Datasets and neurons"),
        this.datasets.map((d, i) => this.dataset(d, i)),
        free.length > 0 && h("div", {}, choice([["", "Add a dataset…"], ...free.map(k => [k, DATASETS[k].label])], "", k => {
          this.datasets.push(this.fresh(k))
          this.build()
        }, "Add a dataset"))),
      h("fieldset", {}, h("legend", {}, "2. Groups"),
        tick("Split by side", this.sides, on => { this.sides = on }),
        h("p", { class: "cocoa-hint" }, "This effectively gives you two replicates (one per hemisphere) for most datasets.")),
      h("fieldset", {}, h("legend", {}, "3. Results"),
        Object.entries(OUTPUTS).map(([key, text]) => h("div", {},
          tick(text, this.outputs.has(key), on => { this.outputs[on ? "add" : "delete"](key); if (key === "clusters") this.build() }),
          key === "clusters" && this.outputs.has(key) && h("div", { class: "cocoa-indent" },
            h("div", {}, tick("balanced: as small as possible, with neurons from every dataset (and side)", !this.n, () => { this.n = null }, "radio", "cocoa-clusters")),
            h("div", {}, tick("a fixed number: ", !!this.n, () => { this.n = clusters() }, "radio", "cocoa-clusters"), number))))),
      h("div", { class: "cocoa-code" }, h("div", { class: "cocoa-bar" }, h("span", {}, "Your code"), copy), h("pre", {}, this.code)),
      this.notes)
    this.update()
  }

  dataset(d, i) {
    const info = globalThis.cocoaBuilder.DATASETS[d.key]
    const change = (key, value) => { d[key] = value; this.update() }
    const classes = Object.entries(info.classes)
    const ways = Object.entries(WAYS).filter(([way]) => way !== "superclass" || classes.length)
    const remove = h("button", { type: "button", title: "Remove", "aria-label": `Remove ${info.label}`,
      onclick: () => { this.datasets.splice(i, 1); this.build() } }, "×")
    if (d.key === "mine") {
      return h("div", { class: "cocoa-dataset" }, h("strong", {}, info.label), h("span", {}, "a table of neurons and a table of connections"), remove)
    }
    return h("div", { class: "cocoa-dataset" }, h("strong", {}, info.label),
      choice(ways, d.by, way => {
        d.by = way
        d.value = way === "superclass" ? classes[0][0] : way === "ids" ? "" : way === "type" ? info.type : info.example
        this.build()
      }, `How to choose neurons of ${info.label}`),
      d.by === "superclass"
        ? choice(classes.map(([name, n]) => [name, `${name} (${n.toLocaleString("en")})`]), d.value, x => change("value", x), "Superclass")
        : h("input", { value: d.value, "aria-label": `Neurons of ${info.label}`, placeholder: d.by === "ids" ? "10001, 10002" : d.by === "type" ? info.type : info.example,
          oninput: e => change("value", e.target.value) }),
      info.file && choice([["", "connections from the server"], ["file", `from a file (${info.file})`]], d.file ? "file" : "",
        x => change("file", x === "file"), `Connections of ${info.label}`),
      remove)
  }

  update() {
    const { code, notes } = globalThis.cocoaBuilder.writeCode({
      datasets: this.datasets, sides: this.sides, n: this.n, outputs: [...this.outputs],
    })
    // Comments, text and words of Python in colour
    const parts = code.split(/("(?:[^"\\]|\\.)*"|#.*|\b(?:import|from|as|for|in)\b)/)
    this.code.replaceChildren(...parts.map((x, i) => i % 2 === 0 ? x
      : h("span", { class: x[0] === "#" ? "cocoa-comment" : x[0] === '"' ? "cocoa-string" : "cocoa-word" }, x)))
    this.notes.replaceChildren(...notes.map(x => h("li", {}, x)))
  }
}

customElements.define("cocoa-align", Align)
customElements.define("cocoa-builder", Builder)
})()
