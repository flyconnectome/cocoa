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
  "Two types that one dataset does not tell apart": [
    hb(2, "PS008"), hb(2, "PS009"), hb(3, "PS010"), mcns(4, "PS008,PS009"), mcns(3, "PS010"),
  ],
  "Two types that both tell apart": [
    hb(2, "PS008"), hb(2, "PS009"), mcns(2, "PS008", "PS008,PS009"), mcns(2, "PS009", "PS008,PS009"),
  ],
  "A mistake": [
    hb(30, "LT1"), hb(8, "LC4"), mcns(30, "LT1", "LT1"), mcns(39, "LC4", "LC4"), mcns(1, "LC4", "LT1"),
  ],
}

const count = (n, what) => `${n} ${what}${n === 1 ? "" : "s"}`
const STEPS = [
  ["Connect", () =>
    "Every circle stands for neurons with the same labels, and the number says how many. They are connected with their " +
    "type and with their name in the other dataset, and combined names such as “PS008,PS009” with their parts."],
  ["Ignore mistakes", (r, minShare) => !minShare
    ? "At 0%, all names are used, including mistakes. A single wrong name can then connect two types that have nothing in common."
    : r.ignored.length
    ? "The red name is ignored: hardly any neurons of this type have it, and most neurons with this name are of another " +
      "type. Move the slider to 0% to see what happens otherwise."
    : "Names that hardly any neurons of a type have are ignored if they belong to another type. There are none here."],
  ["Find pieces", r =>
    `Whatever is connected belongs together. Such pieces are the connected components of the graph. Of ${count(r.connected.length, "piece")} here, ` +
    `${count(r.usable.length, "piece")} with neurons of both datasets can be used.`],
  ["Remove dead ends", () =>
    "Only labels on a shortest path between neurons of both datasets are needed. The others are removed."],
  ["Split", r =>
    "Pieces are split in two, again and again, with many connections within the halves and few between them (greedy " +
    "modularity). A split only counts if both halves have " +
    "neurons of both datasets, in similar proportions. " + (r.groups.length
      ? `This leaves ${count(r.groups.length, "shared label")}, named after the simplest label in ${r.groups.length > 1 ? "each" : "it"}.`
      : "Nothing is shared here.")],
]

class Align extends HTMLElement {
  connectedCallback() {
    if (this.started) return
    this.started = true
    this.example = Object.keys(EXAMPLES)[0]
    this.step = 0
    this.minShare = 0.05
    this.load()
  }

  fresh() {
    return EXAMPLES[this.example].map(r => ({ ...r }))
  }

  load() {
    this.rows = this.fresh()
    this.build()
  }

  build() {
    this.steps = STEPS.map(([name], i) =>
      h("button", { type: "button", onclick: () => { this.step = i; this.update() } }, `${i + 1}. ${name}`))
    this.text = h("p", { class: "cocoa-text", "aria-live": "polite" })
    this.picture = h("div", { class: "cocoa-picture" })
    this.result = h("div")
    const percent = h("output", {}, `${Math.round(this.minShare * 100)}%`)
    this.replaceChildren(
      h("div", { class: "cocoa-row" },
        h("label", {}, "Example ", choice(Object.keys(EXAMPLES).map(x => [x, x]), this.example, x => {
          this.example = x
          keepFocus(this, () => this.load())
        })),
        h("label", {}, "Ignore names rarer than ", h("input", {
          type: "range", min: 0, max: 20, value: this.minShare * 100, "aria-label": "Ignore names rarer than",
          oninput: e => { this.minShare = e.target.value / 100; percent.textContent = `${e.target.value}%`; this.update() },
        }), percent)),
      h("div", { class: "cocoa-steps", role: "group", "aria-label": "Steps" }, this.steps),
      this.text, this.picture, this.result,
      h("details", {}, h("summary", {}, "Change the neurons"), this.editor()))
    this.update()
  }

  editor() {
    const cell = (row, key, settings) => h("td", {}, h("input", {
      value: row[key], ...settings, oninput: e => {
        row[key] = key === "n" ? Math.min(999, Math.max(1, Math.round(+e.target.value) || 1)) : e.target.value.trim()
        this.update()
      },
    }))
    const lines = this.rows.map((row, i) => h("tr", {},
      h("td", {}, choice(Object.entries(TITLES), row.dataset, x => { row.dataset = x; this.update() }, "Dataset")),
      cell(row, "n", { type: "number", min: 1, max: 999, "aria-label": "Number of neurons" }),
      cell(row, "type", { "aria-label": "Type" }),
      cell(row, "other", { "aria-label": "Name in the other dataset", placeholder: "none" }),
      h("td", {}, h("button", { type: "button", title: "Remove", "aria-label": "Remove these neurons",
        onclick: () => {
          this.rows.splice(i, 1)
          this.edited()
          const next = this.table.querySelectorAll("tbody button")[i] ?? this.table.querySelector(":scope > button")
          next.focus()
        } }, "×"))))
    this.table = h("div", { class: "cocoa-editor" },
      h("table", {},
        h("thead", {}, h("tr", {}, ["Dataset", "Neurons", "Type", "Name in the other dataset", ""].map(x => h("th", {}, x)))),
        h("tbody", {}, lines)),
      h("button", { type: "button", onclick: () => { this.rows.push(mcns(1, "New")); this.edited() } }, "Add neurons"),
      " ", h("button", { type: "button", onclick: () => {
        this.rows = this.fresh()
        this.edited()
      } }, "Start again"))
    return this.table
  }

  edited() {
    const old = this.table
    keepFocus(this, () => {
      old.replaceWith(this.editor())
      this.update()
    })
  }

  update() {
    const r = globalThis.cocoaAlign(this.rows, this.minShare)
    this.steps.forEach((b, i) => b.setAttribute("aria-pressed", i === this.step))
    this.text.textContent = STEPS[this.step][1](r, this.minShare)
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

    const at = new Map(), X = { hemibrain: 45, label: 165, compound: 295, malecns: 435 }, HIGH = 36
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
      const most = Math.max(...Object.values(columns).map(c => c.length), 1)
      for (const [name, column] of Object.entries(columns)) {
        column.forEach((n, i) => at.set(n, { x: X[name], y: y + HIGH * (i + 0.5 + (most - column.length) / 2) }))
      }
      Object.assign(block, { top: y, bottom: y + HIGH * most })
      y += HIGH * most + 14
    }

    const box = (top, bottom, i, title) => svg("g", { class: `cocoa-box cocoa-box${i % 6}` },
      svg("rect", { x: 4, y: top - 3, width: 472, height: bottom - top + 6, rx: 8 }), title && svg("title", {}, title))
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
    const line = (from, to, a, b, ignored) => {
      if (!at.has(from) || !at.has(to) || (ignored && this.step > 1)) return null
      const cut = this.step === 4 && groupOf(a) !== groupOf(b)
      const kind = ignored && this.step === 1 ? "cocoa-ignored" : faded(a) || faded(b) || cut ? "cocoa-faded" : ""
      const p = at.get(from), q = at.get(to)
      return svg("line", { x1: p.x, y1: p.y, x2: q.x, y2: q.y, class: kind })
    }
    const lines = this.rows.flatMap(row => [...new Set([row.type, row.other].filter(Boolean))].map(label =>
      line(row, label, nodeOf.get(row), label, r.ignored.includes(row) && label === row.other && label !== row.type)))
    lines.push(...r.graph.edges.filter(e => !r.graph.nodes.get(e.a).dataset).map(e => line(e.a, e.b, e.a, e.b)))

    const marks = [...at].map(([n, { x, y }]) => {
      if (typeof n !== "string") {
        return svg("g", { class: `cocoa-neurons cocoa-${n.dataset} ${faded(nodeOf.get(n)) ? "cocoa-faded" : ""}` },
          svg("title", {}, `${count(n.n, "neuron")} of ${TITLES[n.dataset]}: ${[n.type, n.other].filter(Boolean).join(", also called ")}`),
          svg("circle", { cx: x, cy: y, r: 14 }), svg("text", { x, y }, n.n))
      }
      const short = n.length > 14 ? n.slice(0, 13) + "…" : n
      const wide = 16 + 7.4 * short.length
      const named = this.step === 4 && r.groups.some(g => g.name === n)
      return svg("g", { class: `cocoa-label ${faded(n) ? "cocoa-faded" : ""} ${named ? "cocoa-named" : ""}` },
        svg("title", {}, n), svg("rect", { x: x - wide / 2, y: y - 12, width: wide, height: 24, rx: 5 }),
        svg("text", { x, y }, short))
    })
    const summary = r.groups.map(g => g.name).join(", ") || "none"
    return svg("svg", { viewBox: `0 0 480 ${y}`, role: "img", "aria-label": `Neurons and their labels. Shared labels: ${summary}` },
      [[X.hemibrain, "hemibrain"], [(X.label + X.compound) / 2, "labels"], [X.malecns, "male CNS"]].map(([x, text]) =>
        svg("text", { x, y: 18, class: "cocoa-title" }, text)),
      boxes, lines, marks)
  }
}

/* ------------------------------------------------------------------- building the code */

const WAYS = { prefix: "types that start with", type: "exactly the type", superclass: "a superclass", ids: "IDs" }
const OUTPUTS = {
  clusters: "Clusters", map: "Map of all neurons (UMAP)", dendrogram: "Dendrogram", table: "Table as a CSV file",
  save: "Save the project", show: "Look at it in the browser (bigclust)",
}

class Builder extends HTMLElement {
  connectedCallback() {
    if (this.started) return
    this.started = true
    this.datasets = [this.fresh("hemibrain"), this.fresh("malecns")]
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
        tick("Tell the left from the right side", this.sides, on => { this.sides = on }),
        h("p", { class: "cocoa-hint" }, "Each dataset is a group, or each side of each dataset if you tick this. cocoa looks for the most similar neurons in every " +
          "group, and clusters should have neurons of all groups.")),
      h("fieldset", {}, h("legend", {}, "3. Results"),
        Object.entries(OUTPUTS).map(([key, text]) => h("div", {},
          tick(text, this.outputs.has(key), on => { this.outputs[on ? "add" : "delete"](key); if (key === "clusters") this.build() }),
          key === "clusters" && this.outputs.has(key) && h("div", { class: "cocoa-indent" },
            h("div", {}, tick("as small as possible, with neurons of all groups", !this.n, () => { this.n = null }, "radio", "cocoa-clusters")),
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
      return h("div", { class: "cocoa-dataset" }, h("strong", {}, info.label), h("span", {}, "a table of neurons and one of connections"), remove)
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
