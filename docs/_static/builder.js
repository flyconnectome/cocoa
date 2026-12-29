/* Writes the code for docs/builder.md. tests/test_website.py runs what it writes. */

(() => {
"use strict"

/* What can be chosen. `classes` are the superclasses with their approximate numbers of neurons, `parts`
   the parts of the nervous system, and `file` the size of the file with all connections. `example` is the start
   of some types, and `type` one of them. */
const DATASETS = {
  // The left side of the hemibrain is mostly missing
  hemibrain: {
    label: "hemibrain", make: "Hemibrain", side: "right", parts: ["brain"], file: "81 MB", example: "FC1", type: "FC1D", classes: {},
  },
  flywire: {
    label: "FlyWire", make: "FlyWire", parts: ["brain"], file: "276 MB", example: "FC1", type: "FC1D",
    classes: {
      central: 32400, optic: 77500, visual_projection: 8000, visual_centrifugal: 520, sensory: 16900,
      ascending: 1750, descending: 1300, motor: 110, endocrine: 80,
    },
  },
  malecns: {
    label: "male CNS", make: "MaleCNS", parts: ["brain", "nerve cord"], file: "1.2 GB", example: "FC1", type: "FC1D",
    classes: {
      cb_intrinsic: 32200, ol_intrinsic: 89400, vnc_intrinsic: 13200, visual_projection: 9200,
      visual_centrifugal: 560, cb_sensory: 4900, vnc_sensory: 6400, ascending_neuron: 1850,
      descending_neuron: 1300, vnc_motor: 710, cb_endocrine: 70,
    },
  },
  manc: {
    label: "MANC", make: "MANC", parts: ["nerve cord"], example: "DNa", type: "DNa02",
    classes: {
      "intrinsic neuron": 13100, "sensory neuron": 5900, "ascending neuron": 1860, "descending neuron": 1320,
      "motor neuron": 730,
    },
  },
  banc: {
    label: "BANC", make: "BANC", parts: ["brain", "nerve cord"], example: "DNa", type: "DNa02",
    classes: {
      central_brain_intrinsic: 31800, optic_lobe_intrinsic: 72600, ventral_nerve_cord_intrinsic: 12900,
      visual_projection: 7300, sensory: 16600, ascending: 1850, descending: 1300, motor: 800,
    },
  },
  mine: { label: "your own data", example: "", classes: {} },
}

const MANY = 5000 // neurons, for which a server takes long

const quote = text => JSON.stringify(text) // the same as in Python for all that can be typed
const literal = text => text.replace(/[\\^$.*+?()[\]{}|]/g, "\\$&")

/** The IDs in a text, such as one that was copied from Python, and what is none. */
function idsIn(text) {
  const parts = text.split(/[\s,;[\]()"']+/).filter(Boolean)
  const isId = x => /^\d+$/.test(x)
  return { ids: parts.filter(isId).map(x => x.replace(/^0+(?=\d)/, "")), others: parts.filter(x => !isId(x)) }
}

/** What to write for the neurons of a dataset, or nothing if that was left empty. */
function selection({ key, by, value }) {
  value = (value ?? "").trim()
  if (!value) return null
  if (by === "ids") {
    const { ids } = idsIn(value)
    return ids.length ? `[${ids.join(", ")}]` : null
  }
  if (by === "superclass") return value in DATASETS[key].classes ? quote(`superclass:${value}`) : null
  // connecto reads "/..." as a pattern, "a:b" as the column a, and "123" as an ID
  const special = value.startsWith("/") || value.includes(":") || /^\d+$/.test(value)
  if (by === "prefix") return quote(`${value.includes(":") ? "type:" : ""}/${literal(value)}.*`)
  return quote(special ? `type:/${literal(value)}$` : value)
}

/** The code, and what to keep in mind.
 *
 * `datasets` is a list of { key, by: "type" | "prefix" | "superclass" | "ids", value, file }. `sides` is
 * whether to tell left from right, `n` a number of clusters instead of balanced ones, and `outputs` a list of
 * "clusters", "map", "dendrogram", "table", "save" and "show". */
function writeCode({ datasets, sides = false, n = null, outputs = [] }) {
  const has = x => outputs.includes(x)
  const notes = [], imports = ["import cocoa as cc"], lines = []
  if (!datasets.length) return { code: "", notes: ["Add a dataset to start."] }

  if (datasets.some(d => d.key !== "mine")) imports.push("import connecto as co")
  if (has("dendrogram") || has("map")) imports.push("import matplotlib.pyplot as plt")
  if (has("dendrogram")) imports.push("import numpy as np")
  if (datasets.some(d => d.key === "mine")) imports.push("import pandas as pd")
  if (has("dendrogram")) imports.push("", "from scipy.cluster import hierarchy")

  lines.push("# Select neurons")
  for (const d of datasets) {
    const { make, label, side, file, classes } = DATASETS[d.key]
    if (d.key === "mine") {
      lines.push(
        "# All neurons in the table are compared. It must also contain their partners",
        `table = pd.read_csv("my_neurons.csv")  # with the columns id${sides ? ", type and side (left, right or center)" : " and type"}`,
        `mine = cc.Neurons("mine", annotations=table, labels="type", edges="my_edges.csv")  # pre, post and weight`,
      )
      continue
    }
    const which = selection(d)
    if (!which) notes.push(`No neurons selected for ${label}. The code uses all of them.`)
    const others = d.by === "ids" ? idsIn(d.value ?? "").others : []
    if (others.length) notes.push(`Ignored, because these are not IDs (${label}): ${others.slice(0, 5).join(", ")}.`)
    const useFile = d.file && file
    // IDs are taken as they are
    const oneSide = side && d.by !== "ids"
    const chosen = !oneSide ? which : `co.${make}().ids(${which ? `${which}, ` : ""}side="${side}")`
    if (oneSide) notes.push(`Only neurons on the ${side} side of ${label} are used. The other side is mostly missing from this dataset.`)
    const settings = [`co.${make}()`, ...(chosen ? [chosen] : []), ...(useFile ? ['edges="file"'] : [])]
    lines.push(`${d.key} = cc.Neurons(${settings.join(", ")})${useFile ? `  # downloads ${file} once` : ""}`)
    if (!useFile && (!which || (d.by === "superclass" && classes[d.value] > MANY))) {
      notes.push(file
        ? `This selects many neurons from ${label}. Downloading the file with all connections is much faster than using the server.`
        : `This selects many neurons, and there is no file with all connections for ${label}. Fetching them can take hours, so start with fewer.`)
    }
  }

  const names = datasets.map(d => d.key)
  const known = datasets.filter(d => d.key !== "mine")
  const common = ["brain", "nerve cord"].filter(p => known.every(d => DATASETS[d.key].parts.includes(p)))
  lines.push("", names.length > 1
    ? "# Find types that the datasets share, and count each neuron's synapses with these types"
    : "# Count each neuron's synapses with each type")
  lines.push(`p = cc.align(${names.join(", ")}${sides ? ', split_by="side"' : ""})`)
  if (sides) {
    lines.push("# Remove midline neurons. They would form a separate group",
      `p = p.subset("side != 'center'")`)
  }
  if (known.length > 1 && !common.length) {
    notes.push("This combines brain and nerve cord datasets. Only types that occur in all datasets are used for the comparison. " +
      "These are mostly ascending and descending neurons.")
  }
  if (names.includes("banc")) notes.push("Fetching connections from BANC is slow. 100 neurons can take several minutes.")

  const steps = []
  if (has("map")) steps.push("p.embed()  # UMAP")
  const oneSided = DATASETS[datasets[0].key].side && datasets[0].by !== "ids"
  const balanced = names.length > 1 || (sides && !oneSided)
  if (has("clusters")) {
    if (n) steps.push(`p.cluster(n=${n})`)
    else if (balanced) steps.push("p.cluster()  # balanced: small clusters with neurons from every group")
    else {
      steps.push("p.cluster(n=10)")
      notes.push("Balanced clusters need at least two groups. Set the number of clusters, or add a dataset or side.")
    }
  }
  if (steps.length) lines.push("", "# Compare neurons", ...steps)

  if (has("map")) {
    lines.push("", "# Plot the embedding, one colour per group", "fig, ax = plt.subplots()",
      'xy = p.embeddings["connectivity"]',
      'for group, rows in p.neurons.groupby("group").indices.items():',
      "    ax.scatter(xy[rows, 0], xy[rows, 1], s=5, label=group)", "ax.legend()", 'fig.savefig("map.png")')
  }
  if (has("dendrogram")) {
    lines.push("", "# Plot the dendrogram", ...(has("clusters") ? [] : ["p.build_dendrogram()"]),
      'Z = p.dendrograms["connectivity"].copy()',
      "linked = np.isfinite(Z[:, 2])",
      "Z[~linked, 2] = 1.1 * Z[linked, 2].max(initial=1)  # unlinked neurons are joined at the top",
      "fig, ax = plt.subplots()", 'hierarchy.dendrogram(Z, ax=ax, no_labels=True, truncate_mode="lastp", p=500)  # at most 500 leaves', 'fig.savefig("dendrogram.png")')
  }
  if (has("table")) lines.push("", "# Export a table with one row per neuron", 'p.table().to_csv("neurons.csv", index=False)')
  if (has("save")) lines.push("", '# Save. Open it again with cc.open("my_project")', 'p.save("my_project")  # overwrite=True replaces an earlier one')
  if (has("show")) lines.push("", "# Open the project in bigclust. Python has to keep running: use a notebook or `python -i script.py`", "p.show()")
  if (has("map") || has("dendrogram")) notes.push("The figures require matplotlib (pip install matplotlib).")
  if (known.length) notes.push("The datasets require a login. See the link below.")
  return { code: [...imports, "", ...lines].join("\n") + "\n", notes }
}

if (typeof module !== "undefined") module.exports = { writeCode, DATASETS }
else globalThis.cocoaBuilder = { writeCode, DATASETS }
})()
