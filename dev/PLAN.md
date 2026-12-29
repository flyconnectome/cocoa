# Plan: reworking cocoa

Status: agreed in outline, 2026-12-28. Update this file when a decision changes or a phase finishes.

## Aim

cocoa does three things, on a laptop, for up to a few hundred thousand neurons:

1. Align connectivity across connectomes (or describe it within one).
2. Find nearest neighbours, embeddings and dendrograms from sparse data.
3. Extract clusters.

Breaking changes are fine. There is no compatibility layer for the old interface.

**Not in cocoa:** fetching data (connecto), exploring results (bigclust), heavy
computation (`knnect`, the new Rust library).

## Decisions

| | |
|---|---|
| Interface | One `Project` object with named results, on top of plain functions |
| Data fetching | connecto |
| Heavy computation | `knnect`, a separate Rust library used by cocoa and bigclust-web |
| Distance matrix | Never built by default. Available for small sets on request |
| Dendrogram | Equal in rank to an embedding: a named result that is saved with the project. Showing it in bigclust-web is parked |
| `Comparison`, flow models | Removed. Comparisons are functions now (phase 6) |
| Noise models | Functions that simulate completeness (phase 6) |
| Python | 3.11 or newer, because connecto needs it |
| Tests | Run automatically on every push and pull request, from phase 0 |
| Documentation | Minimal, on GitHub Pages |
| Package | On PyPI as `cocoa-connectomics`, since `cocoa` is reserved there |

## Interface

Neurons are chosen from datasets, aligned into a `Project`, and every further step stores a named
result in it. [Examples](../docs/recipes.md) shows all of it.

Rules:

- **The neurons of a project never change.** `p.subset(...)` returns a new project.
  Today's stale-result bugs come from changing neurons after computing.
- Results have names. `"connectivity"` is the default.
- A step that is missing runs with default settings and says so.
- Results keep the settings that made them (`p.history`), and these are saved.
- Results are ordinary objects: pandas tables, scipy matrices, numpy arrays, SciPy
  linkages. Anyone, including an LLM, can carry on without learning cocoa's types.
- Errors say what to do next.

## Internal design

```
connectors   connecto, edge files, bigclust folders      the only code that reads or writes
Project      named results + history                     holds data, computes nothing itself
functions    align, neighbors, embed, dendrogram, cut    arrays in, arrays out
Rust         neighbours, UMAP, dendrogram, 2-hop         knows nothing about neurons
```

| Object | Contents |
|---|---|
| `Neurons` | Dataset, IDs, edges, labels |
| Edges | A plain table: `pre, post, weight`, optionally `roi` |
| Labels | A plain table: `dataset, id, label, source, vocabulary` |
| `Features` | Sparse matrix, plus what each column means |
| `Neighbors` | Two arrays, indices and distances, and the metric |
| Dendrogram | A plain array: the linkage as in SciPy. Neurons that nothing links are joined at an infinite height |

Rows are identified by **(dataset, id)**, since body IDs repeat between datasets.

### Labels

connecto supplies annotations with standard column names and sides. A short recipe per
dataset, which is data rather than a class, turns them into `Labels`:

- which columns hold labels, and in which order,
- which labels are too coarse to use (today's `*_BAD_TYPES`),
- how to split compound labels such as `PS008,PS009`,
- whether `group` and `instance` count as labels.

`GraphMapper` stays, but sees only the `Labels` table. Users can edit that table or pass
their own, so a new dataset needs no code. The dataset classes and `SimpleMapper` go.

### Local connectivity

`edges=` accepts a file, a table, or nothing (then connecto is asked). Files are read once,
summed over neuropils, limited to the neurons that matter and checked against the IDs.
Downloading and caching the *official* edge file of a release goes into connecto, as it is
useful without cocoa.

### Comparisons and noise

- **Edges can keep their neuropil** (`by_roi=True`), as completeness is given per neuropil.
- **Anything that produces edges can replace them.** The noise model is a function from edges to
  edges, so its result can go into `Neurons`, `align` or a comparison.
- **Labelled edges exist without a project:** `cc.label_edges(edges, labels)` gives type to type weights.
- **The yardstick for differences is the brain itself.** `cc.differences` compares them with those
  between its two sides, not with a model. See phase 6 for why.

## Sparse dendrograms

Joining clusters is only considered between neurons linked in the neighbour graph. The
heights are exact, and nothing dense is needed:

- **Ward**, when there are features. The cost of a merge follows from cluster sizes and
  summed sparse rows. Today's version first compresses the features to a dense table.
- **Average linkage**, when there are only neighbours (NBLAST). Pairs that are not linked
  count as unrelated.

Both can share one algorithm. A prototype on maleCNS + FlyWire (central brain, four
hemispheres), as mean agreement with known types over three subsets of about 5,000 neurons
(adjusted Rand index, 1 is perfect):

| Method | Cut into the true number of types | Cut by the balance rule |
|---|---|---|
| Full matrix, Ward (today's default) | 0.87 | 0.84 |
| Graph, Ward | 0.79 | 0.77 |
| Graph, average | 0.78 | 0.81 |
| Graph, Paris (today's graph method) | 0.63 | 0.80 |

- Ward on a graph works. An earlier test on maleCNS + BANC suggested otherwise, but that
  alignment is not suited to judging methods.
- Graphs lose a little against the full matrix. Try more neighbours first (20 were used).
- Paris makes a poor general dendrogram. Average linkage replaces it, which also removes
  the need for scikit-network.
- The types were also used to make the features, so compare the methods with each other
  and do not read the numbers as accuracy.

Drawing neighbours from each dataset made no clear difference here, where the datasets mix
well (80% of first neighbours come from another hemisphere). It matters when they do not:
for maleCNS + BANC, 93% come from the same dataset. It is the default for several datasets.

## Phases

Each phase ends with something that works. Phases 1 and 2 are independent of each other.

### 0. Safety net

- [x] Commit open fixes, merge them into `main`, and release them as
  [v0.3.0](https://github.com/flyconnectome/cocoa/releases/tag/v0.3.0) (also tagged `pre-rework`).
- [x] Record results of today's cocoa on small fixed data, as a reference: mappings, feature
  matrix, clusters. 1,120 neurons of 24 hemibrain types and their maleCNS counterparts, chosen
  to cover the different ways in which labels match. See `tests/reference_data.py`.
- [x] Make the mapping reproducible. Labels of about 20 neurons changed between sessions.
  Ties are now decided by the neurons involved, not by dataset names or unrelated neurons.
  They remain arbitrary: 28 of 414 groups between hemibrain and maleCNS could equally well
  be split differently.
- [x] Set up tests and CI. Python 3.11 or newer from here on.

### 1. knnect

- [x] New repository, next to bigclust-web in `flyconnectome`. Move `crates/compute` out of bigclust-web with its tests and history.
- [x] Two interfaces: WebAssembly as now, and Python. Follow the setup of `fastcore-rs`.
- [x] bigclust-web uses the library at a fixed version. Its results must not change.
- [x] Neighbours per group (dataset).
- [x] Dendrograms: Ward and average.
- [x] CI that builds Python packages for macOS, Linux and Windows, and publishes to PyPI.
- [x] 2-hop connectivity that keeps the strongest links per neuron while it computes. The
  fish2 notebook holds 597 million values to keep 45 million.

Finished on 2026-12-28: [knnect 0.1.0](https://pypi.org/project/knnect/) is on PyPI, and
bigclust-web uses it with identical results. For 116,000 neurons, neighbours take 6 s and a
dendrogram 5 s. 2-hop connectivity for fish2 takes 1 s.

What this means for the later phases:

- Ward is the default for dendrograms. Average linkage has to be cut at a height: when cut into
  a number of clusters, it splits off outliers and leaves nearly all neurons in one cluster.
- Look for neighbours in every dataset, not in all neurons together. For maleCNS and FlyWire,
  15 neighbours per hemisphere gave better clusters than 15 in total (agreement with cell
  types, as adjusted Rand index: 0.66 against 0.56). Part of this may come from having more
  neighbours overall.

Done when: exact neighbours for 116,000 neurons take under 20 s (13 s measured with the
present code), and the dendrogram for the same data under 60 s.

### 2. connecto

General improvements only:

- [x] Fix: large CAVE queries can be cut short without notice. Split and check them, as cocoa does.
- [x] Fix: paging through CAVE tables by offset can repeat or miss rows. Page by ID.
- [x] Check and fix: Clio passes `dataset=` where filters are expected.
- [x] Add: official edge files per release (download, cache, standard columns).
- [ ] Add: neuropil completeness (for the noise models).
- [x] Add: published hemibrain annotations from GitHub.
- [x] FlyWire counts the newer ("Princeton") synapses on both backends, like Codex.
- [ ] Add: Clio for MANC.

The fixes are in [connecto #1](https://github.com/schlegelp/connecto/pull/1). BANC is read
from CAVE until neuPrint has it, and FANC cannot be read at the moment, as its CAVE server
does not find the dataset (as of 2026-12-28). Both are being followed up with the servers'
maintainers.

### 3. Align, for two datasets

- [x] `Neurons`, `Features`, `align`. Edges and labels are plain tables, as a wrapper added nothing.
- [x] Recipes for hemibrain and maleCNS.
- [x] `GraphMapper` working from a table of labels.
- [x] First documentation pages. They are published once GitHub Pages is switched on.

Done when: results match the reference from phase 0, or each difference is explained.

They do, for all 1,120 neurons and all but one of 53,641 mapped neurons and partners. That one
has the type CL090_d and is now called that. The old mapper called it CL090_c, because it told
neurons apart that have the same labels in different columns.

Live results differ from the old code in two known ways: connecto includes small fragments as
partners, which lowers `cn_frac`, and it drops self-connections.

With a single dataset, neurons are only called after their group if they have no type. The old
code preferred groups, which are finer. `GraphMapper(prefer_groups=True)` still does.

The mapper stays in Python. For FlyWire and the male CNS, with 315,000 neurons and seven columns
of types, it takes 3 s instead of 14 s, and 279,775 of 279,811 neurons get the same label as before.
Coarse labels such as `supertype` make it slower (7.5 s), as splitting them up again takes most of
the time. If that ever matters, this one step would be the one to move to Rust.

All of hemibrain and the central brain of the male CNS (57,561 neurons, 60 million connections)
take 9 s and 4.4 GB of memory, most of it for loading the connections.

### 4. Project

- [x] `find_neighbors`, `embed`, `build_dendrogram`, `cluster`, `combine`, `add`, `table`.
- [x] Balance rules (`EqualBalance`, `ProportionalBalance`) carried over. They give the recorded
  clusters.
- [x] Full matrix for small sets: `p.distances()`, refused with an explanation above a limit.
- [x] `save`, `cc.open`, `show`. Both bigclust and its website ignore entries of `info` that they
  do not know, so dendrograms and history are in the same folder.
- [x] First pre-release on PyPI, after phase 5 (`1.0.0rc1`).

Done when: the optic lobe example (167,000 neurons) runs from edge files to `show()`
without exceeding 8 GB of memory.

It takes 3 minutes and up to 5 GB, so there was no need to count connections while reading the file.

What was learned:

- Dendrograms join neurons at the top that have no neighbours in common. These joins are put at an
  infinite height, so that they are cut in any case, also by other software.
  Before, a few odd neurons there kept all types in one cluster. With default settings, the 457
  clusters of the optic lobes agree well with the known types (0.86, as adjusted Rand index).
- Ten neighbours per group are enough. For three test sets, clusters agreed with the types as well
  as with all distances.
- When a project is overwritten, only files that cocoa wrote are deleted. If anything fails, the old
  project is put back.

### 5. The other datasets, and removal of the old code

- [x] Recipes for FlyWire, MANC, BANC, Aedes. fish2 through `labels=`. Columns need alternative
  names, as each source of annotations has its own: FlyWire's types are in `type` on neuPrint and
  in `cell_type` on GitHub.
- [x] Remove the old modules and requirements (fafbseg, scikit-network, umap-learn, ...).
- [x] Rewrite the example notebooks. BANC is the example of an alignment in progress.
- [x] Complete the documentation.
- [ ] Release 1.0 on GitHub and PyPI.

What was learned:

- BANC has the names of matching types in four other datasets. Using them, and not only its own types,
  gives a shared label to 93% instead of 81% of the neurons matched with MANC, and to 96% instead of 91%
  of those matched with FlyWire. The label is the same for 98 to 99% of these pairs.
- A few neurons with contradictory names tied up to 61% of the neurons of the male CNS, MANC and BANC
  together under labels with more than ten types. Ignoring names that do not fit the type of a neuron
  (`min_share`) brings this down to 0.6%. In the reference data, it changes one of 53,641 neurons.
- A shared label needs neurons of *all* datasets. FlyWire, the male CNS and BANC together therefore lose
  the nerve cord. Whether labels that only some datasets can have should count is open.

### 6. Return of the parked parts

- [x] Comparison functions: `type_connections`, `agreement`, `differences`, `label_edges`.
- [x] Noise models: `noise.thin`, `noise.sample` and `noise.upscale`.
- [ ] Assigning synapses of fragments to the nearest neuron (`PotentialConnectivityModel` in 0.3).
  Not started. It needs the positions of all synapses.

What was learned, from the central brains of FlyWire and the male CNS (269,000 connections between types
that are strong enough to compare):

- Between the two sides of one brain, the variance of connections with 11 to 20 synapses (both sides
  together) is 3 times that of chance, and 7 times for 100 to 300 synapses. A model of missing synapses
  alone calls most connections different, also between the two sides.
- Left and right are a fair yardstick across brains: judged by the other brain, 3 to 7% of the
  differences between both sides are below p = 0.05, and 0.07 to 0.16% below 0.001.
- One side alone singles out hardly any connection between the two brains (q < 0.1). Both sides
  together single out about 5,500. For the two sides of one brain, judged by the other, it is none. That says
  little, as it is a single pair as well: the share with p < 0.05 is the better check (14% between the brains).
- An independent check with simulations found that strong connections decided too much what was expected for
  the others of a type: 17 to 25% of the findings were false instead of 10%. They now count less, and
  8 to 10% are false.
- The plain deviation (observed minus expected) is lopsided if one dataset has several times more synapses,
  and gave hundreds of false findings. A scale halfway between the arcsine and the logarithm of the odds
  solves this: none in 40 simulated worlds without differences, also with up to eight times more synapses.
  Single pairs stay somewhat lopsided.
- Scaling by the total of both types explains about half of the excess variance between brains. It makes
  completeness per neuropil unnecessary for this.
- The prototype took the scaled up number of synapses as certain, and so underestimated the spread:
  4.2 instead of 6.1 for a connection with 30 synapses.
- neuPrint has the completeness per neuropil of hemibrain, FlyWire, the male CNS and MANC.

## Tests, documentation and publishing

connecto already does all three, so copy its setup: `pyproject.toml` in place of `setup.py`
and `requirements.txt`, `uv`, `ruff`, `pytest`, Zensical, and two GitHub workflows.

**Tests**

- On every push and pull request, for Python 3.11 to 3.13, on Linux and macOS.
- Offline and fast: small made-up connectomes with known types, plus the reference results
  from phase 0. Nothing in CI needs a login.
- Tests against live servers are marked `network` and run by hand.
- The package is built on every run, so that problems show before a release.

**Documentation**, at `flyconnectome.github.io/cocoa`

- Pages: getting started, concepts (labels, alignment, balance rules), datasets, examples,
  coming from version 0.3, and the reference, which is made from the docstrings.
- The examples page covers the whole interface compactly, so that it can be handed to an LLM.
- Built on pull requests, published from `main`. Broken links fail the build.
- GitHub Pages has to be switched on for the repository once.

**PyPI**

- A version tag publishes, after tests pass and if the tag matches the version. PyPI's
  trusted publishing is used, so no password is stored. An owner has to register the
  project and workflow on PyPI once.
- PyPI refuses packages that depend on GitHub addresses, so everything has to come from PyPI.
  Check that the version there has what cocoa uses, and not only that the package exists.
- Order: `knnect` and connecto have to be published before a cocoa that needs them.
- The import name stays `cocoa` (see Risks).

## bigclust

Projects use bigclust's format as it is. Results it does not know, such as dendrograms and
history, go into extra files named in `info`. The desktop app and the website both ignore
these entries.

- `save()` writes features in parts, some rows at a time. The full table is never built.
- `cc.open()` reads clusters and annotations that were saved in bigclust.
- `show()` serves the website and the project from the same local address. The website
  already opens projects from a link.
- Dendrograms are saved for cocoa's own use. The bigclust format does not change, and a
  dendrogram view in bigclust-web is parked.

## Risks

| Risk | Answer |
|---|---|
| Results change without anyone noticing | Reference results from phase 0 |
| Labels are harder than they look | Phase 3 does two datasets completely before the rest |
| Moving the Rust code disturbs bigclust-web | All its branches are merged, so move the code before new work starts there. Its results must stay the same |
| connecto and cocoa change at the same time | cocoa requires a released version of connecto |
| `cocoa` clashes with Apple's `pyobjc-framework-Cocoa` on macOS: with both installed, `import cocoa` loads Apple's module | Accepted, and mentioned in the documentation. If it troubles users, publish a copy under a second import name |
