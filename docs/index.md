# Getting started

cocoa compares neurons between connectomes. Each neuron is described by its connections to cell types. This works
across datasets as long as they share type names for some of their neurons.

!!! note "Version 1.0"

    These pages describe version 1.0, which is available as a release candidate. The interface has changed since
    version 0.3. See [Coming from version 0.3](migration.md).

## Installation

```bash
pip install cocoa-connectomics
```

The package is imported as `cocoa`. The name `cocoa` itself is reserved on PyPI.

[connecto](https://schlegelp.github.io/connecto/) fetches the data. Its documentation explains
[how to log in](https://schlegelp.github.io/connecto/get-started/credentials/) to the server of each dataset.

## A first comparison

This example compares the FC1 neurons of the central complex in FlyWire and the male CNS. The
[code builder](builder.md) writes similar code for other datasets and neurons.

```python
import cocoa as cc
import connecto as co

fw = cc.Neurons(co.FlyWire(), "/FC1.*")
mcns = cc.Neurons(co.MaleCNS(), "/FC1.*")

p = cc.align(fw, mcns, split_by="side")
```

```
<Project: 234 neurons of flywire_left (52), flywire_right (52), malecns_left (65), malecns_right (65)
  features: connectivity <Features: 234 neurons x 713 columns, 13.6% filled>>
The features cover 61% of the neurons' synapses on average
```

`split_by="side"` effectively gives you two replicates (one per hemisphere) for most datasets.

`p.neurons` has one row per neuron:

| dataset | id | group | label | shared_label | cn_frac |
|---|---|---|---|---|---|
| flywire | 720575940604065470 | flywire_left | FC1D | FC1D | 0.56 |
| malecns | 27502 | malecns_left | FC1E | FC1C | 0.64 |

`cn_frac` is the fraction of a neuron's synapses that are used for the comparison. The remaining synapses connect to
partners without a label, or with a label that is missing in the other dataset. Results for neurons with a low
`cn_frac` are less reliable.

`p.features["connectivity"]` contains the synapse counts. `X` is a sparse SciPy matrix with the same rows as
`p.neurons`. `columns` describes its columns:

```python
f = p.features["connectivity"]
f.X          # 234 x 713 sparse matrix
f.columns    # direction ("upstream" or "downstream") and label of the partners
```

## Finding types

```python
p.embed()        # UMAP embedding
p.cluster()      # clusters with neurons from all four groups
p.table()        # one row per neuron, with its cluster
```

Both steps first find the nearest neighbours of each neuron. `cluster` also builds a dendrogram and cuts it into the
smallest clusters that still contain a balanced mix of neurons from all groups.

## Viewing the result

```python
p.show()         # opens bigclust in the browser
p.save("fc1")    # saves the project as a folder
```

[bigclust](https://flyconnectome.github.io/bigclust-web/) displays the embedding together with the morphology of the
neurons. `show` runs on your own computer and does not upload any data. `cc.open("fc1")` loads a saved project,
including clusters that were edited in bigclust. `cc.show("fc1")` displays it.

Before you interpret the results, read the [Gotchas](gotchas.md). They cover common mistakes that do not raise an error.

The [notebooks](notebooks.md) show complete analyses with their results.

## Hemibrain

The left hemisphere is mostly missing from the hemibrain dataset. In most cases, you should only use neurons from the
right side:

```python
ds = co.Hemibrain()
hb = cc.Neurons(ds, ds.ids("/FC1.*", side="right"))
```

## Coding agents

Coding agents can read <https://flyconnectome.github.io/cocoa/llms.txt>. It contains a short introduction and links to
all pages as Markdown.

## Large datasets

neuPrint is fast for up to a few thousand neurons. For larger analyses, use the file with all connections that is
published with the dataset. It is downloaded once:

```python
mcns = cc.Neurons(co.MaleCNS(), "superclass:cb_intrinsic", edges="file")   # 1.2 GB
```

Comparing the optic lobes of FlyWire and the male CNS (167,000 neurons) takes 3 minutes and 5 GB of memory on a laptop.
[This notebook](https://github.com/flyconnectome/cocoa/blob/main/examples/2_malecns_flywire_optic_lobes.ipynb) shows how.

The hemibrain file only contains connections between traced neurons. `cn_frac` is therefore higher than with neuPrint,
which also counts connections to small fragments.

[Datasets](datasets.md) lists which datasets have such a file.

## Your own data

Connections, labels and annotations can also come from your own tables or files:

```python
fish = cc.Neurons("fish2", ids, edges="fish2_edges.feather", labels=my_types)
p = cc.align(fish)                       # also works with a single dataset
```

`my_types` can be a dictionary that maps IDs to labels. [Concepts](concepts.md) describes the other options.
