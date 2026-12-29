# Getting started

cocoa compares neurons between connectomes. It describes each neuron by the cell types that it is
connected with, which works across datasets as long as they share names for some of their neurons.

!!! note "Version 1.0"

    These pages describe version 1.0, of which there is a release candidate. It is used differently
    from 0.3: see [Coming from version 0.3](migration.md).

## Installation

```bash
pip install cocoa-connectomics
```

You still import it as `cocoa`, a name that is reserved on PyPI.

Data is fetched by [connecto](https://schlegelp.github.io/connecto/), which also explains
[how to log in](https://schlegelp.github.io/connecto/get-started/credentials/) to the servers of
each dataset.

## Two datasets, one table

The [code builder](builder.md) writes code like this for the datasets and neurons that you choose.

This takes the FC1 neurons of the central complex from hemibrain and the male CNS:

```python
import cocoa as cc
import connecto as co

hb = cc.Neurons(co.Hemibrain(), "/FC1.*")
mcns = cc.Neurons(co.MaleCNS(), "/FC1.*")

p = cc.align(hb, mcns, split_by="side")
```

```
<Project: 254 neurons of hemibrain_right (61), hemibrain_left (63), malecns_left (65), malecns_right (65)
  features: connectivity <Features: 254 neurons x 622 columns, 17.5% filled>>
The features cover 71% of the neurons' synapses on average
```

`p.neurons` has one row per neuron:

| dataset | id | group | label | shared_label | cn_frac |
|---|---|---|---|---|---|
| hemibrain | 634223708 | hemibrain_right | FC1D | FC1D | 0.81 |
| hemibrain | 819751391 | hemibrain_right | FC1F | FC1F | 0.72 |

`cn_frac` is the fraction of a neuron's synapses that the comparison is based on. The others are
with partners that have no label, or one that the other dataset does not have. Look at neurons
with a low value before you trust what comes out for them.

`p.features["connectivity"]` holds the numbers of synapses. `X` is a sparse SciPy matrix with the
same rows as `p.neurons`, and `columns` says what each column is:

```python
f = p.features["connectivity"]
f.X          # 254 x 622 sparse matrix
f.columns    # direction ("upstream" or "downstream") and label of the partners
```

## Finding types

```python
p.embed()        # a map on which similar neurons are close
p.cluster()      # clusters with neurons from all four groups
p.table()        # one row per neuron, with its cluster
```

Both need the most similar neurons of each neuron, which are found first. `cluster` also builds a
dendrogram, and cuts it into clusters that are as small as possible while they still have a
balanced mix of neurons from all groups.

## Looking at the result

```python
p.show()         # opens bigclust in the browser
p.save("fc1")    # a folder, for later or for others
```

[bigclust](https://flyconnectome.github.io/bigclust-web/) shows the map together with the shapes
of the neurons. `show` serves the project to your own computer only, and nothing is uploaded.
`cc.open("fc1")` opens a saved project again, with clusters that you made in bigclust, and
`cc.show("fc1")` shows it.

Further examples are in the
[notebooks](https://github.com/flyconnectome/cocoa/tree/main/examples) of the repository.

## Coding agents

Give your coding agent the link <https://flyconnectome.github.io/cocoa/llms.txt>. It says how to use cocoa in
short, and where to find these pages as Markdown.

## More neurons

neuPrint is quick for up to a few thousand neurons. Beyond that, use the file with all connections
that comes with the dataset. It is downloaded once:

```python
mcns = cc.Neurons(co.MaleCNS(), "superclass:cb_intrinsic", edges="file")   # 1.1 GB
```

The optic lobes of FlyWire and the male CNS, 167,000 neurons, take 3 minutes and 5 GB of memory
on a laptop.

For hemibrain, the file only has connections between traced neurons. `cn_frac` is higher as a
result, because fragments of neurons do not count as partners.

[Datasets](datasets.md) says which of them have such a file.

## Your own data

Everything can be replaced by a table or a file:

```python
fish = cc.Neurons("fish2", ids, edges="fish2_edges.feather", labels=my_types)
p = cc.align(fish)                       # a single dataset is fine
```

`my_types` can be a dictionary from ID to label. [Concepts](concepts.md) explains what else is
possible.
