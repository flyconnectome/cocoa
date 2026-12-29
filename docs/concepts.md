# Concepts

## Labels

A label is anything that neurons are called: a type, a name from another dataset, or the number of
a group that has no name yet. A neuron can have several. In the male CNS, for example:

| dataset | id | label | source | vocabulary | own |
|---|---|---|---|---|---|
| malecns | 10001 | DNp01 | type | malecns | True |
| malecns | 10001 | Giant Fiber | hemibrainType | hemibrain | False |

`source` is the column of the annotations, `vocabulary` says whose name it is, and `own` whether it is
the name in the dataset itself. The male
CNS also has groups, which approximate types within the dataset and are usually finer than these.
They get labels such as "mcns_group_10063", without a vocabulary. `Neurons.labels`
is this table for *all* neurons of the dataset, because partners need labels, too.

Which columns are labels depends on the dataset. cocoa has a [`Recipe`][cocoa.Recipe] for the most
common [datasets](datasets.md). For others, or to change it, say so:

```python
cc.Neurons(ds, labels="type")                         # one column of the annotations
cc.Neurons(ds, labels=["cell_type", "synonym"])       # several, most specific first
cc.Neurons(ds, labels={123: "MBON01", 456: "MBON02"}) # by neuron
cc.Neurons(ds, labels=table)                          # columns: id, label
```

## Finding shared labels

Two datasets rarely use the same names for everything. cocoa connects neurons with their labels,
and compound labels such as "PS008,PS009" with their parts:

```
hemibrain 1  ──  PS008  ──┐
                          ├──  PS008,PS009  ──  male CNS 7
hemibrain 2  ──  PS009  ──┘
```

[How labels are aligned](aligning.md) shows this step by step, with examples that you can change.

Neurons that are connected this way belong together, here all three. They are then split into groups
that are as small as possible, as long as each has neurons of all datasets and their proportions
stay similar. So if both datasets tell PS008 from PS009, these stay apart.

Leave out labels that are much broader than a type, such as classes. They tie many types together,
which takes long to separate again.

A single mistake can have the same effect. If one of 1,400 neurons of type KCg-m is called KCab in
another dataset, all of both types are connected. A name from another dataset is therefore ignored if
it is rare for a type *and* that type is rare among all neurons with this name. If the name clearly
belongs to another type, the second is enough, unless several neurons of this type agree on it. "Rare"
is less than 5%, or `min_share`. This matters most for datasets that are still being annotated, such
as BANC. If a shared label still combines more than 20 types of a dataset, you get a warning.

Neurons that are left without a counterpart have no shared label. They can still be compared, by
their partners, but do not count as partners themselves.

The result is in `p.mapping`. To see why neurons were matched, look at everything that is
connected with a label:

```python
mapper = cc.GraphMapper()
G = mapper.graph(pd.concat([hb.labels, mcns.labels]), around="PS008")    # a networkx graph
```

To change it, in order of effort:

```python
mapper = cc.GraphMapper(synonyms={"Giant Fiber": "DNp01"}, exclude=["KC"])
p = cc.align(hb, mcns, mapper=mapper)

p = cc.align(hb, mcns, mapper=my_mapping)     # a table with dataset, id and label
```

With `strict=True`, only labels of the same vocabulary match. That avoids mistakes when different
datasets use the same name for different neurons, but finds fewer matches.

When several ways to split a group are equally good, the choice is arbitrary, but always the same.

With a single dataset, there is nothing to match, and each neuron gets its most specific label from
the dataset itself. Names in other datasets and groups are only used for neurons without a type. To compare neurons by these finer groups instead:

```python
p = cc.align(mcns, mapper=cc.GraphMapper(prefer_groups=True))
```

The mapping can be used again, which saves the few seconds that it takes:
`cc.align(..., mapper=p.mapping)`.

## Groups

By default, neurons are grouped by dataset. `split_by="side"` also separates left from right, so
that the two sides of a brain can be compared, too. This does not change labels or features.
Neurons on the midline are then a group of their own, usually a very small one. As clusters should have neurons of
all groups, that can keep them from being split. Leave these neurons out first:
`p = p.subset("side != 'center'")`.

Groups matter for two things:

- **Neighbours** are looked for in every group. Datasets differ in how completely neurons were
  reconstructed, so otherwise all neighbours of a neuron could be from its own dataset.
- **Clusters** should have neurons of all groups.

## Clusters

A cell type should occur in every dataset, and about as often as expected. `cluster` starts at the
top of the dendrogram and splits it as long as both halves are balanced:

| `balance` | Accepts clusters with |
|---|---|
| `"proportional"`, the default | about the same share of each group as among all neurons. If FlyWire has twice as many neurons as hemibrain, a good cluster has, too |
| `"equal"` | about as many neurons of each group |

`cc.EqualBalance` and `cc.ProportionalBalance` have limits that can be changed, and
your own function works, too.

An unbalanced split ends the search in that part of the dendrogram. If a type exists in one dataset
only, this can keep many types together, and you get a warning. `max_height` then says above which
height to split in any case. Neurons that are not linked through any neighbours are never in the
same cluster.

To cut without looking at groups, for example with a single dataset, use `n=` for a number of
clusters or `height=`.

## Dendrograms without all distances

The distances between 100,000 neurons need 40 GB. cocoa only joins neurons and clusters that are
linked by neighbours, where the heights are exact, and never needs the rest. In our tests, ten
neighbours per group gave clusters that agree with known types as well as those from all distances.

For small projects, `p.distances()` gives the full matrix for use with SciPy.

## Connections

`Neurons(edges=...)` accepts a table or a file in Feather, Parquet or CSV format. Common names of
columns are recognised, such as `pre_root_id` or `bodyId_pre`. Rows for each neuropil are summed.
Connections of a neuron with itself are left out, as these are nearly always mistakes in the
reconstruction.

`rois=` only counts synapses in some neuropils. This is the way to compare neurons that are cut off
in one of the datasets.
