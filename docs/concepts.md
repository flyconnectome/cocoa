# Concepts

## Labels

A label is anything that neurons are called: a type, a name from another dataset, or the number of
a group that has no name yet. A neuron can have several. In the male CNS, for example:

| dataset | id | label | source | vocabulary |
|---|---|---|---|---|
| malecns | 10001 | DNp01 | type | malecns |
| malecns | 10001 | Giant Fiber | hemibrainType | hemibrain |

`source` is the column of the annotations, and `vocabulary` says whose name it is. The male
CNS also has groups, which approximate types within the dataset and are usually finer than these.
They get labels such as "mcns_group_10063", without a vocabulary. `Neurons.labels`
is this table for *all* neurons of the dataset, because partners need labels, too.

Which columns are labels depends on the dataset. cocoa has a [`Recipe`][cocoa.Recipe] for hemibrain
and the male CNS. For others, or to change it, say so:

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

Neurons that are connected this way belong together, here all three. They are then split into groups
that are as small as possible, as long as each has neurons of all datasets and their proportions
stay similar. So if both datasets tell PS008 from PS009, these stay apart.

Leave out labels that are much broader than a type, such as classes. They tie many types together,
which takes long to separate again.

Neurons that are left without a counterpart have no shared label. They can still be compared, by
their partners, but do not count as partners themselves.

The result is in `p.mapping`. To see why neurons were matched, look at everything that is
connected with a label:

```python
from cocoa.mapping import GraphMapper

mapper = GraphMapper()
G = mapper.graph(pd.concat([hb.labels, mcns.labels]), around="PS008")    # a networkx graph
```

To change it, in order of effort:

```python
mapper = GraphMapper(synonyms={"Giant Fiber": "DNp01"}, exclude=["KC"])
p = cc.align(hb, mcns, mapper=mapper)

p = cc.align(hb, mcns, mapper=my_mapping)     # a table with dataset, id and label
```

With `strict=True`, only labels of the same vocabulary match. That avoids mistakes when different
datasets use the same name for different neurons, but finds fewer matches.

When several ways to split a group are equally good, the choice is arbitrary, but always the same.

With a single dataset, there is nothing to match, and each neuron gets its most specific label.
Groups are only used for neurons without a type. To compare neurons by these finer groups instead:

```python
p = cc.align(mcns, mapper=GraphMapper(prefer_groups=True))
```

The mapping can be used again, which saves the few seconds that it takes:
`cc.align(..., mapper=p.mapping)`.

## Groups

By default, neurons are grouped by dataset. `split_by="side"` also separates left from right, so
that the two sides of a brain can be compared, too. This does not change labels or features. Groups
will matter for clusters, which should have neurons of all groups.

## Connections

`Neurons(edges=...)` accepts a table or a file in Feather, Parquet or CSV format. Common names of
columns are recognised, such as `pre_root_id` or `bodyId_pre`. Rows for each neuropil are summed.
Connections of a neuron with itself are left out, as these are nearly always mistakes in the
reconstruction.

`rois=` only counts synapses in some neuropils. This is the way to compare neurons that are cut off
in one of the datasets.
