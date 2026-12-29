# Concepts

## Labels

A label is any name given to a neuron: its cell type, the matching type in another dataset, or the number of a group of
neurons that has no type yet. A neuron can have several labels. An example from the male CNS:

| dataset | id | label | source | vocabulary | own |
|---|---|---|---|---|---|
| malecns | 10001 | DNp01 | type | malecns | True |
| malecns | 10001 | Giant Fiber | hemibrainType | hemibrain | False |

- `source` is the annotation field that the label comes from.
- `vocabulary` is the dataset that defined the name.
- `own` is True for names defined by the neuron's own dataset.

The male CNS also has groups. They approximate cell types within the dataset, and are usually finer. Their labels look
like "mcns_group_10063" and have no vocabulary.

`Neurons.labels` contains the labels of *all* neurons in the dataset, because partners need labels as well.

cocoa has a [`Recipe`][cocoa.Recipe] for the most common [datasets](datasets.md), which defines the annotation fields
that are used as labels. For other datasets, or to change the default:

```python
cc.Neurons(ds, labels="type")                         # one field of the annotations
cc.Neurons(ds, labels=["cell_type", "synonym"])       # several fields, most specific first
cc.Neurons(ds, labels={123: "MBON01", 456: "MBON02"}) # one label per neuron
cc.Neurons(ds, labels=table)                          # a table with the columns id and label
```

## Finding shared labels

Datasets often use different names for the same cell type. cocoa builds a graph in which neurons are connected to
their labels. Compound labels such as "PS008,PS009" are connected to their parts:

```
hemibrain 1  ──  PS008  ──┐
                          ├──  PS008,PS009  ──  male CNS 7
hemibrain 2  ──  PS009  ──┘
```

[How labels are aligned](aligning.md) shows the method step by step.

All neurons in a connected component belong together. In this example, these are all three neurons. Each component is
then split into the smallest groups that contain neurons from all datasets in similar proportions. If both datasets
distinguish PS008 and PS009, the two types are therefore kept apart.

Exclude labels that are much broader than a cell type, such as cell classes. They connect many types to one large
component, which is slow to split.

Annotation errors can have the same effect. If a single one of 1,400 KCg-m neurons is labelled KCab in another dataset,
all KCg-m and KCab neurons are connected. cocoa therefore ignores a label from another dataset if both of these are true:

- Fewer than 5% (`min_share`) of the neurons with this label have the neuron's type.
- The label does not fit this type: fewer than 5% of its neurons have the label, or fewer than half if the label mostly
  belongs to other types.

Labels that are the same as the type, with or without its suffix, are always kept: "FB4P" fits the type "FB4P_a".

This is most important for datasets that are still being annotated, such as BANC. You get a warning if a shared label
combines more than 20 types of one dataset.

Neurons without a match in the other datasets have no shared label. They can still be compared by their partners, but
are not used as partners themselves.

`p.mapping` contains the result. To see why neurons were matched, extract the part of the graph around a label:

```python
mapper = cc.GraphMapper()
G = mapper.graph(pd.concat([hb.labels, mcns.labels]), around="PS008")    # a networkx graph
```

To change the result, adjust the mapper or provide your own mapping:

```python
mapper = cc.GraphMapper(synonyms={"Giant Fiber": "DNp01"}, exclude=["KC"])
p = cc.align(hb, mcns, mapper=mapper)

p = cc.align(hb, mcns, mapper=my_mapping)     # a table with dataset, id and label
```

`strict=True` only matches labels of the same vocabulary. This avoids errors if two datasets use the same name for
different types, but results in fewer matches.

A shared label is named after the simplest label of its neurons. Labels that only few of these neurons have are not used as
names.

If a component can be split in several equally good ways, cocoa picks one of them. The result is reproducible.

A single dataset does not need matching. Each neuron gets its most specific label from the dataset itself. Names from
other datasets and groups are only used for neurons without a type. To use groups instead of types:

```python
p = cc.align(mcns, mapper=cc.GraphMapper(prefer_groups=True))
```

A mapping can be reused with `cc.align(..., mapper=p.mapping)`. This saves a few seconds.

## Groups

By default, each dataset is one group. `split_by="side"` splits each dataset by hemisphere, which effectively gives you
two replicates for most datasets. Labels and features are not affected.

Groups are used in two steps:

- **Nearest neighbours** are found in each group separately. Datasets differ in their completeness, so without groups
  the nearest neighbours of a neuron could all come from its own dataset.
- **Clusters** should contain neurons from all groups.

Two things to consider when splitting by side:

- Midline neurons form a separate and usually very small group. This can prevent clusters from being split. Remove
  midline neurons before clustering: `p = p.subset("side != 'center'")`.
- The left hemisphere is mostly missing from the hemibrain. Use only its right side:
  `cc.Neurons(ds, ds.ids("/FC1.*", side="right"))`.

## Clusters

A cell type should occur in every dataset, with a similar number of neurons. `cluster` starts at the top of the
dendrogram and splits it as long as both halves are balanced:

| `balance` | Requirement |
|---|---|
| `"proportional"` (default) | Each group has about the same share of the cluster as of all neurons. For example, if FlyWire has twice as many neurons as hemibrain, it should also have about twice as many in each cluster. |
| `"equal"` | Each group has about the same number of neurons. |

Use `cc.EqualBalance` and `cc.ProportionalBalance` to change the limits, or provide your own function.

Splitting stops at the first unbalanced split in each branch of the dendrogram. Types that only exist in one dataset can
therefore prevent the types around them from being separated. cocoa warns you if this happens. `max_height` forces all
splits above a given height. Neurons without a link through nearest neighbours are always in different clusters.

To cut the dendrogram without using groups, for example with a single dataset, set the number of clusters (`n=`) or a
height (`height=`).

## Dendrograms without all distances

A matrix of all distances between 100,000 neurons requires 40 GB. cocoa only calculates distances between clusters that
are linked by nearest neighbours. These heights are exact. In our tests with ten neighbours per group, the resulting
clusters agreed with known cell types as well as clusters based on all distances.

For small projects, `p.distances()` returns the full matrix for use with SciPy.

## Connections

`Neurons(edges=...)` accepts a table or a file in Feather, Parquet or CSV format. Common column names such as
`pre_root_id` or `bodyId_pre` are recognised. Rows for different neuropils are summed. Connections of a neuron with
itself are removed, because they are almost always reconstruction errors.

`rois=` restricts the comparison to synapses in the given neuropils. Use this for neurons that are truncated in one of
the datasets.
