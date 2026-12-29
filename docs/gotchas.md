# Gotchas

These problems do not raise an error, but can give misleading results.

## Too few clusters

### Midline neurons

With `split_by="side"`, midline neurons form a separate group. It usually contains only a few neurons. Clusters should
contain neurons from all groups, so a few midline neurons can prevent most splits. Remove them before clustering:

```python
p = cc.align(fw, mcns, split_by="side")
p = p.subset("side != 'center'")
```

### Types that exist in only one dataset

Sex-specific types, for example, have no match in the other dataset. `cluster` stops at the first unbalanced split, so such a
type can keep the types around it together. Use `max_height` to force all splits above a given height:

```python
p.cluster(max_height=5, column="forced")
```

### Clumping

A few wrong or very broad labels can connect many unrelated types. All of these types then get the same shared label.
Different partners are counted as one type, which makes neurons more similar than they are.

A single neuron is enough. For example, one BANC neuron of the type AVLP059 is matched to a photoreceptor (R7p) in the male CNS.
This connects AVLP059 with about 900 R7 neurons.

By default, cocoa ignores labels that are likely to be errors. With this filter, a shared label combines at most 8 types for
FlyWire and the male CNS, and 12 types for BANC and the male CNS. Without it (`min_share=0`), a single label for BANC and the male
CNS combines 60 types and 4,000 neurons. Errors that are not detected mostly affect datasets that are still being
annotated.

`align` prints the largest shared labels if they combine more than 10 types, and shows a warning above 20. To check
this yourself, count the types for each shared label:

```python
labels = pd.concat([banc.labels, mcns.labels])
own = labels[labels.own].drop_duplicates(["dataset", "id"])
types = p.mapping.merge(own, on=["dataset", "id"], suffixes=("_shared", "_type"))
types.groupby(["label_shared", "dataset"]).label_type.nunique().nlargest(10)
```

To find out what connects the types, inspect the graph around the label. The full graph can have thousands of nodes, so
start with the neurons that have the label, and their other labels:

```python
import networkx as nx

G = cc.GraphMapper().graph(labels, around="Tr flexor MN")
near = nx.ego_graph(G, "Tr flexor MN", radius=2)
[n for n, d in near.nodes(data=True) if "dataset" not in d]    # labels
```

Then exclude the responsible label or use a stricter filter:

```python
mapper = cc.GraphMapper(exclude=["some label"], min_share=0.1)
p = cc.align(banc, mcns, mapper=mapper)
```

See [How labels are aligned](aligning.md) for an illustration.

## Missing neurons or labels

### Compound types

Some types combine several names. FlyWire has no type "FC1A", because these neurons have the type "FC1A,FC1B,FC1F". Use a
pattern to find them:

```python
cc.Neurons(co.FlyWire(), "/FC1.*")
```

### Patterns match the start of a name

`"/DNa01"` also matches a type such as "DNa010". Use `"/DNa01$"` for an exact match.

### Annotations differ between datasets

The same class of neurons has a different name in each dataset. Descending neurons are "descending" in FlyWire and BANC,
"descending_neuron" in the male CNS, and "descending neuron" in MANC. Check the values first:

```python
co.MaleCNS().annotations.get().superclass.value_counts()
```

### Labels must exist in all datasets

Only labels that occur in *all* datasets are used. If you add FlyWire to a comparison of BANC and the male CNS, all types of the
nerve cord are lost. Compare two datasets at a time, or only use neurons in the brain.

## Misleading numbers

### The left side of the hemibrain

The left hemisphere is mostly missing from the hemibrain. Use only neurons on the right side:

```python
ds = co.Hemibrain()
hb = cc.Neurons(ds, ds.ids("/FC1.*", side="right"))
```

### Synapse counts differ between datasets

Synapse counts depend on the synapse detection and on the completeness of a dataset. In the central brain, the male CNS has
about 30% more synapses between typed neurons than FlyWire. Do not compare raw counts. `align` uses the cosine distance,
which only depends on relative strength. For single connections, see [Comparing connections](comparing.md).

### FlyWire has two sets of synapses

cocoa uses the newer "Princeton" synapses. Counts therefore differ from the publications of 2024. Use
`co.FlyWire(synapses="buhmann")` to reproduce these.

### Low `cn_frac`

`cn_frac` is the fraction of a neuron's synapses that are used for the comparison. If it is low, the neuron is compared by a
small part of its connections. Check these neurons before interpreting their clusters:

```python
p.neurons.nsmallest(20, "cn_frac")
```

`cn_frac` also depends on the source of the connections. It is higher with `edges="file"` for hemibrain and FlyWire,
because these files do not contain small fragments.

### `type_connections` only uses the selected neurons

Synapses with other neurons are not counted. Select all neurons in the brain regions that you want to compare.

## IDs and scripts

### IDs lose digits

IDs in FlyWire and BANC have 18 digits. Excel only keeps 15 digits, and changes the rest to zeros. pandas also rounds IDs if
a column contains missing values. Read them as text or as nullable integers:

```python
pd.read_csv("neurons.csv", dtype={"id": "Int64"})
```

### IDs are only unique within a dataset

The same ID can exist in several datasets. Always use `dataset` and `id` together when you merge tables.

### `p.show()` in a script

`p.show()` serves the project while Python is running. In a script, it stops when the script ends. Use a notebook, start the
script with `python -i`, or save the project with `p.save()`.
