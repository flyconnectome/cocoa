# Coming from version 0.3

Version 1.0 is used differently, and old code does not run with it. To keep using the old version:

```bash
pip install git+https://github.com/flyconnectome/cocoa.git@v0.3.1
```

What was one large `Clustering` is now a [`Project`][cocoa.Project] with a step for each result. Data
is fetched by [connecto](https://schlegelp.github.io/connecto/).

| 0.3 | 1.0 |
|---|---|
| `cc.FlyWire().add_neurons("FC1A")` | `cc.Neurons(co.FlyWire(), "FC1A")` |
| `cc.FlyWire(cn_object=...)` | `cc.Neurons(co.FlyWire(), ..., edges=...)` |
| `cc.FlyWire(label="left").add_neurons(..., sides="left")` | `cc.align(..., split_by="side")` |
| `ds.get_annotations()` | `co.FlyWire().annotations.get()` |
| `cc.Clustering(a, b).compile()` | `cc.align(a, b)` |
| `cl.vect_` | `p.features["connectivity"].X` and `.columns` |
| `cl.dists_` | `p.distances()`, for up to 10,000 neurons |
| `cl.get_linkage()` | `p.build_dendrogram()`, then `p.dendrograms["connectivity"]` |
| `cl.extract_homogeneous_clusters()` | `p.cluster()` |
| `cl.to_table(clusters=...)` | `p.table()` |
| `cl.plot_umap()` | `p.embed()`, then `p.embeddings["connectivity"]` or `p.show()` |
| `cl.to_bigclust_project(path)` | `p.save(path)` |
| `cc.GraphMapper(a, b).compile().mappings_` | `cc.GraphMapper().map(pd.concat([a.labels, b.labels]))` |

## What is different in the results

- **FlyWire** has the newer "Princeton" synapses. `co.FlyWire(synapses="buhmann")` has those that the
  publications of 2024 are based on.
- **Labels**: names from other datasets that do not fit the type of a neuron are
  [ignored](concepts.md#finding-shared-labels). `cc.GraphMapper(min_share=0)` uses all of them, as before.
- **BANC** neurons are also matched by the names of matching types in other datasets.
- **Groups** are only used for neurons without a type, if there is a single dataset.
  `cc.GraphMapper(prefer_groups=True)` prefers them, as before.
- **Clusters** come from a dendrogram that only knows the most similar neurons. In our tests, they
  agree with known types as well as those from all distances.
- **`cn_frac`** is lower, as small fragments of neurons count as partners.

## What is gone

`Comparison` and the models of noise and of flow are not part of 1.0. The first two are to
come back in a new form, see [the plan](PLAN.md). The last version with them is 0.3.1.
