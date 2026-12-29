# Coming from version 0.3

The interface has changed completely in version 1.0. Code for version 0.3 no longer works. To install the old version:

```bash
pip install git+https://github.com/flyconnectome/cocoa.git@v0.3.1
```

[`Project`][cocoa.Project] replaces the `Clustering` class, with one method per analysis step.
[connecto](https://schlegelp.github.io/connecto/) now fetches the data.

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
| `cc.Comparison(a, b).compile().adj_` | `cc.type_connections(a, b)`, see [Comparing connections](comparing.md) |
| `comp.plot_edge_prob()`, `comp.plot_pairwise_edgeweights()` | `cc.agreement(w)` |
| `GroundTruthModel(ds).compile().sample(...)` | `cc.noise.sample(...)` or `cc.noise.thin(...)`. Use `cc.differences` or `cc.t_test` to test for differences |
| `cc.GraphMapper(a, b).compile().mappings_` | `cc.GraphMapper().map(pd.concat([a.labels, b.labels]))` |

## Changes in the results

- **FlyWire** now uses the newer "Princeton" synapses. Use `co.FlyWire(synapses="buhmann")` for the synapses that were
  used in the 2024 publications.
- **Labels** from other datasets that are likely to be errors are [ignored](concepts.md#finding-shared-labels).
  `cc.GraphMapper(min_share=0)` restores the old behaviour.
- **BANC** neurons are also matched by their annotated types in other datasets.
- **Groups** are only used for neurons without a type when analysing a single dataset.
  `cc.GraphMapper(prefer_groups=True)` restores the old behaviour.
- **Clusters** are based on a dendrogram of nearest neighbours instead of all distances. In our tests, both agreed equally
  well with known cell types.
- **`cn_frac`** is lower, because small fragments now count as partners.

## Removed features

The flow models and `PotentialConnectivityModel`, which assigned synapses of fragments to the nearest neuron. They are
still available in version 0.3.1.
