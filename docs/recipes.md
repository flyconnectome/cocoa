# Examples

The whole interface in short examples. They assume

```python
import cocoa as cc
import connecto as co
import pandas as pd
```

## Choose neurons

```python
cc.Neurons(co.MaleCNS(), "superclass:cb_intrinsic")            # an annotation
cc.Neurons(co.MaleCNS(), "/FC1.*")                             # a pattern for types
cc.Neurons(co.MaleCNS(), [10001, 10002])                       # IDs
cc.Neurons(co.MaleCNS(), ids, edges="file")                    # connections from the official file
cc.Neurons(co.MaleCNS(), ids, edges="mine.feather")            # or from your own
cc.Neurons(co.MaleCNS(), ids, rois=["LH(R)"])                  # synapses in one neuropil
cc.Neurons(co.Fish2(), "/MF_.*", labels="type")                # say what labels are
cc.Neurons("mine", ids, edges="edges.feather", labels=types)   # without connecto

n.ids, n.edges, n.labels, n.annotations                        # what is known
```

## Align

```python
p = cc.align(a, b)                          # one group per dataset
p = cc.align(a, b, split_by="side")         # and side
p = p.subset("side != 'center'")            # without neurons on the midline, before you make clusters
p = cc.align(a)                             # a single dataset
p = cc.align(a, b, mapper=table)            # your own shared labels: dataset, id, label

mapper = cc.GraphMapper(synonyms={"Giant Fiber": "DNp01"}, exclude=["KC"])
p = cc.align(a, b, mapper=mapper)
p = cc.align(a, b, mapper=cc.GraphMapper(min_share=0.1))   # ignore more names that do not fit
mapper.map(pd.concat([a.labels, b.labels]))                # only the shared labels
```

## Calculate

Every step returns the project, so they can be chained. Missing steps are made with default settings.
Repeating a step removes what was made from its previous result, such as clusters from an older dendrogram.

```python
p.find_neighbors(k=10, per="group")         # the most similar neurons, in every group
p.embed(min_dist=0.1)                       # UMAP
p.build_dendrogram()                        # Ward's method
p.cluster()                                 # balanced clusters, in the column "cluster"
p.cluster(balance="equal", column="equal")
p.cluster(max_height=5, column="forced")    # splits above this height in any case
p.cluster(n=20, column="twenty")            # whatever their mix
```

## Results

```python
p.table()                                   # pandas, one row per neuron
p.neurons["mine"] = values                  # add your own columns
p.neighbors["connectivity"].indices         # rows of the neighbours
p.embeddings["connectivity"]                # x and y
p.dendrograms["connectivity"]               # a linkage for scipy.cluster.hierarchy
p.features["connectivity"].X                # a scipy.sparse matrix
p.features["connectivity"].columns          # what its columns are
p.distances()                               # all distances, for up to 10,000 neurons
p.history                                   # every step with its settings
```

All of them have one row per neuron, in the order of `p.neurons`. IDs can occur in several datasets, so
use rows, or `dataset` and `id` together.

Neurons that no neighbours link are joined at an infinite height in the dendrogram, so that no cut puts
them together. SciPy cannot draw that, so replace it first:

```python
Z = p.dendrograms["connectivity"].copy()
linked = np.isfinite(Z[:, 2])
Z[~linked, 2] = 1.1 * Z[linked, 2].max(initial=1)                  # above all others
scipy.cluster.hierarchy.dendrogram(Z, truncate_mode="lastp", p=500)    # large ones can only be drawn in part
```

## Part of a project

```python
q = p.subset("cluster == 5")                # a query on the table
q = p.subset("dataset == 'malecns' and side == 'left'")
q.embed().cluster()                         # results are made anew, as they depend on all neurons
```

## Compare by more than connections

```python
p.add("nblast", neighbors=(indices, distances))   # rows of the most similar neurons, and
                                                  # distances from 0 (identical) to 1 (unrelated)
p.add("size", features=table)                     # one row per neuron
p.add("size", features=table, ids=table.index)    # in another order

p.combine(["connectivity", "nblast"], name="both")
p.embed("both").cluster("both", height=0.5)
```

Every step takes the name of what to work with. Start one layout from another to compare the two:

```python
p.embed("connectivity")
p.embed("nblast", init="connectivity")
```

Connections over one neuron in between, for a whole dataset:

```python
p = cc.align(fish)
p.add("2hop", features=cc.two_hop(fish, keep=200))
```

## Compare connections

```python
w = cc.type_connections(a, b, split_by="side")  # synapses, one column per group
cc.agreement(w)                                 # how often connections are found again, by strength

A, B = ["a_left", "a_right"], ["b_left", "b_right"]
d = cc.differences(w, A, B, baseline=[A, B])
d[d.q < 0.1]                                    # larger differences than between the sides of a brain

fewer = cc.noise.thin(n.edges, target=0.5)      # half of the synapses
cc.Neurons(ds, n.ids, edges=fewer)
```

[Comparing connections](comparing.md) explains what the results mean.

## Save, open, show

```python
p.show()                                    # in the browser, as it is now
p.save("project", neuropil="brain.ply")     # a file or a web address
cc.show("project")                          # a saved project
p = cc.open("project")                      # also with clusters from bigclust
p.info                                      # settings for bigclust, which are saved, too
```

Datasets have different coordinates. To see their neurons in one space, say where to find shapes that were
moved there:

```python
p.save("project", meshes={"flywire": "precomputed://https://.../flywire_in_malecns_space"})
```
