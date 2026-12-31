# Examples

Short examples for the full interface. The [notebooks](notebooks.md) show complete analyses.

The examples require these imports:

```python
import cocoa as cc
import connecto as co
import numpy as np
import pandas as pd
import scipy
```

## Select neurons

```python
cc.Neurons(co.MaleCNS(), "superclass:cb_intrinsic")            # by annotation
cc.Neurons(co.MaleCNS(), "/FC1.*")                             # by type, with a regular expression
cc.Neurons(co.MaleCNS(), [10001, 10002])                       # by ID
cc.Neurons(ds, ds.ids("/FC1.*", side="right"))                 # one side only, recommended for hemibrain
cc.Neurons(co.MaleCNS(), ids, edges="file")                    # connections from the published file
cc.Neurons(co.MaleCNS(), ids, edges="mine.feather")            # connections from your own file
cc.Neurons(co.MaleCNS(), ids, rois=["LH(R)"])                  # only synapses in one neuropil
cc.Neurons(co.Fish2(), "/MF_.*", labels="type")                # use the field "type" as label
cc.Neurons("mine", ids, edges="edges.feather", labels=types)   # your own data

n.ids, n.edges, n.labels, n.annotations                        # access the data
```

## Align

```python
p = cc.align(a, b)                          # one group per dataset
p = cc.align(a, b, split_by="side")         # one group per dataset and side
p = p.subset("side != 'center'")            # remove midline neurons before clustering
p = cc.align(a)                             # a single dataset
p = cc.align(a, b, mapper=table)            # your own mapping: dataset, id, label

mapper = cc.GraphMapper(synonyms={"Giant Fiber": "DNp01"}, exclude=["KC"])
p = cc.align(a, b, mapper=mapper)
p = cc.align(a, b, mapper=cc.GraphMapper(min_share=0.1))   # stricter filter for labelling errors
mapper.map(pd.concat([a.labels, b.labels]))                # only calculate the shared labels
```

## Embed and cluster

Each step returns the project, so steps can be chained. Required steps that have not been run are run with default
settings. Repeating a step removes all results that were based on the previous one.

```python
p.find_neighbors(k=10, per="group")         # nearest neighbours in each group
p.embed(min_dist=0.1)                       # UMAP
p.build_dendrogram()                        # Ward's method
p.cluster()                                 # balanced clusters, in the column "cluster"
p.cluster(balance="equal", column="equal")
p.cluster(max_height=5, column="forced")    # always split above this height
p.cluster(n=20, column="twenty")            # a fixed number of clusters
```

## Results

```python
p.table()                                   # pandas, one row per neuron
p.neurons["mine"] = values                  # add your own columns
p.neighbors["connectivity"].indices         # row numbers of the neighbours
p.embeddings["connectivity"]                # x and y
p.dendrograms["connectivity"]               # a linkage for scipy.cluster.hierarchy
p.features["connectivity"].X                # a scipy.sparse matrix
p.features["connectivity"].columns          # describes the columns
p.distances()                               # all distances, for up to 10,000 neurons
p.history                                   # every step with its settings
```

All results have one row per neuron, in the order of `p.neurons`. IDs are only unique within a dataset. Use row numbers, or
`dataset` and `id` together.

Neurons that are not linked through nearest neighbours are joined at an infinite height in the dendrogram. SciPy cannot
plot infinite heights. Replace them first:

```python
Z = p.dendrograms["connectivity"].copy()
linked = np.isfinite(Z[:, 2])
Z[~linked, 2] = 1.1 * Z[linked, 2].max(initial=1)
scipy.cluster.hierarchy.dendrogram(Z, truncate_mode="lastp", p=500)    # plot at most 500 leaves
```

## Select part of a project

```python
q = p.subset("cluster == 5")                # a pandas query
q = p.subset("dataset == 'malecns' and side == 'left'")
q.embed().cluster()                         # results need to be calculated again
```

## Use other features

```python
p.add("nblast", neighbors=(indices, distances))   # row numbers of the nearest neighbours,
                                                  # and distances from 0 (identical) to 1
p.add("size", features=table)                     # one row per neuron
p.add("size", features=table, ids=table.index)    # if the rows are in a different order

p.combine(["connectivity", "nblast"], name="both")
p.embed("both").cluster("both", height=0.5)
```

Each step takes the name of the features to use. To compare two embeddings, use one as the starting point of the other:

```python
p.embed("connectivity")
p.embed("nblast", init="connectivity")
```

Indirect connections via one intermediate neuron, for a whole dataset:

```python
p = cc.align(fish)
p.add("2hop", features=cc.two_hop(fish, keep=200))
```

## Compare connections

```python
w = cc.type_connections(a, b, split_by="side")  # synapses, one column per group
cc.agreement(w)                                 # how often connections exist in another group, by strength

A, B = ["a_left", "a_right"], ["b_left", "b_right"]
d = cc.differences(w, A, B, baseline=[A, B])
d[d.q < 0.1]                                    # differences larger than expected from left/right variability

w = cc.type_connections(a, b, split_by="side", group_of="pre")
t = cc.t_test(w, A, B, min_synapses=(8, 11))    # the method of Berg et al. (2026)
t[t.different]

fewer = cc.noise.thin(n.edges, target=0.5)      # randomly remove half of the synapses
cc.Neurons(ds, n.ids, edges=fewer)
```

See [Comparing connections](comparing.md) for an explanation of the results.

## Save, open, show

```python
p.show()                                    # open the current project in the browser
p.save("project", neuropil="brain.ply")     # a file or URL
cc.show("project")                          # open a saved project in the browser
p = cc.open("project")                      # load it, including clusters edited in bigclust
p.info                                      # settings for bigclust
```

Each dataset has its own coordinate system. To show all neurons in the same space, provide transformed meshes:

```python
p.save("project", meshes={"flywire": "precomputed://https://.../flywire_in_malecns_space"})
```

A project can have several versions of the meshes, for example from before and after a new segmentation. Give each
version a name. The first one is shown at the start, and the others only need the datasets that differ from it:

```python
p.save(
    "project",
    meshes={
        "new": {"malecns": "precomputed://gs://.../new", "flywire": "precomputed://https://.../flywire"},
        "old": {"malecns": "precomputed://gs://.../old"},
    },
    mesh_ids={"old": "old_id"},   # only if neurons have other IDs in that version: the column with them
)
```

In the browser, you can switch between the versions or show two at the same time. See the
[guide of bigclust](https://github.com/flyconnectome/bigclust-web/blob/main/docs/user-guide.md#compare-versions-of-the-meshes).
