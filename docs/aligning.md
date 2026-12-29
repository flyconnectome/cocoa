# How labels are aligned

Neurons can only be compared by their partners if these have the same names in all datasets. cocoa finds such
names by drawing neurons and labels as a graph. Go through the steps one by one, and change the neurons to see
what happens. The numbers of neurons are made up.

<div>
<cocoa-align>This illustration needs JavaScript. <a href="concepts.md#finding-shared-labels">Concepts</a>
explains the same in words.</cocoa-align>
</div>

This runs the same method as `cc.GraphMapper`, for two datasets. In cocoa, neurons can have more labels than two,
and there can be more datasets. [Concepts](concepts.md#finding-shared-labels) explains how to change the result.

For your own data, this shows what is connected with a label:

```python
import cocoa as cc
import connecto as co
import pandas as pd

hb, mcns = cc.Neurons(co.Hemibrain(), "/PS008.*"), cc.Neurons(co.MaleCNS(), "/PS008.*")
G = cc.GraphMapper().graph(pd.concat([hb.labels, mcns.labels]), around="PS008")    # a networkx graph
```
