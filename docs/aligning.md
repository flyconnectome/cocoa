# How labels are aligned

To compare neurons by their partners, the partners need the same labels in all datasets. cocoa finds these shared
labels with a graph of neurons and labels. The example below shows each step. The neuron counts are made up.

<div>
<cocoa-align>This illustration requires JavaScript. <a href="concepts.md#finding-shared-labels">Concepts</a>
describes the method in words.</cocoa-align>
</div>

The illustration uses the same algorithm as `cc.GraphMapper`, simplified to two datasets with one or two labels per
neuron. [Concepts](concepts.md#finding-shared-labels) explains how to adjust it.

[This notebook](https://github.com/flyconnectome/cocoa/blob/main/examples/1_malecns_flywire_mapping.ipynb) matches all cell types of the male CNS and FlyWire. To see the graph
around a label in real data:

```python
import cocoa as cc
import connecto as co
import pandas as pd

hb, mcns = cc.Neurons(co.Hemibrain(), "/PS008.*"), cc.Neurons(co.MaleCNS(), "/PS008.*")
G = cc.GraphMapper().graph(pd.concat([hb.labels, mcns.labels]), around="PS008")    # a networkx graph
```
