![cocoa](https://raw.githubusercontent.com/flyconnectome/cocoa/main/docs/_static/cocoa.svg)

# cocoa

`cocoa` is a Python library for **co**mparative **co**nnectomics **a**nalyses. It compares neurons of
several connectomes by the cell types that they are connected with, finds the types that the datasets
have in common, and shows the result in [bigclust](https://flyconnectome.github.io/bigclust-web/).

```python
import cocoa as cc
import connecto as co

fw = cc.Neurons(co.FlyWire(), "/FC1.*")
mcns = cc.Neurons(co.MaleCNS(), "/FC1.*")

p = cc.align(fw, mcns, split_by="side")  # find shared types, and count synapses with each of them
p.embed().cluster()                      # UMAP embedding, and clusters with neurons from both datasets
p.table()                                # one row per neuron
p.show()                                 # open in the browser
```

It scales to large datasets. Comparing the optic lobes of FlyWire and the male CNS (167,000 neurons) takes
3 minutes and 5 GB of memory on a laptop.

cocoa supports hemibrain, FlyWire, the male CNS, MANC, BANC and Aedes. For other datasets, specify which
annotations contain cell types.

## Install

```bash
pip install cocoa-connectomics
```

You still import it as `cocoa`, a name that is reserved on PyPI. This is a release candidate of
version 1.0. Version [0.3.1](https://github.com/flyconnectome/cocoa/releases/tag/v0.3.1) is
[used differently](https://flyconnectome.github.io/cocoa/migration/).

Data is fetched by [connecto](https://schlegelp.github.io/connecto/), which explains
[how to log in](https://schlegelp.github.io/connecto/get-started/credentials/) to the servers of each
dataset.

## Documentation

- [Getting started](https://flyconnectome.github.io/cocoa/)
- [Code builder](https://flyconnectome.github.io/cocoa/builder/): choose datasets, neurons and results, and get the code
- [Concepts](https://flyconnectome.github.io/cocoa/concepts/): how neurons are matched and clusters found
- [How labels are aligned](https://flyconnectome.github.io/cocoa/aligning/): an interactive illustration
- [Comparing connections](https://flyconnectome.github.io/cocoa/comparing/): find connections that differ between two brains
- [Datasets](https://flyconnectome.github.io/cocoa/datasets/)
- [Gotchas](https://flyconnectome.github.io/cocoa/gotchas/): common mistakes that give misleading results
- [Examples](https://flyconnectome.github.io/cocoa/recipes/): the whole interface in short examples
- [Reference](https://flyconnectome.github.io/cocoa/reference/)
- [llms.txt](https://flyconnectome.github.io/cocoa/llms.txt): documentation for coding agents

The [notebooks](https://flyconnectome.github.io/cocoa/notebooks/) show complete analyses with their results:

- [`0_flywire_hemibrain_FC1-3`](https://github.com/flyconnectome/cocoa/blob/main/examples/0_flywire_hemibrain_FC1-3.ipynb): a small group of neurons
- [`1_malecns_flywire_mapping`](https://github.com/flyconnectome/cocoa/blob/main/examples/1_malecns_flywire_mapping.ipynb): which types of two datasets match
- [`2_malecns_flywire_optic_lobes`](https://github.com/flyconnectome/cocoa/blob/main/examples/2_malecns_flywire_optic_lobes.ipynb): 167,000 neurons
- [`3_banc_malecns`](https://github.com/flyconnectome/cocoa/blob/main/examples/3_banc_malecns.ipynb): a dataset that is still being annotated
- [`4_comparing_connections`](https://github.com/flyconnectome/cocoa/blob/main/examples/4_comparing_connections.ipynb): which connections differ between FlyWire and the male CNS

## Development

```bash
uv pip install -e ".[dev]"
pytest                 # offline
pytest -m network      # asks live servers, and needs logins
ruff check .
```

Feel free to open an issue or a pull request if you want a specific dataset added.
