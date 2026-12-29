# Code builder

Select datasets, neurons and outputs to generate code for a basic analysis. [Examples](recipes.md) covers the full
interface.

<div>
<cocoa-builder>This tool requires JavaScript. See <a href="recipes.md">Examples</a> for code to start from.</cocoa-builder>
</div>

To run the code, install cocoa with `pip install cocoa-connectomics` and
[log in](https://schlegelp.github.io/connecto/get-started/credentials/) to the servers of the datasets.

The code has three main steps:

1. `cc.Neurons` selects neurons and fetches their labels and connections.
2. `cc.align` finds the [labels that the datasets share](aligning.md). It then counts how many synapses each neuron has
   with each of them.
3. `p.embed` and `p.cluster` compare the neurons by these counts. [Concepts](concepts.md#clusters) explains how clusters
   are chosen.
