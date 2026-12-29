# Code builder

Choose datasets, neurons and results, and get the code to run. It covers the basics. [Examples](recipes.md)
has the rest.

<div>
<cocoa-builder>This tool needs JavaScript. <a href="recipes.md">Examples</a> has code to start from.</cocoa-builder>
</div>

To run it, install cocoa with `pip install cocoa-connectomics`, and
[log in](https://schlegelp.github.io/connecto/get-started/credentials/) to the servers of the datasets once.

What the steps do:

1. `cc.Neurons` finds the neurons, their labels and their connections.
2. `cc.align` finds [labels that the datasets share](aligning.md), and describes every neuron by how many
   synapses it has with each of these types.
3. `p.embed` and `p.cluster` compare the neurons by this. [Concepts](concepts.md#clusters) explains
   how clusters are chosen.
