# Comparing connections

Two connectomes always differ in the strength of their connections, even between the two hemispheres of one brain. This
page explains how to count synapses between cell types, and how to find connections that differ more than expected.

## Synapses between types

```python
fw = cc.Neurons(co.FlyWire(), "superclass:central", edges="file")
mcns = cc.Neurons(co.MaleCNS(), "superclass:cb_intrinsic", edges="file")

w = cc.type_connections(fw, mcns, split_by="side")
```

`w` has one row per type-to-type connection, with the synapse count for each group:

| pre | post | flywire_left | flywire_right | malecns_left | malecns_right |
|---|---|---|---|---|---|
| vLN27 | DM4_adPN | 65 | 40 | 32 | 20 |

Only types with neurons in all groups are included. With `split_by="side"`, connections are assigned to the side of the
*postsynaptic* neuron, and midline neurons are excluded.

`w` is a regular pandas table:

```python
w.corr()                                    # correlation between groups
(w > 0).value_counts(normalize=True)        # in which groups connections exist
w.loc[("vLN27", "DM4_adPN")]                # a single connection
w.loc["vLN27"]                              # all outputs of a type
```

`cc.agreement(w)` calculates how often a connection of a given strength is also present in another group. In the central
brain, 36% of the connections with a single synapse on the left side of the male CNS also exist on its right side. For
connections with 11 to 20 synapses, it is 96%.

## Finding differences

There are two methods:

| | `cc.differences` | `cc.t_test` |
|---|---|---|
| Method | compares each difference with those between the two sides of a brain | t-test of Berg _et al._ (2026) |
| Variance | estimated from all connections of similar strength | estimated for each connection from its left and right side |
| Expected strength | by default relative to the other connections of both types | the same in both brains, after scaling |
| Use it for | new analyses | repeating or extending the published analysis |

### `differences`

For connections with 11 to 20 synapses (left and right combined), the variance between the two sides of one brain is
about three times larger than expected from counting statistics. It is even larger for stronger connections.
`cc.differences` uses this left/right variability as a baseline:

```python
FW, MCNS = ["flywire_left", "flywire_right"], ["malecns_left", "malecns_right"]

d = cc.differences(w, FW, MCNS, baseline=[FW, MCNS])
d[d.q < 0.1]
```

1. It calculates the `expected` number of synapses in the second brain, based on the other connections of the
   presynaptic and the postsynaptic type. This corrects for differences in completeness and in the number of neurons.
2. It compares the deviation from this number with the deviations between left and right, for connections of similar
   strength.
3. It requires the difference to be present on both sides, in the same direction. Reconstruction errors in single
   neurons rarely affect both sides in the same way.

`p` is the fraction of baseline connections that deviate at least as much. `q` is `p` corrected for multiple testing: at
most about 10% of the connections with `q < 0.1` are expected to be false positives. A small number of real differences
may not reach a low `q`, so also check the first rows of the table.

In the central brains of FlyWire and the male CNS, 269,000 connections have enough synapses for this comparison. About
5,500 of them have `q < 0.1`.

As a control, we compared the left and right side of each brain, using the other brain as the baseline. Without real
differences, 5% of the connections should have `p < 0.05`. The control gives 3 to 7%, and the comparison of the two
brains 14%.

#### `ratio` and `fold`

`ratio` compares the synapse counts after correcting for the total number of synapses in each group. `fold` compares them
with the `expected` count, and is therefore relative to the other connections of both types. The two can disagree. pC1a
has almost three times as many synapses in the male CNS as in FlyWire, but its connection to itself has not changed:

| pre | post | FlyWire (left, right) | male CNS (left, right) | ratio | fold |
|---|---|---|---|---|---|
| pC1a | pC1a | 173, 181 | 194, 193 | 0.85 | 0.23 |

`ratio` is close to 1. `fold` is low, because the other connections of pC1a are much stronger in the male CNS. With
`scale="total"`, `fold` is the same as `ratio`.

#### Choosing groups

- Include both sides of *each* brain in `baseline`. Some datasets are more symmetric than others.
- Compare two pairs of groups if possible. A single pair has much less statistical power.
- Each pair of groups needs at least `min_synapses` (10) synapses for a connection, in both brains combined. Connections
  that are strong on the left but almost missing on the right side of both brains are therefore excluded.
- If one dataset has several times more synapses than the other, always compare two pairs. Single pairs detect very few
  differences in this case, and are biased towards one direction.
- For hemibrain, compare only the right side. The same group cannot be used in two pairs.

### `t_test`

Berg _et al._ (2026), ["Sexual dimorphism in the complete _Drosophila_ male central nervous system
connectome"](https://doi.org/10.1016/j.cell.2026.08.015), used a t-test to find dimorphic connections between FlyWire and
the male CNS. `cc.t_test` implements this method:

```python
d = cc.t_test(w, FW, MCNS, min_synapses=(8, 11), scale=0.79)
d[d.different]
```

1. The synapse counts of the male CNS are scaled by 0.79, because it has more synapses than FlyWire. By default, cocoa
   uses the ratio of the total counts, which is 0.78 for the example above.
2. The square roots of the counts are compared with a two-sample t-test. The left and right side of each brain are the
   two samples.
3. The p-values are corrected for multiple testing (Benjamini-Hochberg).
4. A connection is `different` if the corrected p-value is at most 0.1 and the strength differs by at least 30%.
   Connections with fewer than 8 synapses in FlyWire and fewer than 11 in the male CNS are considered noise.

Applied to the [published t-values](https://github.com/flyconnectome/2025malecns), steps 3 and 4 reproduce the published
numbers. The synapse counts of `type_connections` agree with the published ones for about 95% of the connections. The
results for a single connection can still differ from the paper:

- The paper assigned connections to the side of the *presynaptic* neuron. cocoa uses the postsynaptic neuron.
- The paper included more neurons, such as sensory and visual projection neurons.
- The paper then corrected the result by hand, based on whether the cell types are dimorphic. cocoa does not do this.

### Why there are two methods

A t-test with only two samples per brain cannot estimate the variance of a single connection reliably. If both sides
happen to have the same count, the estimated variance is zero and the p-value is 0, even for weak connections. Berg
_et al._ describe this limitation. They reviewed the results at the level of cell types, and suggest variance estimates
for the whole population as an improvement. `cc.differences` implements this idea.

We compared both methods on simulated brains with 62,000 connections, of which 6,500 differ, and on real data:

| | `differences` | `t_test` |
|---|---|---|
| Simulation: differences found | 2,683 | 261 |
| Simulation: of these, false positives | 11% | 54% |
| Simulation without differences: connections found | 0 | 145 |
| Left compared with right side, in FlyWire and the male CNS | 0 | 1,628 |
| FlyWire compared with the male CNS (central brain) | 5,509 | 7,745 |

846 connections are found by both methods. The connections found by `t_test` are weaker: their median is 21 synapses in all
four groups combined, compared with 117 for `differences`. The simulation assumes that the variability
between brains is the same as between the sides of a brain.

!!! warning "Interpreting differences"

    With one brain per sex, differences between the sexes cannot be distinguished from differences between individuals,
    ages or methods of data acquisition. Two brains of the same sex may also differ more than the two sides of one brain.

    Differences can also be caused by cell types that were defined differently in the two datasets. Always inspect the
    neurons before drawing conclusions.

    Datasets do not define the side of a neuron in the same way. By default, synapses from both sides are therefore added
    up. `cc.type_connections(..., across=True)` counts connections within and between hemispheres separately.

## Simulating completeness

No connectome is complete. In hemibrain, FlyWire, the male CNS and MANC, only 40 to 45% of the postsynapses are on
reconstructed neurons. The functions in `cc.noise` simulate the effect of completeness on the synapse counts. They are not
part of the method of Berg _et al._, and are not suited to test for differences.

`thin` randomly removes synapses. Use it to test whether a result, such as a clustering, depends on the completeness of
the data:

```python
male, female = (ds.client.fetch_roi_completeness() for ds in (co.MaleCNS(), co.FlyWire()))   # from neuPrint
ids = mcns.ids
n = cc.Neurons(co.MaleCNS(), ids, by_roi=True)

fewer = cc.noise.thin(n.edges, seen=male, target=female)         # reduce to the completeness of FlyWire
p = cc.align(cc.Neurons(co.MaleCNS(), ids, edges=fewer))         # use the result like any other connections
```

`sample` simulates a second reconstruction of the same brain. It first draws the number of missed synapses based on the
number of observed synapses, and then draws which of all synapses are found. Connections without any observed synapse
remain missing, and the strength of connections with only a few synapses is overestimated. Sum up the connections between
types first, which is much faster and gives the same result:

```python
mapping = cc.GraphMapper().map(pd.concat([mcns.labels, fw.labels]))
types = cc.label_edges(n.edges, mapping[mapping.dataset == "malecns"])
draws = cc.noise.sample(types, seen=male, target=female, n=1000)
draws.loc[("vLN27", "DM4_adPN")].quantile([0.025, 0.975])
```

This simulation underestimates the variability between brains. For connections of antennal lobe neurons with more than 10
expected synapses, 67% of the FlyWire counts are outside the simulated 95% range. But this is also the case for 56 to 59%
of the counts on the *other side of the same brain*. Missing synapses are therefore only one of several sources of
variability. For example, reconstructions can also miss entire branches.

The connection from vLN27 to DM4_adPN has 52 synapses in the male CNS. The simulated range for FlyWire is 38 to 66, and the
actual count is 105. Compared with the variability between left and right, this is not unusual (`p` = 0.2).
