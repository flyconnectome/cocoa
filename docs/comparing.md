# Comparing connections

Which connections differ between two brains? The difficulty is not to find differences, but to know which
of them mean something.

## Synapses between types

```python
fw = cc.Neurons(co.FlyWire(), "superclass:central", edges="file")
mcns = cc.Neurons(co.MaleCNS(), "superclass:cb_intrinsic", edges="file")

w = cc.compare(fw, mcns, split_by="side")
```

`w` is a table with one row per connection between two types, and its synapses in each group:

| pre | post | flywire_left | flywire_right | malecns_left | malecns_right |
|---|---|---|---|---|---|
| vLN27 | DM4_adPN | 65 | 40 | 32 | 20 |

Types that a group does not have are left out, as their connections would only be missing because the
neurons are. With `split_by="side"`, connections are counted by the side of the *postsynaptic* neuron.

It is an ordinary table, so pandas is all you need for many questions:

```python
w.corr()                                    # correlation between groups
(w > 0).value_counts(normalize=True)        # in which groups connections exist
w.loc[("vLN27", "DM4_adPN")]                # a single one
w.loc["vLN27"]                              # all outputs of a type
```

`cc.agreement(w)` says how often a connection of a given strength is found again, and how strong it is
there. In the central brain, 36% of the connections with a single synapse on the left of the male CNS also
exist on its right, and 96% of those with 11 to 20.

## Which differences are unusual

Brains are not copies of each other. Even the left and right side of one brain differ, by much more
than counting errors would explain: for connections with 11 to 20 synapses, the variance is three times
as large as that of chance, and more for stronger ones. `cc.differences` uses this as its yardstick:

```python
d = cc.differences(
    w,
    ["flywire_left", "flywire_right"],
    ["malecns_left", "malecns_right"],
    baseline=[("flywire_left", "flywire_right"), ("malecns_left", "malecns_right")],
)
d[d.q < 0.1]
```

1. It works out what to `expect` in the second brain, given how many synapses both types have in
   total. That accounts for datasets of different completeness.
2. It measures how far each connection is from that, compared with what is usual between the two sides of a
   brain for connections of similar strength.
3. With both sides of each brain, a difference must be there on both, in the same direction. This is what
   makes the difference: mistakes, such as a wrong type or a damaged neuron, are rarely the same on both.

`p` is how rare such a difference is in the baseline. `q` accounts for testing many connections: among all
rows with `q < 0.1`, expect 10% to be false.

For the central brains of FlyWire and the male CNS, about 4,000 of 269,000 connections have `q < 0.1`.
As a check, the same for left against right finds none.

!!! warning "What a difference means"

    With one brain of each sex, there is no way to tell apart what is due to sex, to the individual, to
    age, or to how the data was made. Types can also be wrong on both sides. Look at the neurons before you
    draw conclusions.

    The same goes for the definition of a side. It is not the same in all datasets, which is why
    synapses from both sides are added up. `cc.compare(..., across=True)` keeps them apart.

## What completeness explains

In no dataset have all synapses been found. Only 40 to 45% of the postsynapses are on
neurons that have been reconstructed. `cc.noise` shows what that does:

```python
male, female = (ds.client.fetch_roi_completeness() for ds in (co.MaleCNS(), co.FlyWire()))
n = cc.Neurons(co.MaleCNS(), ids, by_roi=True)

fewer = cc.noise.sample(n.edges, seen=male, target=female)       # as complete as FlyWire
p = cc.align(cc.Neurons(co.MaleCNS(), ids, edges=fewer))         # use it like any other connections
```

It first draws how many synapses may have been missed, given those that were seen, and then which of all of
these would be found at another completeness. That is useful to see whether a result, such as clusters,
depends on how complete the data is.

If only connections between types matter, add them up first. This is much faster, and just as exact:

```python
mapping = cc.GraphMapper().map(pd.concat([mcns.labels, fw.labels]))
types = cc.label_edges(n.edges, mapping[mapping.dataset == "malecns"])
draws = cc.noise.sample(types, seen=male, target=female, n=1000)
draws.loc[("vLN27", "DM4_adPN")].quantile([0.025, 0.975])
```

It is **not** enough to judge whether two brains differ. For connections of antennal lobe neurons, 67% of those in
FlyWire are outside the range that the simulation gives for 95% of the cases. But so are 56 to 59% of
those on the *other side of the same brain*. Brains vary for more reasons than missing synapses.
The connection above has 32 synapses on the left of the male CNS, for which the simulation gives 22 to 45
in FlyWire. It has 65 there. Compared with how much left and right differ, that is nothing unusual (`p` = 0.2).
