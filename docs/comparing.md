# Comparing connections

Which connections differ between two brains? The difficulty is not to find differences, but to know which
of them mean something.

## Synapses between types

```python
fw = cc.Neurons(co.FlyWire(), "superclass:central", edges="file")
mcns = cc.Neurons(co.MaleCNS(), "superclass:cb_intrinsic", edges="file")

w = cc.type_connections(fw, mcns, split_by="side")
```

`w` is a table with one row per connection between two types, and its synapses in each group:

| pre | post | flywire_left | flywire_right | malecns_left | malecns_right |
|---|---|---|---|---|---|
| vLN27 | DM4_adPN | 65 | 40 | 32 | 20 |

Types that a group does not have are left out, as their connections would only be missing because the
neurons are. With `split_by="side"`, connections are counted by the side of the *postsynaptic* neuron, and
neurons on the midline are left out.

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
than counting errors would explain: for connections with 11 to 20 synapses on both sides together, the
variance is three times as large as that of chance, and more for stronger ones. `cc.differences` uses this as its yardstick:

```python
FW, MCNS = ["flywire_left", "flywire_right"], ["malecns_left", "malecns_right"]

d = cc.differences(w, FW, MCNS, baseline=[FW, MCNS])
d[d.q < 0.1]
```

1. It works out how many synapses are `expected` in the second brain, given how many both types have
   with others. That accounts for datasets of different completeness, and for types with different
   numbers of neurons.
2. It measures how far each connection is from that, compared with what is usual between the two sides of a
   brain for connections of similar strength.
3. With both sides of each brain, a difference must be there on both, in the same direction. This is what
   makes the difference: mistakes in single neurons, such as damage, are rarely the same on both. Types that
   the two datasets define differently are, so check these first.

`p` is how rare such a difference is in the baseline. `q` accounts for testing many connections: among all
rows with `q < 0.1`, expect at most about 10% to be false, that is, no more different than two sides of a
brain. A few differences alone cannot reach a small `q`, however large they are, so look at the first
rows of the table, too.

In the central brains of FlyWire and the male CNS, 269,000 connections are strong enough to compare. About
5,500 of these have `q < 0.1`.

As a check, we compared the two sides of each brain, judged by those of the other: 3 to 7% of the connections
have `p < 0.05`, close to the 5% to expect without differences. Between the two brains, it is 14%. None has
`q < 0.1` in this check, but that says little, as a single pair of groups finds none between the two brains
either.

### Relative to what?

`fold` says how many times stronger a connection is than expected, which is relative to the other connections
of its two types. `ratio` only accounts for the total size of the datasets. An example is pC1a, which has
nearly three times as many synapses in the male CNS:

| pre | post | FlyWire (left, right) | male CNS | ratio | fold |
|---|---|---|---|---|---|
| pC1a | pC1a | 173, 181 | 194, 193 | 0.85 | 0.23 |

This connection is about as strong in both brains, while most others of pC1a are stronger in the male. So it
is weaker than expected. If a type changes that much, look at both numbers, and at the type as a whole.
`scale="total"` makes `fold` the same as `ratio`.

### Choosing groups

- Put both sides of *each* of the brains that you compare into `baseline`. Some brains are more
  symmetric than others.
- Compare two pairs of groups if you can. A single one finds much less.
- Connections need at least `min_synapses` (10) in both brains together, for every pair. So one that is
  strong on the left and nearly missing on the right of both brains is left out.
- One dataset can have several times more synapses than the other, but compare two pairs then. A single one
  finds hardly any differences in this case, and those in one direction more easily.
- With only one side of a brain, such as in hemibrain, compare a single pair. The same group cannot be in two.

!!! warning "What a difference means"

    With one brain of each sex, there is no way to tell apart what is due to sex, to the individual, to
    age, or to how the data was made. Whatever is the same on both sides of a brain counts, including
    wrong types. Look at the neurons before you draw conclusions.

    The same goes for the definition of a side. It is not the same in all datasets, which is why
    synapses from both sides are added up. `cc.type_connections(..., across=True)` keeps them apart.

    The yardstick is how much the two sides of one brain differ. Two brains of the same sex may well differ
    more than that, but one brain of each sex cannot show it.

## What completeness explains

No dataset is complete. In hemibrain, FlyWire, the male CNS and MANC, only 40 to 45% of the postsynapses are
on neurons that have been reconstructed. `cc.noise` shows what that does:

```python
male, female = (ds.client.fetch_roi_completeness() for ds in (co.MaleCNS(), co.FlyWire()))   # from neuPrint
ids = mcns.ids
n = cc.Neurons(co.MaleCNS(), ids, by_roi=True)

fewer = cc.noise.thin(n.edges, seen=male, target=female)         # not more complete than FlyWire
p = cc.align(cc.Neurons(co.MaleCNS(), ids, edges=fewer))         # use it like any other connections
```

`thin` leaves out synapses at random. That is useful to see whether a result, such as clusters, depends on how
complete the data is.

`sample` answers another question: what could another reconstruction of the same brain look like? It first
draws how many synapses may have been missed, given those that were seen, and then which of all of these
would be found. Connections that were missed altogether stay missing, and those with only a few synapses
come out somewhat too strong. Add up connections between types first, which is much faster and just as
exact:

```python
mapping = cc.GraphMapper().map(pd.concat([mcns.labels, fw.labels]))
types = cc.label_edges(n.edges, mapping[mapping.dataset == "malecns"])
draws = cc.noise.sample(types, seen=male, target=female, n=1000)
draws.loc[("vLN27", "DM4_adPN")].quantile([0.025, 0.975])
```

This is **not** enough to judge whether two brains differ. For connections of antennal lobe neurons with
more than 10 expected synapses, 67% of those in FlyWire are outside the range that the simulation gives for
95% of the cases. But so are 56 to 59% of those on the *other side of the same brain*. Brains vary for more
reasons than synapses that were missed one by one, for example because whole branches are missing. The
connection above has 52 synapses in the male CNS, for which the simulation gives 38 to 66 in FlyWire. It has
105 there. Compared with how much left and right differ, that is nothing unusual (`p` = 0.2).
