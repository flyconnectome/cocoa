# Datasets

Data comes from [connecto](https://schlegelp.github.io/connecto/), so any dataset that it knows can be
used. For these, cocoa also knows which annotations are labels:

| Dataset | Labels | All connections as a file |
|---|---|---|
| `co.Hemibrain()` | types, also without their suffix: "FB4P_a" is a "FB4P", too | yes, between traced neurons |
| `co.FlyWire()` | types, and names in hemibrain | yes, 276 MB |
| `co.MaleCNS()` | types, names in FlyWire, hemibrain and MANC, and groups | yes, 1.2 GB |
| `co.MANC()` | types and groups | no |
| `co.BANC()` | types, and names in FlyWire, hemibrain, the male CNS and MANC | no |
| `co.Aedes()` | types, names in FlyWire, and groups. For members of the project only | no |

Very broad labels, such as "KC", and placeholders, such as "SNxxxx" or "R7_unclear", are ignored. So
are guesses that nobody has checked, which start with "auto:" in one of the tables for BANC.

`cc.RECIPES` has all of this as data. To change it:

```python
from dataclasses import replace

recipe = cc.RECIPES["flywire"]
recipe = replace(recipe, exclude=recipe.exclude | {"KCab", "/KCg"})    # and all that start with KCg
fw = cc.Neurons(co.FlyWire(), "/KC.*", labels=recipe)
```

## Other datasets

Say which columns of the annotations are labels:

```python
fish = cc.Neurons(co.Fish2(), "/MF_.*", labels="type")
```

Or bring everything yourself. See [Examples](recipes.md).

## Sources of annotations

FlyWire's annotations are on neuPrint, which is the default, and on GitHub. Members of the projects can
also use the tables that are being worked on, which needs `pip install "cocoa-connectomics[flytable]"`:

```python
cc.Neurons(co.FlyWire(annotations="public"))      # GitHub
cc.Neurons(co.FlyWire(annotations="flytable"))    # also has names in the male CNS
cc.Neurons(co.BANC(annotations="flytable"))
```

## How long connections take

neuPrint gives the connections of a few hundred neurons within a minute. BANC and Aedes are on CAVE,
where 100 neurons can take minutes. Save what you have fetched, and use it again:

```python
banc = cc.Neurons(co.BANC(), "/DNa0.*")
banc.edges.to_parquet("banc_dna0.parquet")
banc = cc.Neurons(co.BANC(), "/DNa0.*", edges="banc_dna0.parquet")
```

## Datasets that cover different parts

A label is only shared if *all* datasets have it. MANC is a nerve cord and FlyWire a brain, so together
they only share neurons that are in both, such as descending neurons. If you add FlyWire to BANC and
the male CNS, labels from the nerve cord are lost for all of them. Compare two at a time instead, or
only neurons of the brain.
