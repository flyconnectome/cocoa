# Datasets

cocoa works with all datasets in [connecto](https://schlegelp.github.io/connecto/). For the following datasets, it also
defines which annotations are used as labels:

| Dataset | Labels | File with all connections |
|---|---|---|
| `co.Hemibrain()` | types, with and without their suffix ("FB4P_a" is also labelled "FB4P") | yes (81 MB), only traced neurons |
| `co.FlyWire()` | types, and matching hemibrain types | yes (276 MB) |
| `co.MaleCNS()` | types, matching types in FlyWire, hemibrain and MANC, and groups | yes (1.2 GB) |
| `co.MANC()` | types and groups | no |
| `co.BANC()` | types, and matching types in FlyWire, hemibrain, the male CNS and MANC | no |
| `co.Aedes()` | types, matching FlyWire types, and groups. Only for members of the project | no |

Very broad labels ("KC") and placeholders ("SNxxxx", "R7_unclear") are ignored. The same goes for unverified automatic
labels in BANC, which start with "auto:".

These definitions are stored in `cc.RECIPES` and can be changed:

```python
from dataclasses import replace

recipe = cc.RECIPES["flywire"]
recipe = replace(recipe, exclude=recipe.exclude | {"KCab", "/KCg"})    # also exclude KCab and all types starting with KCg
fw = cc.Neurons(co.FlyWire(), "/KC.*", labels=recipe)
```

## Hemibrain: use the right side

The hemibrain volume contains most of the right hemisphere, but only a small part of the left one. Neurons on the left side
are very incomplete. In most cases, only use neurons on the right side:

```python
ds = co.Hemibrain()
hb = cc.Neurons(ds, ds.ids("/FC1.*", side="right"))
```

## Other datasets

Specify which annotation fields contain labels:

```python
fish = cc.Neurons(co.Fish2(), "/MF_.*", labels="type")
```

You can also provide all data yourself. See [Examples](recipes.md).

## Sources of annotations

FlyWire's annotations are available from neuPrint (default) and GitHub. Members of the projects can also use the tables in
which annotations are edited. This requires `pip install "cocoa-connectomics[flytable]"`:

```python
cc.Neurons(co.FlyWire(annotations="public"))      # GitHub
cc.Neurons(co.FlyWire(annotations="flytable"))    # also contains matching types in the male CNS
cc.Neurons(co.BANC(annotations="flytable"))
```

## Fetching connections

neuPrint returns the connections of a few hundred neurons within a minute. BANC and Aedes use CAVE, where 100 neurons can
take several minutes. Save the connections to reuse them:

```python
banc = cc.Neurons(co.BANC(), "/DNa0.*")
banc.edges.to_parquet("banc_dna0.parquet")
banc = cc.Neurons(co.BANC(), "/DNa0.*", edges="banc_dna0.parquet")
```

[This notebook](https://github.com/flyconnectome/cocoa/blob/main/examples/3_banc_malecns.ipynb) compares BANC with the male CNS.

## Datasets that cover different regions

Only labels that occur in *all* datasets are shared. MANC contains the nerve cord and FlyWire the brain, so they only share
neurons that are present in both, such as descending neurons. If you add FlyWire to a comparison of BANC and the male CNS,
all nerve cord labels are lost. In this case, compare two datasets at a time, or only use neurons in the brain.
