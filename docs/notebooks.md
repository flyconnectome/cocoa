# Notebooks

These notebooks show complete analyses with their results. You can read them on GitHub, or download and run them.

| Notebook | Datasets | Content |
|---|---|---|
| [FC1-3 neurons][nb0] | FlyWire, hemibrain | Find cell types among 361 neurons of the central complex. Shows all basic steps, from selecting neurons to clusters. **Start here.** |
| [Matching cell types][nb1] | male CNS, FlyWire | Match the cell types of two datasets, inspect matches, and correct them. |
| [Optic lobes][nb2] | FlyWire, male CNS | Compare 167,000 neurons on a laptop. |
| [BANC and the male CNS][nb3] | BANC, male CNS | Check the quality of an alignment for a dataset that is still being annotated. |
| [Comparing connections][nb4] | FlyWire, male CNS | Find connections that differ between a female and a male brain. |

All notebooks require a [login](https://schlegelp.github.io/connecto/get-started/credentials/) for the servers of the
datasets. "Optic lobes" and "Comparing connections" also download files with all connections (more than 1 GB in total).
"BANC and the male CNS" takes longer, because BANC's server is slow.

[nb0]: https://github.com/flyconnectome/cocoa/blob/main/examples/0_flywire_hemibrain_FC1-3.ipynb
[nb1]: https://github.com/flyconnectome/cocoa/blob/main/examples/1_malecns_flywire_mapping.ipynb
[nb2]: https://github.com/flyconnectome/cocoa/blob/main/examples/2_malecns_flywire_optic_lobes.ipynb
[nb3]: https://github.com/flyconnectome/cocoa/blob/main/examples/3_banc_malecns.ipynb
[nb4]: https://github.com/flyconnectome/cocoa/blob/main/examples/4_comparing_connections.ipynb
