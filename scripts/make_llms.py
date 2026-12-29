"""Writes the documentation for coding agents, next to the built website.

    zensical build --clean --strict && python scripts/make_llms.py site

- `llms.txt`: what an agent should know first, with links to all pages (https://llmstxt.org)
- `llms-full.txt`: the guide and the reference in one file
- the pages as Markdown, such as `concepts.md`
"""

import inspect
import re
import sys
import tomllib

from pathlib import Path

import cocoa

ROOT = Path(__file__).parent.parent
# What the pages are about
PAGES = {
    "index.md": "Installation, a first example, large datasets, and your own data.",
    "concepts.md": "How labels are matched between datasets, and how clusters are chosen.",
    "comparing.md": "Which connections between types differ between two brains, and what completeness explains.",
    "datasets.md": "What cocoa knows about each dataset, how to change it, and which have a file with all connections.",
    "recipes.md": "The whole interface in short examples. Read this one first.",
    "reference.md": "All functions and classes with their arguments.",
}
OPTIONAL = {
    "builder.md": "For people: choose datasets and results in the browser, and get the code.",
    "aligning.md": "For people: an interactive illustration of how labels are matched.",
    "migration.md": "What to use instead of the functions of version 0.3.",
    "PLAN.md": "How the library is developed, and what was learned. Not needed to use it.",
}

INTRO = """\
# cocoa

> {description} A Python library, for connectomes such as FlyWire, hemibrain, the male CNS, MANC and BANC.

What to know before writing code:

- Install `cocoa-connectomics` with pip, and import it as `cocoa`. `pip install cocoa` does not work.
- These pages describe version 1.0 and later, which has nothing in common with 0.3. Code with
  `generate_clustering`, `Clustering` or `cocoa.FlyWire` is for 0.3 and does not work any more.
- Datasets come from another package, `connecto`: `import connecto as co`, then `co.FlyWire()`, `co.Hemibrain()`,
  `co.MaleCNS()`, `co.MANC()` or `co.BANC()`. They need a login, which only the user can set up:
  https://schlegelp.github.io/connecto/get-started/credentials/
- Choose neurons by a type ("FC1A"), a pattern that starts with a slash ("/FC1.*"), an annotation
  ("superclass:descending"), or a list of IDs. Patterns match from the start of a name: "/DNa01" also finds "DNa010",
  and "/DNa01$" does not.
- Annotations have other values in each dataset, so look them up instead of guessing:
  `co.MaleCNS().annotations.get().superclass.value_counts()`.
- For more than a few thousand neurons, use `cc.Neurons(..., edges="file")`, where the dataset has such a file.
- Results are in `Project`. Its steps change the project and return it, so they can be chained. Missing ones are made
  with default settings. `subset` returns a new project without results.
- `cluster()` needs at least two groups (datasets, or sides). With one, use `cluster(n=...)` or `cluster(height=...)`.
- With `split_by="side"`, neurons on the midline are a group of their own, which can keep `cluster()` from splitting
  anything. Leave them out first: `p = p.subset("side != 'center'")`.
- For hemibrain, use only the right side unless the user asks for both, because the left hemisphere is
mostly missing: `cc.Neurons(ds, ds.ids("/FC1.*", side="right"))`.
- `save` refuses a folder that has a project already, unless you pass `overwrite=True`.
- `Project.distances()` is for up to 10,000 neurons. Nothing else needs all distances.

```python
import cocoa as cc
import connecto as co

fw = cc.Neurons(co.FlyWire(), "/FC1.*")
mcns = cc.Neurons(co.MaleCNS(), "/FC1.*")
p = cc.align(fw, mcns, split_by="side")    # finds shared labels, and counts each neuron's synapses with them
p = p.subset("side != 'center'")           # remove midline neurons
p.embed().cluster()                        # UMAP embedding, and clusters with neurons from all groups
p.table()                                  # pandas, one row per neuron
p.save("folder")                           # or p.show() in a notebook: it opens the browser while Python runs
```
"""


def pages() -> list[tuple[str, str]]:
    """Titles and files, in the order of the menu."""
    config = tomllib.loads((ROOT / "zensical.toml").read_text())["project"]
    return [item for entry in config["nav"] for item in entry.items()]


def describe(name: str) -> str:
    """Signature and docstring of something in cocoa, and of the methods of a class."""
    thing = cocoa
    for part in name.split(".")[1:]:
        thing = getattr(thing, part)
    text = f"### {name}\n\n{_signature(name, thing)}\n\n{inspect.getdoc(thing) or ''}\n"
    if inspect.isclass(thing):
        for method, function in vars(thing).items():
            # Properties have the function inside
            inner = getattr(function, "func", None) or getattr(function, "fget", None) or function
            if method.startswith("_") or not inspect.isfunction(inner) or not inner.__doc__:
                continue
            signature = f"{_signature(method, inner)}\n\n" if inner is function else ""
            text += f"\n#### {name}.{method}\n\n{signature}{inspect.getdoc(inner)}\n"
    return text


def _signature(name, thing) -> str:
    return f"```python\n{name}{inspect.signature(thing)}\n```"


def markdown(file: str) -> str:
    """A page, with the reference written out."""
    text = (ROOT / "docs" / file).read_text()
    text = re.sub(r"^::: (\S+)$", lambda m: describe(m[1]), text, flags=re.M)
    return re.sub(r"\[([^]]+)\]\[cocoa\.[\w.]+\]", r"[\1](reference.md)", text)


def main(site: Path):
    config = tomllib.loads((ROOT / "zensical.toml").read_text())["project"]
    url, intro = config["site_url"], INTRO.format(description=config["site_description"])
    texts = {file: markdown(file) for _, file in pages()}
    for file, text in texts.items():
        (site / file).write_text(text)

    def links(about):
        return "\n".join(f"- [{title}]({url}{file}): {about[file]}" for title, file in pages() if file in about)

    (site / "llms.txt").write_text(
        f"{intro}\n## Documentation\n\n{links(PAGES)}\n"
        f"- [Everything in one file]({url}llms-full.txt): All of the pages above.\n"
        "- [Notebooks](https://github.com/flyconnectome/cocoa/tree/main/examples): Longer examples with results.\n"
        f"\n## Optional\n\n{links(OPTIONAL)}\n"
    )
    everything = [texts[file] for _, file in pages() if file in PAGES]
    (site / "llms-full.txt").write_text("\n\n---\n\n".join([intro, *everything]))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
