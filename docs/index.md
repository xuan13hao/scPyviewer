---
sd_hide_title: true
---

# scPyviewer

```{image} https://raw.githubusercontent.com/xuan13hao/scPyviewer/main/docs/images/embedding_celltype.png
:align: center
:width: 65%
```

<h1 align="center">scPyviewer</h1>

<p align="center"><b>An all-in-one single-cell toolkit — interactive viewer, publication plotting API, spatial/multi-omics, million-cell handling, and an LLM-agent (MCP) interface — in one <code>pip install</code>.</b></p>

scPyviewer puts the whole single-cell exploration workflow in **one tool**, native to the Python / **AnnData** (`.h5ad`) stack — no Seurat, no glue code. Browse embeddings / expression / markers in an interactive **viewer**; make reproducible **publication-quality figures** (journal palettes) from a script; render **spatial & multi-omics** figures; handle **million-cell atlases larger than RAM**; and let an **LLM agent** drive it over your own local file via the **MCP** server. *One package instead of stitching cellxgene + VIP + scanpy + squidpy + glue.*

```{code-block} bash
pip install scPyviewer          # core
pip install 'scPyviewer[all]'   # + viewer, clustering, xlsx export
```

::::{grid} 2
:gutter: 3

:::{grid-item-card} ▶️ Live demo
:link: interactive
:link-type: doc
Try the viewer **in your browser** — no install — plus zoomable interactive figures.
:::

:::{grid-item-card} 🚀 Get started
:link: installation
:link-type: doc
Install, launch the viewer, and load your first dataset.
:::

:::{grid-item-card} 📚 Tutorial
:link: tutorial
:link-type: doc
Every `plot_*` and table function with runnable examples.
:::

:::{grid-item-card} 🎨 Styles & palettes
:link: styling
:link-type: doc
figures4papers / nature presets and the journal colour palettes (NPG, AAAS, NEJM, Lancet, JAMA).
:::

:::{grid-item-card} 🧬 API reference
:link: api
:link-type: doc
Full signatures and parameters, generated from the docstrings.
:::

:::{grid-item-card} 🗻 Large data
:link: large_data
:link-type: doc
Explore million-cell atlases smoothly in low memory.
:::

:::{grid-item-card} 📄 Citation
:link: citation
:link-type: doc
How to cite scPyviewer (bioRxiv + BibTeX + `CITATION.cff`).
:::
::::

## Publication-quality figures

Every figure below is one `plot_*` call under {func}`~scPyviewer.set_publication_style` (bold figures4papers-style default, colour-blind-safe Okabe-Ito palette; call `set_publication_style("nature")` for the compact journal look). See the [tutorial](tutorial) for the code.

::::{grid} 3
:gutter: 2

:::{grid-item}
```{image} https://raw.githubusercontent.com/xuan13hao/scPyviewer/main/docs/images/dotplot.png
```
:::
:::{grid-item}
```{image} https://raw.githubusercontent.com/xuan13hao/scPyviewer/main/docs/images/heatmap.png
```
:::
:::{grid-item}
```{image} https://raw.githubusercontent.com/xuan13hao/scPyviewer/main/docs/images/bar.png
```
:::
:::{grid-item}
```{image} https://raw.githubusercontent.com/xuan13hao/scPyviewer/main/docs/images/trend.png
```
:::
:::{grid-item}
```{image} https://raw.githubusercontent.com/xuan13hao/scPyviewer/main/docs/images/radar.png
```
:::
:::{grid-item}
```{image} https://raw.githubusercontent.com/xuan13hao/scPyviewer/main/docs/images/violin.png
```
:::
::::

### Palettes

Match any target venue with one argument — `set_publication_style(palette="npg")`
(Nature), `"aaas"` (Science), `"nejm"`, `"lancet"`, `"jama"`, or the
colour-blind-safe `"okabe-ito"` default.

```{image} https://raw.githubusercontent.com/xuan13hao/scPyviewer/main/docs/images/palettes.png
:width: 80%
```

```{toctree}
:hidden:
:maxdepth: 2

interactive
installation
tutorial
styling
spatial
large_data
mcp
api
citation
```
