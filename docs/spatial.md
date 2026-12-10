# Spatial & multi-omics

scPyviewer has basic support for **spatial transcriptomics** and **multi-omics**
(CITE-seq / multiome) alongside scRNA-seq.

::::{grid} 2
:gutter: 3

:::{grid-item}
```{image} https://raw.githubusercontent.com/xuan13hao/scPyviewer/main/docs/images/spatial_domains.png
```
`plot_spatial(ds, color="region")` — spots over the tissue image.
:::
:::{grid-item}
```{image} https://raw.githubusercontent.com/xuan13hao/scPyviewer/main/docs/images/spatial_gene.png
```
`plot_spatial(ds, gene="…")` — expression at tissue coordinates.
:::
::::

## Spatial

Any AnnData with spatial coordinates in `obsm['spatial']` (Visium, Slide-seq,
Xenium, MERFISH, …) can be plotted at its tissue positions — optionally over the
stored H&E image:

```{code-block} python
import scPyviewer as sv
ds = sv.load_dataset("visium_sample.h5ad")

sv.plot_spatial(ds, color="cell_type")        # spots coloured by annotation
sv.plot_spatial(ds, gene="EPCAM")             # coloured by gene expression
sv.plot_spatial(ds, color="cell_type", show_image=False)   # no tissue image
```

When `adata.uns['spatial'][library]['images']` holds a tissue image, it is drawn
underneath using the stored `tissue_hires_scalef` scale factor; otherwise the
spots are shown on a blank canvas with the tissue y-axis convention.
See {func}`~scPyviewer.plot_spatial`.

## Multi-omics (CITE-seq / multiome)

A second modality — protein (ADT), ATAC activity, etc. — can colour **any** plot.
Reference a modality feature as `"modality:feature"`:

```{code-block} python
sv.plot_spatial(ds, gene="protein:CD3")        # colour spatial by a protein
sv.plot_embedding(ds, gene="protein:CD8")      # colour UMAP by a protein
```

Modalities are read from:

- **`obsm`** — a feature matrix per modality, either a DataFrame
  (`adata.obsm['protein']` with named columns) or an ndarray with names in
  `adata.uns['protein_features']`.
- **MuData `.h5mu`** — `load_dataset("file.h5mu")` loads the RNA modality as the
  primary object and attaches the other modalities as `obsm` feature tables
  automatically (needs `pip install 'scPyviewer[multiomics]'`).

`dataset_info` (and the MCP server) report `spatial` and the available
`modalities` so an agent or user knows what can be coloured.

## More spatial & multi-omics figures

Three publication-style figures common in spatial / multi-omics papers:

::::{grid} 2
:gutter: 3

:::{grid-item}
```{image} https://raw.githubusercontent.com/xuan13hao/scPyviewer/main/docs/images/spatial_pie.png
```
**Scatter-pie** — each spot as a pie of its cell-type proportions (spatial
deconvolution). `plot_spatial_pie(ds, "proportions")` reads fractions from
`obsm['proportions']`.
:::
:::{grid-item}
```{image} https://raw.githubusercontent.com/xuan13hao/scPyviewer/main/docs/images/feature_scatter.png
```
**Feature scatter** — two features against each other, flow-cytometry style.
`plot_feature_scatter(ds, "protein:CD4", "protein:CD8", color="region")`.
:::
::::

::::{grid} 2
:gutter: 3

:::{grid-item}
```{image} https://raw.githubusercontent.com/xuan13hao/scPyviewer/main/docs/images/coexpression.png
```
**Co-expression** — two features blended (red / green; co-expression = yellow),
with a 2-D colour key. `plot_coexpression(ds, "CD4", "CD8", on_spatial=True)`.
:::
:::{grid-item}
```{image} https://raw.githubusercontent.com/xuan13hao/scPyviewer/main/docs/images/feature_density.png
```
**Feature density** — 2-D hexbin of two features (flow-cytometry gating).
`plot_feature_density(ds, "protein:CD4", "protein:CD8")`.
:::
::::

```{image} https://raw.githubusercontent.com/xuan13hao/scPyviewer/main/docs/images/spatial_genes.png
:width: 85%
```

**Spatial multi-gene grid** — several genes at tissue coordinates:
`plot_spatial_genes(ds, ["EPCAM", "PTPRC", "protein:CD8", …])`. Spots render as
circles, **hexagons** (`shape="hex"`, authentic Visium), or squares.

See {func}`~scPyviewer.plot_spatial`,
{func}`~scPyviewer.plot_spatial_pie`,
{func}`~scPyviewer.plot_spatial_genes`,
{func}`~scPyviewer.plot_feature_scatter`,
{func}`~scPyviewer.plot_coexpression`,
{func}`~scPyviewer.plot_feature_density`.

> **Scope:** this is lightweight spatial/multi-omics *visualization*. Deep
> spatial analysis (neighbourhood enrichment, niches, cell–cell communication)
> is better served by dedicated tools (squidpy, Vitessce).
