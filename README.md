# scPyviewer — an all-in-one single-cell viewer, plotting API & agent toolkit

[![PyPI version](https://img.shields.io/pypi/v/scPyviewer.svg)](https://pypi.org/project/scPyviewer/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Docs](https://img.shields.io/badge/docs-live-brightgreen.svg)](https://xuan13hao.github.io/scPyviewer/)
[![Streamlit](https://img.shields.io/badge/built%20with-Streamlit-FF4B4B.svg)](https://streamlit.io)

**scPyviewer puts the whole single-cell exploration workflow in one `pip install` and one tool** — native to the Python / **AnnData** (`.h5ad`) stack, no Seurat, no glue code:

- 🔎 an interactive **viewer** (embeddings, expression, markers/DE, lasso-select → DE, cross-dataset comparison)
- 🎨 a **publication-quality plotting API** — Matplotlib figures + journal palettes (`figures4papers` / NPG / Lancet …), reproducible from a script
- 🧬 **spatial & multi-omics** figures (scatter-pie deconvolution, CITE-seq feature scatter, tissue-image overlay, `.h5mu`)
- 🗻 **million-cell** atlases in low memory (automatic backed mode + stratified subsample)
- 🤖 an **MCP server** so an LLM agent can drive it over your own local file

**One tool instead of five.** Today you'd stitch cellxgene to browse, cellxgene VIP or scanpy scripts to plot, squidpy for spatial, and glue code to share — each a separate install and data format. scPyviewer covers the common 90% in a single package you launch with one command. (For deep analysis — integration, deconvolution, niche statistics — keep the specialists; scPyviewer visualizes their output.)

---

## Gallery

Publication-quality figures from the programmatic API, rendered on the chicken-heart atlas with `sv.set_publication_style()` (Okabe-Ito colour-blind-safe palette). Every figure below is produced by a single `plot_*` call — full code in **[tutorial.ipynb](tutorial.ipynb)**.

<table>
  <tr>
    <td align="center"><img src="https://raw.githubusercontent.com/xuan13hao/scPyviewer/main/docs/images/embedding_celltype.png" width="100%"><br><sub><code>plot_embedding(ds, color="cell_type")</code></sub></td>
    <td align="center"><img src="https://raw.githubusercontent.com/xuan13hao/scPyviewer/main/docs/images/embedding_gene.png" width="100%"><br><sub><code>plot_embedding(ds, gene="MYL2")</code></sub></td>
  </tr>
  <tr>
    <td align="center"><img src="https://raw.githubusercontent.com/xuan13hao/scPyviewer/main/docs/images/dotplot.png" width="100%"><br><sub><code>plot_dotplot(ds, markers)</code></sub></td>
    <td align="center"><img src="https://raw.githubusercontent.com/xuan13hao/scPyviewer/main/docs/images/heatmap.png" width="100%"><br><sub><code>plot_heatmap(ds, markers)</code></sub></td>
  </tr>
  <tr>
    <td align="center"><img src="https://raw.githubusercontent.com/xuan13hao/scPyviewer/main/docs/images/violin.png" width="100%"><br><sub><code>plot_violin(ds, "MYL2")</code></sub></td>
    <td align="center"><img src="https://raw.githubusercontent.com/xuan13hao/scPyviewer/main/docs/images/composition.png" width="100%"><br><sub><code>plot_composition(ds)</code></sub></td>
  </tr>
</table>

### New plot genres (v0.5.0+)

Publication figure types beyond the scanpy defaults — grouped comparison bars, developmental trend lines, multi-gene radar, and 3-D embeddings — each a single `plot_*` call (runnable demos in [tutorial.ipynb](tutorial.ipynb) §17–20):

<table>
  <tr>
    <td align="center"><img src="https://raw.githubusercontent.com/xuan13hao/scPyviewer/main/docs/images/bar.png" width="100%"><br><sub><code>plot_bar(ds, "MYL2", sort="descending", annotate=True)</code><br>grouped mean ± SEM, value labels</sub></td>
    <td align="center"><img src="https://raw.githubusercontent.com/xuan13hao/scPyviewer/main/docs/images/trend.png" width="100%"><br><sub><code>plot_trend(ds, "MYL2", x="day", group="cell_type")</code><br>expression trend over timepoints, error bands</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="https://raw.githubusercontent.com/xuan13hao/scPyviewer/main/docs/images/radar.png" width="100%"><br><sub><code>plot_radar(ds, markers, scale="var")</code><br>multi-gene signature per group</sub></td>
    <td align="center"><img src="https://raw.githubusercontent.com/xuan13hao/scPyviewer/main/docs/images/embedding_3d.png" width="100%"><br><sub><code>plot_embedding_3d(ds, color="cell_type", embedding="X_pca")</code><br>3-D embedding scatter</sub></td>
  </tr>
</table>

---

## Where scPyviewer fits

Several excellent interactive viewers already read AnnData natively and need no Seurat. scPyviewer is **not** the first no-code AnnData browser — its value is **breadth in one install**. Read **down the scPyviewer column**: no other single tool is ✓ on browsing **and** a publication plotting API **and** cross-dataset comparison **and** spatial/multi-omics **and** an MCP agent interface. That is the all-in-one pitch — one package instead of stitching several. Honest feature comparison:

| | scPyviewer | [cellxgene](https://github.com/chanzuckerberg/cellxgene) | [cellxgene VIP](https://github.com/interactivereport/cellxgene_VIP) | [Cirrocumulus](https://cirrocumulus.readthedocs.io/) | [Vitessce](http://vitessce.io/) | [ShinyCell2](https://github.com/the-ouyang-lab/ShinyCell2) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Native AnnData (`.h5ad`) input | ✓ | ✓ | ✓ | ✓ | ✓ | via reticulate |
| Embedding / gene-expression browsing | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Violin / dot plot / heatmap | ✓ | ✗ | ✓ | ✓ | Partial | ✓ |
| Marker / DE browsing | ✓ | on-the-fly | ✓ | ✓ | ✗ | ✓ |
| Composition bars | ✓ | ✗ | ✓ | ✓ | ✗ | ✓ |
| No-code / shareable deployment | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Spatial / multi-omics | Partial | ✗ | Partial | Partial | **✓** | ✓ |
| **Cross-dataset comparison** | **✓** | ✗ | ✗ | ✗ | ✗ | ✗ |
| **Publication plotting API** (Matplotlib figs + pandas tables) | **✓** | ✗ | export | ✗ | ✗ | ✗ |
| **Agent access via MCP server** | **✓** | ✗ | ✗ | ✗ | ✗ | ✗ |

**What's distinctive:** the programmatic `plot_*` API for reproducible, publication-styled figures (beyond `scanpy.pl` — e.g. the journal-palette style system, cross-dataset panels, and the `scpyviewer-mcp` server so an LLM agent can drive exploration). **Spatial & multi-omics:** basic support — `plot_spatial` renders spots at tissue coordinates over the H&E image (Visium/Slide-seq/Xenium), and CITE-seq / multiome features (`obsm` modalities, `.h5mu` MuData) can colour any plot via `"modality:feature"` (e.g. `"protein:CD3"`). Deep spatial analysis (neighbourhood/niche, as in Vitessce/squidpy) is out of scope.

### Benchmarks

**Metric (defined):** wall-clock to **build the Plotly figure in Python** (server-side) for each of the six core views, best of three runs; the embedding scatter is sub-sampled to the viewer's `MAX_SCATTER` (200k points) exactly as the app does. **Memory:** peak process **RSS** (`getrusage`), a consistent cross-language metric (not Python-only `tracemalloc`). Reproduce with `./run.sh benchmark`.

**Scalability** (synthetic data, 1,000 genes, 8 GB laptop):

| cells | 6-view render (best) | peak RSS |
|---:|---:|---:|
| 10,000 | 0.27 s | 0.7 GB |
| 100,000 | 0.48 s | 1.6 GB |
| 500,000 | 1.27 s | 5.5 GB |
| 1,000,000 | *OOM in-memory on 8 GB* → use `--subsample` | — |

Full-object, in-memory rendering stays interactive to **~500k cells** on an 8 GB laptop. Beyond that, the stratified **subsample** path handles a real **1.33M-cell, 12 GB atlas** at **sub-second** render and **~1.6 GB** RAM (see [Large data](#large-dataset-support-atlases-larger-than-ram)).

> **Note on prior numbers:** earlier drafts mixed `tracemalloc` (Python-only) and RSS, and a toy vs. full dataset, producing inconsistent figures. The table above uses one metric (RSS) and one defined render definition throughout. A like-for-like comparison against Python viewers (cellxgene, Cirrocumulus) — which render in the browser, so timings aren't directly comparable — is noted as future work rather than claimed here.

---

## Install

```bash
# PyPI (recommended)
pip install scPyviewer

# with optional extras (Streamlit viewer + leiden clustering + xlsx export)
pip install 'scPyviewer[all]'

# conda
conda env create -f environment.yml
conda activate scPyviewer

# from source (editable)
pip install -e '.[all]'
```

This registers two console scripts — **`scpyviewer`** (launch the viewer) and **`scpyviewer-prepare`** (raw `.h5ad` → viewer-ready object) — and makes `import scPyviewer` available.

Optional dependency groups: `app` (Streamlit), `prepare` (leiden clustering), `excel` (`.xlsx` export), `dev` (pytest), `all` (everything).

---

## Quick start

```bash
./run.sh install     # pip install -e .[all]
./run.sh app         # launch the viewer at http://localhost:8501
                     # (data/toy_example.prepared.h5ad is included for immediate use)
```

A ready-to-use toy dataset (`data/toy_example.prepared.h5ad`, 500 cells × 200 genes, 5 immune cell types) is included so you can explore the viewer without downloading any data.

To prepare your own raw `.h5ad`:

```bash
./run.sh prepare data/your_dataset.h5ad
```

Everything is driven through **`run.sh`**, the single reproduction interface:

| Command | What it does |
|---|---|
| `./run.sh setup` | `pip install -r requirements.txt` |
| `./run.sh install` | `pip install -e .[all]` — package + console scripts + API |
| `./run.sh prepare [RAW.h5ad]` | preprocess raw counts → `*.prepared.h5ad` (lognorm, HVG, PCA, UMAP, t-SNE, per-group DE) |
| `./run.sh app` | launch the Streamlit viewer |
| `./run.sh benchmark` | feature-parity + performance harness → `results/benchmark_results.json` + figures |
| `./run.sh bench-r` | R/Seurat cross-language benchmark (needs R + Seurat) → comparison figures |
| `./run.sh api-demo` | exercise the programmatic API → `results/api_demo/` |
| `./run.sh figures` | regenerate all demonstration + paper figures |
| `./run.sh test` | run the pytest test suite |
| `./run.sh all` | `prepare → benchmark → figures` |
| `./run.sh help` | usage |

### Environment overrides

| Variable | Default | Meaning |
|---|---|---|
| `PY` | `python` | Python interpreter |
| `RSCRIPT` | `Rscript` | R interpreter for `bench-r` |
| `DATA_DIR` | `data` | directory scanned for `.h5ad` files |
| `RAW` | `$DATA_DIR/chicken_heart.h5ad` | raw input for `prepare`/`all` |
| `PORT` | `8501` | Streamlit port |

```bash
RAW=data/my_dataset.h5ad ./run.sh prepare
PORT=9000 ./run.sh app
```

---

## The viewer

The Streamlit app (`scPyviewer/app.py`) has five tabs:

- **Embedding** — any 2-D embedding colored by metadata or gene expression
- **Expression** — single/multi-gene overlays, violin, and dot plots grouped by any metadata column
- **Markers / DE** — interactive browsing of the per-group differential-expression table
- **Compare** — cross-dataset / cross-species side-by-side comparison (not available in any R Shiny incumbent)
- **Export** — download the current view and filtered cell tables

A sidebar picks the dataset (any `*.prepared.h5ad` in `DATA_DIR`) and applies metadata filters shared across all tabs.

---

## Programmatic API

The same data and plotting layers that back the app are exposed as a public Python API. Every `plot_*` function returns a Matplotlib `Figure`; every `*_table` function returns a pandas `DataFrame`.

```python
import scPyviewer as sv

# load a prepared dataset
ds = sv.load_dataset("data/toy_example.prepared.h5ad")
print(ds.n_obs, ds.n_vars, ds.group_key)   # 500  200  cell_type

# --- figures → matplotlib.figure.Figure ---
fig = sv.plot_embedding(ds, color=ds.group_key)          # color by metadata
fig = sv.plot_embedding(ds, gene="CD3D")                 # color by gene
fig = sv.plot_multigene(ds, genes=["CD3D", "CD19", "CD14"])
fig = sv.plot_violin(ds, gene="CD3D", group=ds.group_key)
fig = sv.plot_dotplot(ds, genes=["CD3D", "CD19", "CD14"], group=ds.group_key)
fig = sv.plot_composition(ds, group=ds.group_key, split="sample")

# --- scanpy-equivalent plots (v0.4.0+) ---
fig = sv.plot_heatmap(ds, genes=["CD3D", "CD19", "CD14"], group=ds.group_key)
fig = sv.plot_matrixplot(ds, genes=["CD3D", "CD19", "CD14"], group=ds.group_key, annotate=True)
fig = sv.plot_stacked_violin(ds, genes=["CD3D", "CD19", "CD14"], group=ds.group_key)
fig = sv.plot_tracksplot(ds, genes=["CD3D", "CD19", "CD14"], group=ds.group_key)
fig = sv.plot_correlation(ds, group=ds.group_key, method="pearson")

# --- tables → pandas.DataFrame ---
mk   = sv.markers_table(ds, top_n=25)
comp = sv.composition_table(ds, group=ds.group_key, split="sample")
meta = sv.metadata_table(ds)

# --- batch export ---
sv.export_figures(ds, "out/figs",   formats=["png", "pdf", "svg"])
sv.export_tables(ds,  "out/tables", formats=["csv", "tsv", "xlsx"])
```

### Global style (v0.3.0+)

```python
sv.set_style(font_family="Arial", base_fontsize=11, dpi=300)
# applies to all subsequent plot_* calls in the session
```

### Publication style (v0.6.0+)

scPyviewer applies a **bold, figures4papers-style** look to **every** `plot_*` automatically on import — thick 2 pt axes, bold titles, black-edged bars, a colour-blind-safe qualitative cycle, perceptually-uniform `viridis` for continuous data, and editable SVG text. Switch styles with one call:

```python
sv.set_publication_style()                 # "bold" (default): figures4papers look — also applied on import
sv.set_publication_style("nature")         # Nature artwork style: thin 0.8pt lines, compact, journal-clean
sv.set_publication_style(palette="publication")   # alternate palette

sv.get_palette("okabe-ito")   # -> ['#E69F00', '#56B4E9', '#009E73', ...]
```

- **`"bold"`** (default) — high-impact figures4papers look (2 pt axes, 12 pt, bold titles, black bar edges) for talks, posters, and punchy paper panels.
- **`"nature"`** follows [Nature's artwork guidance](https://www.nature.com/nature/for-authors/initial-submission) — Arial/Helvetica, thin 0.5–1 pt line art, compact type, **no** red/green or rainbow colormaps, editable vector text.

**Palettes** — match a target venue with one argument:

```python
sv.set_publication_style(palette="npg")      # Nature    | also: aaas (Science),
sv.set_publication_style(palette="lancet")   # Lancet    |       nejm, jama,
sv.set_publication_style(palette="okabe-ito")# CVD-safe   |       publication
```

<img src="https://raw.githubusercontent.com/xuan13hao/scPyviewer/main/docs/images/palettes.png" width="70%">

`"okabe-ito"` (default) is the [colour-vision-deficiency-safe](https://pmc.ncbi.nlm.nih.gov/articles/PMC9829408/) Okabe & Ito set; `npg` / `aaas` / `nejm` / `lancet` / `jama` match the colour schemes of those journals (as popularised by the [ggsci](https://nanx.me/ggsci/) R package). Continuous data uses perceptually-uniform `viridis` (switch to `cividis` for maximal CVD-safety). Individual knobs (`base_fontsize`, `linewidth`, `bold_titles`, `dpi`) override the preset. Conventions were implemented independently — no third-party code — so scPyviewer stays MIT.

### API parameter reference (v0.4.0)

Full parameter documentation — types, valid options, defaults, and usage examples for every function — is in **[DOCUMENT.md](DOCUMENT.md)**.

All plotting functions expose full typography and layout controls for
publication-quality figures.

| Parameter | Type | Applies to | Description |
|---|---|---|---|
| `figsize` | `(float, float)` | all | Figure `(width, height)` in inches |
| `dpi` | `int` | all | Resolution (dots per inch) |
| `title` | `str` | all | Override auto-generated title |
| `title_fontsize` | `float` | all | Title font size |
| `xlabel` / `ylabel` | `str` | violin, dotplot, composition, heatmap, matrixplot, stacked_violin, tracksplot | Axis label overrides |
| `xlabel_fontsize` / `ylabel_fontsize` | `float` | violin, dotplot, composition, heatmap, matrixplot, stacked_violin, tracksplot | Axis label font sizes |
| `tick_fontsize` | `float` | all | Tick-label font size |
| `legend_fontsize` | `float` | embedding, dotplot, composition | Legend entry font size |
| `legend_title_fontsize` | `float` | embedding, dotplot, composition | Legend title font size |
| `colorbar_fontsize` | `float` | embedding (gene), multigene, dotplot, heatmap, matrixplot, tracksplot, correlation | Colorbar text size |
| `label_fontsize` | `float` | embedding | Centroid group label size |
| `panel_title_fontsize` | `float` | multigene | Per-panel gene title size |
| `suptitle_fontsize` | `float` | multigene | Figure super-title size |
| `gene_label_rotation` | `int` | dotplot | X-axis gene label rotation (°) |
| `gene_label_fontsize` | `float` | stacked_violin | Gene label font size on Y axis |
| `rotation` | `int` | violin, composition | X-tick label rotation (°) |
| `font_family` | `str` | all | Per-figure font family override |
| `vmin` / `vmax` | `float` | heatmap, matrixplot, tracksplot, correlation | Clip color range |
| `standard_scale` | `str` | dotplot, heatmap, matrixplot | `None`, `"var"`, or `"group"` |
| `swap_axes` | `bool` | heatmap, matrixplot, stacked_violin | Transpose gene/group axes |
| `annotate` | `bool` | matrixplot, correlation | Overlay numeric values in each cell |
| `annotation_fmt` | `str` | matrixplot, correlation | Python format string, e.g. `".2f"` |
| `inner` | `str` | stacked_violin | Violin inner: `"box"`, `"quartile"`, `"point"`, `None` |
| `track_height` | `float` | tracksplot | Height of each gene track (inches) |
| `show_group_labels` | `bool` | tracksplot | Label group boundaries |
| `method` | `str` | correlation | `"pearson"` or `"spearman"` |

**Per-function quick reference:**

| Function | Key parameters |
|---|---|
| `set_style` | `font_family`, `base_fontsize`, `dpi`, `style` |
| `set_publication_style` | `preset` (`"nature"`/`"bold"`), `palette` (`"okabe-ito"`/`"publication"`), `dpi`, `base_fontsize`, `linewidth`, `bold_titles` |
| `plot_embedding` | `color`, `gene`, `embedding`, `point_size`, `alpha`, `cmap`, `label_groups`, `show_legend` + all typography params |
| `plot_multigene` | `genes`, `ncol`, `max_genes`, `point_size`, `cmap`, `alpha` + all typography params |
| `plot_violin` | `gene`, `group`, `kind` (`"violin"`/`"box"`), `palette`, `show_points` + all typography params |
| `plot_dotplot` | `genes`, `group`, `cmap`, `size_scale`, `standard_scale` + all typography params |
| `plot_composition` | `group`, `split`, `normalize`, `palette`, `bar_width`, `sort_groups` + all typography params |
| `plot_heatmap` | `genes`, `group`, `swap_axes`, `standard_scale`, `show_group_bar`, `vmin`, `vmax`, `cmap` + all typography params |
| `plot_matrixplot` | `genes`, `group`, `swap_axes`, `standard_scale`, `annotate`, `annotation_fmt`, `vmin`, `vmax`, `cmap` + all typography params |
| `plot_stacked_violin` | `genes`, `group`, `swap_axes`, `inner`, `linewidth`, `gene_label_fontsize` + all typography params |
| `plot_tracksplot` | `genes`, `group`, `cmap`, `vmin`, `vmax`, `track_height`, `show_group_labels` + all typography params |
| `plot_correlation` | `group`, `genes`, `method`, `annotate`, `annotation_fmt`, `vmin`, `vmax`, `cmap` + all typography params |
| `plot_bar` | `gene`, `group`, `error` (`"sem"`/`"std"`/`"none"`), `sort`, `annotate`, `edgecolor` + all typography params |
| `plot_trend` | `gene`, `x`, `group`, `error`, `show_band`, `band_alpha`, `linewidth`, `marker` + all typography params |
| `plot_radar` | `genes`, `group`, `scale` (`"var"`/`None`), `fill_alpha`, `max_groups` + all typography params |
| `plot_embedding_3d` | `color`, `gene`, `embedding` (≥3-D), `elev`, `azim`, `point_size`, `cmap` + all typography params |
| `markers_table` | `group`, `top_n`, `sort_by`, `ascending` |
| `export_figures` | `outdir`, `formats`, `genes`, `dpi`, `figsize`, `title_fontsize`, `tick_fontsize`, `label_fontsize`, `font_family` |
| `export_tables` | `outdir`, `formats`, `top_n` |

Run `./run.sh api-demo` for a worked end-to-end example → `results/api_demo/`.

---

## What `prepare` does

`scPyviewer/prepare.py` is **dataset-agnostic and idempotent** — it guards every step and only fills in what is missing:

1. Log-normalize `X` (skipped if already log-normalized)
2. Highly-variable gene selection → PCA (skipped if `X_pca` or an alternative embedding exists)
3. UMAP + optional t-SNE (pre-existing embeddings are preserved)
4. Per-group differential expression (Wilcoxon) over the auto-selected grouping column → `uns['rank_genes_groups']` + tidy `uns['scPyviewer_markers']`
5. CSR → CSC conversion for fast backed column access
6. `uns['scPyviewer']` provenance block + sidecar `*.manifest.json`

| Flag | Effect |
|---|---|
| `--no-tsne` | skip t-SNE (recommended for > 50 K cells) |
| `--no-csc` | skip CSC conversion (saves RAM; column access slower) |
| `--backed-only` | force disk-streaming mode for very large files |
| `-g COLUMN` | force the DE grouping column |

---

## Use from an AI agent (MCP)

scPyviewer ships an **MCP server** so Claude Code / Claude Desktop (or any MCP client) can explore your data directly — discover datasets, search genes, pull marker/composition tables, and render publication-quality figures as images.

```bash
pip install 'scPyviewer[mcp]'
claude mcp add scpyviewer -e SCPYVIEWER_DATA_DIR=/path/to/data -- scpyviewer-mcp
```

Tools: `list_datasets`, `dataset_info`, `search_genes`, `top_markers`, `composition`, and `plot_embedding` / `plot_dotplot` / `plot_violin` / `plot_heatmap` / `plot_bar` / `plot_composition`. See [docs: MCP server](https://xuan13hao.github.io/scPyviewer/mcp.html) and [SKILL.md](SKILL.md).

---

## Large-dataset support (atlases larger than RAM)

### Recommended: subsample once, then explore instantly

For atlases far larger than RAM (e.g. a **1.3 M-cell, 12 GB** file on a laptop), the fast path is a one-time stratified subsample. It streams the file in **bounded memory** (peak RAM scales with the subsample size, not the file) and writes a small, viewer-ready object with `X` in **CSC** format for instant per-gene access:

```bash
scpyviewer-prepare Aging_Cohort.h5ad --subsample 50000          # ~50k cells, stratified by cell type
scpyviewer-prepare Aging_Cohort.h5ad --subsample 50000 --stratify donor_id
```

Measured on a **1,332,155 × 34,176** CSR atlas (12 GB) on a **7.7 GB-RAM** laptop:

| step | time | peak RAM |
|---|---|---|
| `--subsample 12000` (stratified + normalize + DE) | **55 s** | **2.6 GB** |
| `load_dataset` on the result | 2.6 s | 1.5 GB |
| gene coloring / violin / bar | **< 0.6 s** | 1.6 GB |
| dot plot (6 genes × 25 types) | 2.5 s | 1.6 GB |

A stratified 50–100k-cell subsample reproduces group composition, embeddings, and per-group expression statistics of the full atlas — and a UMAP of a million cells overplots into a blob anyway.

### Explore a huge atlas in the web viewer

Same idea for the Streamlit app — subsample once, then point the viewer at it. The embedding scatter renders with **WebGL** and is capped at `SCPYVIEWER_MAX_SCATTER` points (default 200k), so interaction stays smooth:

```bash
# 1. subsample once (low memory, streamed) into a dedicated folder
mkdir -p ~/sc_view
scpyviewer-prepare /path/to/Aging_Cohort.h5ad \
    --subsample 50000 --stratify cell_type \
    -o ~/sc_view/Aging_Cohort.sub.prepared.h5ad

# 2. launch the viewer on that folder
scpyviewer --data-dir ~/sc_view        # open http://localhost:8501
```

Then pick the subsampled dataset in the sidebar — embedding, gene coloring, dot plots, and composition are all sub-second at ~1.5–2 GB RAM. Tuning knobs:

```bash
SCPYVIEWER_MAX_SCATTER=100000 scpyviewer --data-dir ~/sc_view   # fewer scatter points
SCPYVIEWER_BACKED_BYTES=2000000000 scpyviewer --data-dir ~/sc_view  # raise in-memory cutoff
```

Pointing the app directly at the raw 12 GB file still works (it opens backed and never OOMs), but per-gene coloring then requires a full-file scan — use a subsample for interactive work.

### Full-object modes (when you need every cell)

- **Viewer — RAM-aware loading**: files load fully into memory when they comfortably fit (≈3× on-disk size < available RAM); otherwise they open `backed='r'`. Backed per-gene access is **memory-bounded** — CSC files read the column directly, CSR files are streamed in row-blocks (constant RAM) rather than loading the whole matrix. Note: a dense CSR column still requires a full-file scan per gene, so subsampling is preferred for interactivity.

  ```bash
  SCPYVIEWER_BACKED_BYTES=1000000000 ./run.sh app   # raise the in-memory cutoff
  ```

- **Prepare — backed-only mode** (auto when file > 0.66× available RAM): keeps `X` on disk, computes UMAP from any pre-existing embedding, peak RAM ≈ 2–6 GB. DE markers are skipped (they need `X` in RAM).

---

## Running the tests

```bash
./run.sh test
# or directly:
python -m pytest tests/ -v
```

The test suite (`tests/test_api.py`) contains **85 tests** covering every public API function, all new style parameters, error paths, and export helpers. Tests run against an in-memory toy AnnData fixture (no disk download required).

---

## Full reproduction from scratch

```bash
./run.sh install                     # 1. install package + deps
./run.sh all                         # 2. prepare + benchmark + figures
./run.sh bench-r                     # 3. R/Seurat cross-language benchmark (needs R + Seurat)
./run.sh app                         # 4. explore interactively
```

`run.sh all` regenerates `results/benchmark_results.json` and all figures under `results/figures/`. `run.sh bench-r` additionally produces `results/benchmark_comparison.csv` and the comparison figures.

---

## Project layout

```
run.sh                        single reproduction interface
pyproject.toml                package metadata + console scripts + deps
environment.yml               conda environment
requirements.txt              pinned dependencies (Python 3.11)
build_seurat.R                AnnData export -> native Seurat .rds (timed)
bench_r.R                     R/Seurat cross-language render benchmark
scPyviewer/
  __init__.py                 re-exports the public API (import scPyviewer as sv)
  api.py                      public API: plot_*/*_table/export_* (matplotlib)
  api_demo.py                 worked API example (run.sh api-demo)
  _launch.py                  `scpyviewer` console-script launcher
  prepare.py                  raw .h5ad -> viewer-ready .prepared.h5ad
  app.py                      Streamlit viewer (5 tabs)
  io_utils.py                 AnnData loading / metadata / gene access
  plots.py                    pure Plotly plotting functions (app)
  benchmark.py                feature-parity + performance + time-to-share
  merge_bench.py              merge Python + R benchmarks, render comparison figs
  make_figures.py             demonstration + paper figures
tests/
  conftest.py                 shared fixtures (in-memory toy AnnData)
  test_api.py                 85 pytest tests covering the full public API
data/                         .h5ad inputs, *.prepared.h5ad
results/
  benchmark_results.json        Python benchmark output
  benchmark_r.json              R/Seurat benchmark output
  benchmark_comparison.csv      per-operation Python-vs-R table
  benchmark_multi_dataset.csv   multi-dataset scalability table
  api_demo/                     example API figures + tables
  figures/                      paper + demonstration figures
  figures_green_monkey/         benchmark figures — green monkey (78K cells)
  figures_human_lung/           benchmark figures — human lung disease (313K cells, 6 GB)
paper/                        manuscript
```

---

## Reproducibility notes

- Dependencies are pinned in `requirements.txt` to the versions used for the paper's benchmarks (scanpy 1.11.5, anndata 0.12.19, streamlit 1.59.2, plotly 6.9.0, Python 3.11).
- Benchmark timings are machine-dependent. Re-run `./run.sh benchmark` to obtain numbers for your own hardware.
- The cross-language comparison (`./run.sh bench-r`) needs R with Seurat installed (measured with R 4.5.3, Seurat 5.5.1).
- The tool is built to be dataset- and species-agnostic. Prepare your own `.h5ad` with `./run.sh prepare data/your_dataset.h5ad`.

---

## Citation

If you use scPyviewer in your research, please cite:

```bibtex
@article{Xuan2026.08.26.747418,
  author    = {Xuan, Hao and Huang, Yu and Bian, Jiang and Liu, Xiangtao},
  title     = {scPyviewer: a Python-native interactive viewer from AnnData single-cell data},
  year      = {2026},
  doi       = {10.64898/2026.08.26.747418},
  publisher = {Cold Spring Harbor Laboratory},
  journal   = {bioRxiv},
  URL       = {https://www.biorxiv.org/content/early/2026/08/31/2026.08.26.747418}
}
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.
