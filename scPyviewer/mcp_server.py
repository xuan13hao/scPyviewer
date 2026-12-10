"""scPyviewer MCP server — drive scPyviewer from an LLM agent.

Exposes dataset discovery, gene/marker queries, and publication-quality plots
(returned as PNG images) over the Model Context Protocol, so a client such as
Claude Code / Claude Desktop can explore single-cell ``.h5ad`` data directly.

Run as a stdio server::

    scpyviewer-mcp

Then register it with your MCP client (see SKILL.md for the config snippet).
"""
from __future__ import annotations

import io
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mcp.server.fastmcp import FastMCP, Image

from . import api as _api
from . import io_utils as _io

mcp = FastMCP(
    "scPyviewer",
    instructions=(
        "Explore single-cell AnnData (.h5ad) datasets. Start with list_datasets "
        "(or pass an explicit path), then dataset_info to learn the grouping / "
        "embeddings / metadata fields, search_genes to find genes, and the plot_* "
        "tools (which return PNG images) or top_markers / composition (tables). "
        "Every path is a prepared .h5ad; run `scpyviewer-prepare` first if needed."
    ),
)

# One consistent publication style for every figure the server returns.
_api.set_publication_style()

_CACHE: dict[str, _api.Dataset] = {}


def _load(path: str) -> _api.Dataset:
    path = os.path.expanduser(path)
    if path not in _CACHE:
        _CACHE[path] = _api.load_dataset(path)
    return _CACHE[path]


def _png(fig) -> Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return Image(data=buf.getvalue(), format="png")


# ------------------------------------------------------------------ discovery
@mcp.tool()
def list_datasets(data_dir: str = "") -> list[dict]:
    """List prepared .h5ad datasets in a directory.

    Defaults to $SCPYVIEWER_DATA_DIR, or ./data. Returns name + path for each.
    """
    data_dir = data_dir or os.environ.get("SCPYVIEWER_DATA_DIR", "data")
    return [{"name": name, "path": path}
            for name, path in _io.discover_datasets(data_dir).items()]


@mcp.tool()
def dataset_info(path: str) -> dict:
    """Summarize a dataset: cell/gene counts, default grouping, embeddings, and
    which obs columns are categorical vs numeric (use these as `group`/`color`)."""
    ds = _load(path)
    meta = _io.get_meta(ds.adata)
    return {
        "path": path,
        "n_cells": ds.n_obs,
        "n_genes": ds.n_vars,
        "group_key": ds.group_key,
        "embeddings": ds.embeddings,
        "categorical_fields": meta["schema"]["categorical_obs"],
        "numeric_fields": meta["schema"]["numeric_obs"],
        "has_markers": _io.markers_df(ds.adata) is not None,
        "spatial": meta.get("spatial", False),
        "modalities": meta.get("modalities", {}),
    }


@mcp.tool()
def search_genes(path: str, query: str, limit: int = 30) -> list[str]:
    """Search gene names in a dataset (case-insensitive prefix + substring)."""
    return _load(path).genes(query, limit=limit)


@mcp.tool()
def set_style(preset: str = "bold", palette: str = "okabe-ito") -> str:
    """Set the global figure style for subsequent plot_* tools.

    preset: "bold" (figures4papers, default) or "nature" (compact journal).
    palette: "okabe-ito" (CVD-safe) or a journal scheme — "npg" (Nature),
    "aaas" (Science), "nejm", "lancet", "jama", "publication".
    """
    _api.set_publication_style(preset, palette=palette)
    return f"style set: preset={preset!r}, palette={palette!r}"


# ------------------------------------------------------------------ tables
@mcp.tool()
def top_markers(path: str, group: str | None = None, top_n: int = 10) -> str:
    """Top marker / DE genes per group as a text table."""
    df = _api.markers_table(_load(path), group=group, top_n=top_n)
    return df.to_string(index=False)


@mcp.tool()
def composition(path: str, group: str | None = None, split: str | None = None) -> str:
    """Group × split composition (fractions) as a text table."""
    df = _api.composition_table(_load(path), group=group, split=split)
    return df.to_string(index=False)


# ------------------------------------------------------------------ plots (PNG)
@mcp.tool()
def plot_embedding(path: str, color: str | None = None, gene: str | None = None,
                   embedding: str | None = None) -> Image:
    """Embedding scatter (UMAP/t-SNE/PCA) colored by an obs column or a gene."""
    return _png(_api.plot_embedding(_load(path), color=color, gene=gene,
                                    embedding=embedding))


@mcp.tool()
def plot_dotplot(path: str, genes: list[str], group: str | None = None) -> Image:
    """Dot plot: mean expression (colour) × fraction expressing (size) per group."""
    return _png(_api.plot_dotplot(_load(path), genes, group=group))


@mcp.tool()
def plot_violin(path: str, gene: str, group: str | None = None) -> Image:
    """Violin plot of a gene's expression grouped by a metadata column."""
    return _png(_api.plot_violin(_load(path), gene, group=group))


@mcp.tool()
def plot_heatmap(path: str, genes: list[str], group: str | None = None) -> Image:
    """Expression heatmap (genes × cells) sorted and annotated by group."""
    return _png(_api.plot_heatmap(_load(path), genes, group=group))


@mcp.tool()
def plot_bar(path: str, gene: str, group: str | None = None,
             sort: str | None = "descending") -> Image:
    """Grouped bar chart of mean ± SEM expression of a gene across groups."""
    return _png(_api.plot_bar(_load(path), gene, group=group, sort=sort))


@mcp.tool()
def plot_composition(path: str, group: str | None = None,
                     split: str | None = None) -> Image:
    """Stacked bar of group composition across a sample/condition column."""
    return _png(_api.plot_composition(_load(path), group=group, split=split))


@mcp.tool()
def plot_spatial(path: str, color: str | None = None, gene: str | None = None) -> Image:
    """Spatial scatter (cells/spots at tissue coordinates) coloured by a metadata
    column or a feature — a gene, or a multi-omics feature as 'modality:feature'
    (e.g. 'protein:CD3'). Needs a dataset with obsm['spatial']."""
    return _png(_api.plot_spatial(_load(path), color=color, gene=gene))


@mcp.tool()
def plot_spatial_genes(path: str, genes: list[str]) -> Image:
    """Grid of spatial plots, one gene (or 'modality:feature') per panel."""
    return _png(_api.plot_spatial_genes(_load(path), genes))


@mcp.tool()
def plot_spatial_pie(path: str, proportions_key: str = "proportions") -> Image:
    """Spatial scatter-pie: each spot drawn as a pie of its cell-type proportions
    (spatial deconvolution). Needs obsm[proportions_key]."""
    return _png(_api.plot_spatial_pie(_load(path), proportions_key=proportions_key))


@mcp.tool()
def plot_feature_scatter(path: str, x: str, y: str, color: str | None = None) -> Image:
    """Bivariate feature scatter (flow-cytometry style) of two features x vs y —
    genes or multi-omics features ('modality:feature'), optionally coloured by a
    metadata column."""
    return _png(_api.plot_feature_scatter(_load(path), x, y, color=color))


@mcp.tool()
def plot_coexpression(path: str, feature_x: str, feature_y: str,
                      on_spatial: bool = False) -> Image:
    """Two-feature co-expression on the embedding (or spatial): feature_x=red,
    feature_y=green, co-expressing cells glow yellow. Features are genes or
    'modality:feature'."""
    return _png(_api.plot_coexpression(_load(path), feature_x, feature_y,
                                       on_spatial=on_spatial))


@mcp.tool()
def plot_feature_density(path: str, x: str, y: str) -> Image:
    """2-D density (hexbin) of two features — flow-cytometry-style gating that
    reveals populations hidden by overplotting. Features are genes or
    'modality:feature'."""
    return _png(_api.plot_feature_density(_load(path), x, y))


def main() -> None:
    """Console-script entry point: run the stdio MCP server."""
    mcp.run()


if __name__ == "__main__":
    main()
