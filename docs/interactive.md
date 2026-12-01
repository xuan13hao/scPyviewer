# Interactive demo

The app isn't just static plots — these run **in your browser, right here**.

## Live viewer (no install, no server)

The viewer below runs entirely client-side via
[stlite](https://github.com/whitphx/stlite) (Streamlit compiled to
WebAssembly). Pick a metadata column or a gene in the sidebar to recolour the
embedding, and — the key interactive workflow — **lasso or box-select cells to
see what marks them**: the sidebar shows the selection's cell-type composition
and the genes enriched in it (the select → differential-expression loop that
defines tools like cellxgene, here with no server). All on a 3,200-cell
chicken-heart subset.

```{raw} html
<iframe src="_static/demo/live.html" title="scPyviewer live demo"
        width="100%" height="720"
        style="border:1px solid var(--pst-color-border,#ddd);border-radius:8px"
        loading="lazy"></iframe>
```

*(First load fetches the Python runtime, ~10–20 s; afterwards it's instant.)*

## Interactive figures

The viewer's plots are real [Plotly](https://plotly.com/python/) figures — zoom,
pan, and hover below. These are produced by the same `plot_*` code the app uses.

::::{tab-set}
:::{tab-item} Embedding — cell type
```{raw} html
<iframe src="_static/demo/embedding_celltype.html" width="100%" height="560" style="border:0" loading="lazy"></iframe>
```
:::
:::{tab-item} Embedding — gene
```{raw} html
<iframe src="_static/demo/embedding_gene.html" width="100%" height="560" style="border:0" loading="lazy"></iframe>
```
:::
:::{tab-item} Dot plot
```{raw} html
<iframe src="_static/demo/dotplot.html" width="100%" height="520" style="border:0" loading="lazy"></iframe>
```
:::
::::

## Run the full app on your own data

The in-browser demo above is a lightweight preview. The full Streamlit app
(all tabs: embedding, expression, markers/DE, cross-dataset comparison, export)
runs with one command and deploys with no code:

```{code-block} bash
pip install 'scPyviewer[all]'
scpyviewer --data-dir /path/to/your/h5ad_folder   # http://localhost:8501
```

**No-code shareable deployment:**

- **Streamlit Community Cloud** — push a repo with `scPyviewer/app.py` + your
  `.h5ad`, click *New app*, point it at `scPyviewer/app.py`. Free public URL.
- **Hugging Face Spaces** — create a *Streamlit* Space, add `scPyviewer` to
  `requirements.txt` and your data, set the app file to the launcher.
- **Docker** —
  ```dockerfile
  FROM python:3.11-slim
  RUN pip install 'scPyviewer[all]'
  COPY data/ /data/
  CMD ["scpyviewer", "--data-dir", "/data", "--server.address", "0.0.0.0"]
  ```

Collaborators then explore the data at a URL — no Python, no R, no install.
```
