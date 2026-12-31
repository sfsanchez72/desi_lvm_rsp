"""Build the Jupyter notebooks from their sources.

``notebooks/source/NAME.py`` is divided into cells by lines that start with ``# %%``: ``# %% [markdown]`` for text, whose lines start
with ``# ``, and ``# %%`` for code. It is the format of ``tools/build_notebooks.py`` of the LVM-DAP.

Usage: python notebooks/build_notebooks.py [--execute] [NAME ...]
"""
import os
import re
import sys
from pathlib import Path

import nbformat as nbf

FOLDER = Path(__file__).resolve().parent
KERNEL = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}


def read_cells(path):
    """Return the cells of a source file as a list of ``(kind, text)``."""
    cells = []
    for block in re.split(r"(?m)^# %%", path.read_text())[1:]:
        head, _, text = block.partition("\n")
        kind = "markdown" if "[markdown]" in head else "code"
        cells.append((kind, (re.sub(r"(?m)^# ?", "", text) if kind == "markdown" else text).strip()))
    return cells


def build(path, execute=False):
    """Write ``NAME.ipynb``; with ``execute``, run it first."""
    nb = nbf.v4.new_notebook(metadata=KERNEL)
    for i, (kind, text) in enumerate(read_cells(path)):
        cell = (nbf.v4.new_markdown_cell if kind == "markdown" else nbf.v4.new_code_cell)(text)
        cell["id"] = f"cell-{i:03d}"
        nb.cells.append(cell)
    if execute:
        from nbclient import NotebookClient
        NotebookClient(nb, timeout=3000, kernel_name="python3", resources={"metadata": {"path": str(FOLDER)}}).execute()
        for cell in nb.cells:
            cell.metadata.pop("execution", None)
        bad = [x for x in re.findall(r'(?:/[\w.-]+){3,}', "\n".join(o.get("text", "") for c in nb.cells for o in c.get("outputs", []))) if x.startswith(str(Path.home()))]
        if bad:
            raise SystemExit(f"local paths in the output: {bad[:3]}")
    target = FOLDER / f"{path.stem}.ipynb"
    nbf.write(nb, target)
    return target


if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    chosen = [a for a in sys.argv[1:] if not a.startswith("--")]
    for p in sorted((FOLDER / "source").glob("*.py")):
        if not chosen or p.stem in chosen:
            print(build(p, "--execute" in sys.argv).name)
