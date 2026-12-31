"""Sphinx configuration.  Build: python -m sphinx -W -b html docs/sphinx docs/sphinx/_build/html"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

project = "DESI stellar templates for the LVM-DAP"
author = "S. F. Sánchez"
copyright = "2026, S. F. Sánchez"
version = release = "57"
extensions = ["sphinx.ext.autodoc", "sphinx.ext.mathjax"]
autodoc_member_order = "bysource"
autodoc_typehints = "none"
html_theme = "alabaster"
html_theme_options = {"description": "Resolved stellar population templates from DESI DR1", "page_width": "1100px", "sidebar_width": "240px"}
exclude_patterns = ["_build"]


def literal(app, what, name, obj, options, lines):
    """The descriptions in the code are plain text, not reStructuredText: show them as they are."""
    if any(x.strip() for x in lines):
        lines[:] = ["::", ""] + ["   " + x for x in lines] + [""]


def setup(app):
    app.connect("autodoc-process-docstring", literal)
