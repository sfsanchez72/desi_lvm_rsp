"""The notebooks are those of their sources, were executed without errors, and hold no local paths."""
import re
import sys
from pathlib import Path

import pytest

nbf = pytest.importorskip("nbformat")
FOLDER = Path(__file__).resolve().parents[1] / "notebooks"
sys.path.insert(0, str(FOLDER))
from build_notebooks import read_cells           # noqa: E402

SOURCES = sorted((FOLDER / "source").glob("*.py"))


def test_there_are_two_sources():
    assert [p.stem for p in SOURCES] == ["build_desi_rsp", "validate_desi_rsp"]


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: p.stem)
def test_notebook_matches_source_and_was_run(path):
    nb = nbf.read(FOLDER / f"{path.stem}.ipynb", 4)
    nbf.validate(nb)
    assert [(c.cell_type, c.source) for c in nb.cells] == read_cells(path)
    code = [c for c in nb.cells if c.cell_type == "code"]
    assert [c.execution_count for c in code] == list(range(1, len(code) + 1))
    text = "\n".join(str(o.get("text", "")) + str(o.get("data", {}).get("text/plain", "")) for c in code for o in c.outputs)
    assert not any(o.output_type == "error" for c in code for o in c.outputs)
    assert not re.search(r"/(home|storage|mnt)/", text)
    if path.stem == "build_desi_rsp":
        assert "same inputs and groups: True" in text
