"""Tests that need a reference file that is not distributed with the code are skipped, not failed."""
from pathlib import Path

import pytest

REFERENCES = Path(__file__).resolve().parents[1] / "references"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    outcome = yield
    e = outcome.excinfo[1] if outcome.excinfo else None
    if isinstance(e, FileNotFoundError) and e.filename and Path(e.filename).parent == REFERENCES:
        outcome.force_exception(pytest.skip.Exception(f"reference file not distributed: {Path(e.filename).name}"))
