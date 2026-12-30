#!/usr/bin/env python
"""build_two_stage.py with the D-46 gap limit at 5 px: for D-57 without log g > 6, n = 342 (user 2026-12-29), and D-60 (user 2026-12-30).

A separate entry point keeps the stage-1 code, and so its cached result, unchanged.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_two_stage as bt                     # noqa: E402

if __name__ == "__main__":
    label = sys.argv[sys.argv.index("--label") + 1] if "--label" in sys.argv else ""
    if label not in ("d60ts", "d60tsnowd") and not (label == "d57tsnowd" and sys.argv[sys.argv.index("--n-clusters") + 1:][:1] == ["342"]):
        raise SystemExit("only approved for version 60 and for d57tsnowd, n = 342")
    f = bt.lib.d46_range_and_gaps
    lim = 6 if label in ("d60ts", "d60tsnowd") and "--n-clusters" in sys.argv and sys.argv[sys.argv.index("--n-clusters") + 1:] and sys.argv[sys.argv.index("--n-clusters") + 1] == "729" else 5   # D-61
    bt.lib.d46_range_and_gaps = lambda cnt: f(cnt, lim)
    sys.exit(bt.main())
