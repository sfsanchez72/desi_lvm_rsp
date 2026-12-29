#!/usr/bin/env python
"""build_two_stage.py with the D-46 gap limit at 5 px: only for D-57 without log g > 6, n = 342 (user 2026-12-29).

A separate entry point keeps the stage-1 code, and so its cached result, unchanged.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_two_stage as bt                     # noqa: E402

if __name__ == "__main__":
    if "d57tsnowd" not in sys.argv or sys.argv[sys.argv.index("--n-clusters") + 1:][:1] != ["342"]:
        raise SystemExit("only approved for d57tsnowd, n = 342")
    f = bt.lib.d46_range_and_gaps
    bt.lib.d46_range_and_gaps = lambda cnt: f(cnt, 5)
    sys.exit(bt.main())
