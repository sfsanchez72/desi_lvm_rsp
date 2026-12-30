#!/usr/bin/env python
"""D-60, D-61: the 15 LVM exposures of the MaStar comparison with the libraries of version 57 (standard) and 60 (cool stars).

Same frames, frozen LVM-DAP 2.1.6 code and options as scripts/run_mastar_test.py; MaStar is the corrected version (D-59).
  VERSION prepare | fit PART N ARM... | compare     compare: method of report 29, results in reports/40_lvm_d60 or 41_lvm_d57
"""
import contextlib
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mastar_test as t                      # noqa: E402
from mastar_zeropoint import E                   # noqa: E402

REPO = Path(__file__).resolve().parents[1]
V = sys.argv.pop(1) if sys.argv[1:2] in (["57"], ["60"]) else "60"
L = str(REPO / f"data/processed/two_stage_d{V}/desi-d{V}ts-{{}}-cl-{{}}.fits")
J = [f"{a}{V}:{e}" for a in ("obs", "mod") for e in E]


def prepare():
    import yaml
    j = json.loads((t.ROOT / "jobs.json").read_text())
    for x in J:
        a, e = x.split(":"); c = yaml.safe_load((t.ROOT / "yaml" / f"obs_{e}.yaml").read_text()); out = t.ROOT / "out" / a / e; out.mkdir(parents=True, exist_ok=True)
        c.update({"output_path": str(out) + "/", "rsp-file": L.format(a[:3], 342), "rsp-nl-file": L.format(a[:3], 36)})
        (t.ROOT / "yaml" / f"{a}_{e}.yaml").write_text(yaml.safe_dump(c, sort_keys=False)); j[x] = j[f"obs:{e}"]
        if not Path(j[x]).exists():
            raise SystemExit("missing frame " + j[x])
    (t.ROOT / "jobs.json").write_text(json.dumps(j, indent=1)); print("prepared", len(J))


def fit(part, n, *arms):
    mine = [x for x in J if not arms or x[:3] in arms][int(part)::int(n)]
    with ThreadPoolExecutor(2) as p:
        list(p.map(t.run, mine))
    bad = [x for x in mine if not list((t.ROOT / "out" / x.replace(":", "/")).glob("dap-*.dap.fits*"))]
    sys.exit(f"missing {bad}" if bad else 0)


def compare():
    sys.path.insert(0, str(REPO / "reports/evidence/probes"))
    import mastar_controlled as m
    out = REPO / {"57": "reports/41_lvm_d57", "60": "reports/40_lvm_d60"}[V]; out.mkdir(exist_ok=True); tree = t.ROOT.parent / f"lvm_d{V}_compare"; tree.mkdir(exist_ok=True)
    for a, b in (("mastar", "mastar2"), ("obs", "obs" + V), ("mod", "mod" + V)):
        if not (tree / a).is_symlink():
            (tree / a).symlink_to(t.ROOT / "out" / b)
    m.ROOT, m.OUT = tree, out
    with contextlib.redirect_stdout(io.StringIO()):
        m.main()
    for k in ("per_exposure", "summary"):
        (out / f"29_{k}.json").rename(out / f"{k}.json")
    print("written", out)


if __name__ == "__main__":
    {"prepare": prepare, "fit": fit, "compare": compare}[sys.argv[1]](*sys.argv[2:])
