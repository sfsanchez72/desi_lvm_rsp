#!/usr/bin/env python
"""D-45 (provisional) A0 policy applied to the approved two-stage manifest: counts by regime, A0 source and
status, and A0 distributions (no spectra needed).  Run with python -I.  Writes
reports/18_extinction/18_d45_manifest_coverage.txt."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_two_stage as b2                     # noqa: E402

rep = {}
class A: manifest = str(b2.MANIFEST)
man, dig = b2.load_inputs(A, rep)
reg = np.asarray(man["REGIME"]).astype(str); src = np.asarray(man["A0_SOURCE"]).astype(str)
st = np.asarray(man["A0_STATUS"]).astype(str); a0 = np.asarray(man["A0"], float)
ag = np.asarray(man["G_AZERO_GSPPHOT"], float); T = np.asarray(man["FINAL_TEFF"], float)
L = [f"manifest {dig[:16]}..  stars {reg.size}  reference stars {rep['d45_reference_stars']}", ""]
L.append(f"{'regime':8s} {'source':10s} {'status':14s} {'n':>6s}  A0 p10/p50/p90")
for r in ("cool", "hot_rvs", "hot_sp"):
    for s_, t_ in sorted(set(zip(src[reg == r], st[reg == r]))):
        m = (reg == r) & (src == s_) & (st == t_)
        q = np.nanpercentile(a0[m], [10, 50, 90]).round(3).tolist() if np.isfinite(a0[m]).any() else "-"
        L.append(f"{r:8s} {s_:10s} {t_:14s} {m.sum():6d}  {q}")
c = (reg == "cool") & (T < 4500)
e = c & (src == "EMPIRICAL")
L += ["", f"cool < 4500 K: {c.sum()}; empirical {e.sum()} ({e.sum()/c.sum():.3f}); not dereddened {(c & ~np.isfinite(a0)).sum()}",
      f"  for the empirical ones: GSP-Phot A0 p50 {np.nanmedian(ag[e]):.3f} -> empirical p50 {np.median(a0[e]):.3f}",
      f"  neighbour count p10/p50 {np.percentile(man['A0_NNB'][e], [10, 50]).tolist()}; radius 1/2/4 deg: "
      f"{[int((man['A0_RADIUS'][e] == r).sum()) for r in (1.0, 2.0, 4.0)]}; neighbour scatter p50 {np.median(man['A0_SCATTER'][e]):.3f}",
      f"dereddened total {np.isfinite(a0).sum()} of {a0.size}"]
out = ROOT / "reports/18_extinction/18_d45_manifest_coverage.txt"
out.write_text("\n".join(L) + "\n"); print("\n".join(L))
