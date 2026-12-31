#!/usr/bin/env python
"""D-62: numbers of Section 8.2 and Table 6 for version 56 or 57 of the templates.   recovery_compare.py 56|57

Same truth table, rows and definitions as recovery_analysis.py; slopes are Theil-Sen, as in the paper.
Writes recovered.csv and paper_numbers.json; version 57 also gives the paired change with respect to version 56.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, theilslopes

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recovery_analysis as A                    # noqa: E402

OLD = A.D
mad = lambda d: float(1.4826 * np.median(np.abs(d - np.median(d))))


def collect(ver):
    D = OLD.parent / f"recovery_d{ver}"
    for f in ("truth.csv", "lowsn_rows.csv"):
        if not (D / f).exists():
            (D / f).symlink_to(OLD / f)
    need = [D / f"out/{k}/sim-{k}.dap.fits.gz" for k in (0, 1, 2, 3, 4, 5, 100, 101)]
    if miss := [str(f) for f in need if not f.exists()]:
        raise SystemExit("missing: " + " ".join(miss))
    A.D = D
    return A.collect()


def numbers(q):
    r = q[q.fitted]; o = {"attempted_fitted": {}, "table": {}, "slope": {}, "half_range": {}, "corr_av_teff": {}}
    G = {"stars": lambda t: t.kind != "mix", "S/N 5": lambda t: (t.kind == "mix") & (t.sn == 5),
         "S/N 20": lambda t: (t.kind == "mix") & (t.sn == 20), "S/N 100": lambda t: (t.kind == "mix") & (t.sn == 100)}
    for n, m in G.items():
        g = r[m(r)]; o["attempted_fitted"][n] = [int(m(q).sum()), len(g)]
        o["table"][n] = {p: [round(float(np.median(g["r_" + p] - g[p])), 4), round(mad(g["r_" + p] - g[p]), 4)] for p in A.P}
    for n, g in (("stars", r[r.kind != "mix"]), ("mixtures", r[r.kind == "mix"])):
        o["slope"][n] = {p: [round(float(v), 3) for v in theilslopes(g["r_" + p], g[p])[:1]] for p in ("lteff", "logg", "feh", "afe", "av")}
        o["half_range"][n] = {p: round(float(np.diff(np.percentile(g[p], [16, 84]))[0] / 2), 3) for p in ("lteff", "logg", "feh", "afe", "av")}
        c = lambda t: round(float(spearmanr(t.r_av - t.av, t.r_lteff - t.lteff)[0]), 3)
        z = g.r_av <= 1e-6; o["corr_av_teff"][n] = {"all": c(g), "without A_V=0": c(g[~z]), "n A_V=0": int(z.sum())}
    return o


if __name__ == "__main__":
    ver = sys.argv[1]; out = A.ROOT / f"reports/42_referee/recovery_d{ver}"; out.mkdir(parents=True, exist_ok=True)
    q = collect(ver); q.to_csv(out / "recovered.csv", index=False); o = numbers(q)
    if ver != "56":
        b = pd.read_csv(A.ROOT / "reports/33_recovery_d56/recovered.csv")
        m = q.merge(b, on=["frame", "row"], suffixes=("", "_56")); k = m.fitted & m.fitted_56
        o["paired_minus_56"] = {"N": int(k.sum()), **{p: [round(float(v), 4) for v in np.percentile((m["r_" + p] - m[f"r_{p}_56"])[k], [16, 50, 84])] for p in A.P}}
    (out / "paper_numbers.json").write_text(json.dumps(o, indent=1)); print(json.dumps(o))
