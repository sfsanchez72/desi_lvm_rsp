#!/usr/bin/env python
"""D-50 first stage: recovered minus injected parameters of scripts/recovery_test.py.

Bias = median, scatter = 1.4826 MAD, bias error by bootstrap; also the slope of recovered on injected values
(1 = perfect, 0 = no information) and the scatter of the injected values themselves for comparison.
Only spectra that the DAP fitted itself are used (finite redshift error); the others carry interpolated values.
The S/N = 5 spectra come from the second fit with SN_CUT = 2 (recovery_test.py lowsn).
"""
import os
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
D = Path(os.environ.get("DESI_RSP_STORAGE", ".") + "/recovery_d56")
OUT = ROOT / "reports/33_recovery_d56"
P = {"lteff": "Teff", "logg": "Log_g", "feh": "Fe", "afe": "alpha", "av": "Av", "v": "z", "sigma": "disp"}


def collect():
    t = pd.read_csv(D / "truth.csv").drop(columns="stars"); R = []
    for k in sorted(t.frame.unique()):
        f = D / f"out/{k}/sim-{k}.dap.fits.gz"
        if not f.exists():
            print("missing frame", k); continue
        r = fits.getdata(f, "RSP"); q = t[t.frame == k].sort_values("row").reset_index(drop=True)
        ids = np.array([int(str(x).split(".")[1]) for x in r["id"]])
        if len(r) != len(q) or not np.array_equal(ids, q.row + 1):
            raise SystemExit(f"rows of frame {k} do not match the truth table")
        for a, b in P.items():
            q["r_" + a] = np.asarray(r[b], float)
        q["fitted"] = np.isfinite(np.asarray(r["e_z"], float))
        q["r_lteff"] = np.log10(q.r_lteff); q["r_v"] = q.r_v * 299792.458
        R.append(q)
    q = pd.concat(R, ignore_index=True).set_index(["frame", "row"]); m = pd.read_csv(D / "lowsn_rows.csv")
    for K, g in m.groupby("new_frame"):
        r = fits.getdata(D / f"out/{K}/sim-{K}.dap.fits.gz", "RSP")
        if not np.array_equal([int(str(x).split(".")[1]) for x in r["id"]], g.new_row + 1):
            raise SystemExit(f"rows of frame {K} do not match")
        ix = pd.MultiIndex.from_arrays([g.frame, g.row]); C = 299792.458
        for a, b in P.items():
            v = np.asarray(r[b], float); q.loc[ix, "r_" + a] = np.log10(v) if a == "lteff" else v * C if a == "v" else v
        q.loc[ix, "fitted"] = np.isfinite(np.asarray(r["e_z"], float))
    return q.reset_index()


def stats(g, rng):
    o = {"N": len(g)}
    for a in P:
        d = (g["r_" + a] - g[a]).to_numpy(); d = d[np.isfinite(d)]
        if d.size < 5:
            continue
        x, y = g[a].to_numpy(), g["r_" + a].to_numpy(); k = np.isfinite(x) & np.isfinite(y)
        o[a] = {"bias": float(np.median(d)), "e_bias": float(np.std([np.median(rng.choice(d, d.size)) for _ in range(300)])),
                "scatter": float(1.4826 * np.median(np.abs(d - np.median(d)))), "slope": float(np.polyfit(x[k], y[k], 1)[0]),
                "input_scatter": float(1.4826 * np.median(np.abs(x - np.median(x))))}
    return o


def main():
    OUT.mkdir(exist_ok=True); r = collect(); r.to_csv(OUT / "recovered.csv", index=False); rng = np.random.default_rng(33); print("not fitted:", r[~r.fitted].groupby("sn").size().to_dict()); r = r[r.fitted]
    S = {f"{k} n={n} S/N={s:g}": stats(g, rng) for (k, n, s), g in r.groupby(["kind", "n", "sn"])}
    S["all mixtures S/N>=20"] = stats(r[(r.kind == "mix") & (r.sn >= 20)], rng)
    (OUT / "33_summary.json").write_text(json.dumps(S, indent=1))
    for k, v in S.items():
        print(f"{k:24s} N={v['N']:3d} " + "  ".join(f"{a} {v[a]['bias']:+.3f}±{v[a]['e_bias']:.3f} ({v[a]['scatter']:.3f}; {v[a]['slope']:.2f})" for a in P if a in v))


if __name__ == "__main__":
    main()
