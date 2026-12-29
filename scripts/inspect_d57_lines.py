#!/usr/bin/env python
"""D-57 inspection, second part: unmasked spikes per star and He I equivalent widths in data and adopted model."""
import json
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import clean_d57 as c                            # noqa: E402
from desi_lvm_rsp import preprocess as pp        # noqa: E402

warnings.simplefilter("ignore")
HE = {"4026": 4026.19, "4144": 4143.76, "4388": 4387.93, "4471": 4471.48, "4922": 4921.93}


def one(r):
    s = dict(np.load(c.path(pd.Series(r)))); n = 0
    for a in "BRZ":
        f, i = s[f"coadd_{a}_FLUX"], s[f"coadd_{a}_IVAR"]; q = pd.Series(f).rolling(51, center=True, min_periods=5).median().to_numpy()
        n += int((((f - q) * np.sqrt(i) > 8) & (s[f"coadd_{a}_MASK"] == 0)).sum())
    sp = r["REGIME"] == "hot_sp"; o = {"STAR_ID": r["STAR_ID"], "TEFF": r["FINAL_TEFF"], "spikes": n}
    p = pp.process_star(s, "SPMOD" if sp else "RVMOD", float(r["SP_RV_ADOP"] if sp else r["RVS_VRAD"]), ivar_floor=1e-3, sp_linear=True); w = p["wave"]
    for a, l in HE.items():
        for t in ("flux", "model"):
            x, b, y = np.abs(w - l) < 7, (np.abs(w - l) > 9) & (np.abs(w - l) < 18), p[t]; q = np.polyval(np.polyfit(w[b] - l, y[b], 1), w[x] - l); o[f"EW{a}_{t}"] = float(np.sum(1 - y[x] / q) * (w[1] - w[0]))
    return o


if __name__ == "__main__":
    m = pd.read_parquet(c.I / "desi_dr1_hot_d57.parquet")
    with Pool(6) as p:
        t = pd.DataFrame(p.map(one, m.to_dict("records"), 20))
    t.to_csv(c.REP / "inspection_lines.csv", index=False); print("spikes percentiles 50/90/99", np.percentile(t.spikes, [50, 90, 99])); print(t.nlargest(8, "spikes")[["STAR_ID", "TEFF", "spikes"]].to_string())
    for lo, hi in ((10000, 12000), (12000, 15000), (15000, 30000)):
        g = t[(t.TEFF >= lo) & (t.TEFF < hi)]; print(lo, hi, len(g), " | ".join(f"{a}: data {g[f'EW{a}_flux'].median():+.2f} model {g[f'EW{a}_model'].median():+.2f}" for a in HE))
