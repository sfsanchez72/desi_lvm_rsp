#!/usr/bin/env python
"""D-63: DESI templates fitted with MaStar (c342) and with themselves (d342); same measures as D-58 (a1235 = DESI, m1235 = MaStar control)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import desi_templates_test as dt                 # noqa: E402  (sets the folder and the sets of D-63)

mt = dt.mt
OUT = mt.ROOT / "reports/42_referee/symmetric"


def measures(r):
    n = len(r); r = r[r.fitted]; T = 10 ** r.lteff; o = {"attempted": n, "fitted": len(r), "chi2": round(float(r.chi2.median()), 3)}
    G = {"all, log g<=6": r.logg <= 6, "log g<3.5, Teff>=3500": (r.logg < 3.5) & (T >= 3500), "log g<3, Teff>=3500": (r.logg < 3) & (T >= 3500),
         "3.5<=log g<=6": (r.logg >= 3.5) & (r.logg <= 6), "Teff>=10000, log g<=6": (T >= 10000) & (r.logg <= 6), "Teff<3500": T < 3500, "log g>6": r.logg > 6}
    for k, m in G.items():
        g = r[m]
        if len(g):
            o[k] = {"N": len(g), "to_dwarf": int((g.r_logg >= 3.5).sum()), "to_giant": int((g.r_logg < 3.5).sum()), "chi2": round(float(g.chi2.median()), 2),
                    "dTeff_K": [int(v) for v in np.percentile(10 ** g.r_lteff - 10 ** g.lteff, [16, 50, 84])],
                    **{p: [round(float(v), 3) for v in np.percentile(g["r_" + p] - g[p], [16, 50, 84])] for p in ("logg", "feh", "afe")}}
    return o


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); S = {}
    for s in ("a1235", "m1235"):
        S[s] = measures(pd.read_csv(mt.ROOT / f"reports/36_mastar_templates/{s}.csv"))
    for s in ("c342", "d342"):
        r = mt.collect(s)
        if r is not None:
            r.to_csv(OUT / f"{s}.csv", index=False); S[s] = measures(r)
    (OUT / "symmetric.json").write_text(json.dumps(S, indent=1))
    for s, v in S.items():
        print(s, {k: v[k] for k in ("attempted", "fitted", "chi2")})
        for k, o in v.items():
            if isinstance(o, dict): print("   ", k, o)
