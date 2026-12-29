#!/usr/bin/env python
"""D-57 inspection: do the adopted models describe the spectra of the new hot stars?

For every star the RVS and the SP model are compared with the spectrum around H-beta, H-gamma and H-delta (+-120 A, ratio
fitted with a second-order polynomial), without using any catalogue flag.  Table and montage in reports/34_hot_d57.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import clean_d57 as c                            # noqa: E402
from desi_lvm_rsp import preprocess as pp        # noqa: E402

LINES = {"Hb": 4861.33, "Hg": 4340.47, "Hd": 4101.74}


def one(r):
    s = dict(np.load(c.path(pd.Series(r)))); o = {"STAR_ID": r["STAR_ID"]}; keep = {}
    for src, v in (("RVMOD", r["RVS_VRAD"]), ("SPMOD", r["SP_RV_ADOP"])):
        try:
            p = pp.process_star(s, src, float(v), ivar_floor=1e-3, sp_linear=True)
        except Exception as e:
            o["error_" + src] = type(e).__name__; continue
        w, f, e, m, ok = (p[k] for k in ("wave", "flux", "err", "model", "valid")); res, n, x2, y = [], 0, 0.0, []
        for l in LINES.values():
            k = ok & (np.abs(w - l) < 120) & np.isfinite(f * e * m) & (e > 0) & (m > 0)
            if k.sum() < 100:
                continue
            t = (w[k] - l) / 120; q = np.polyval(np.polyfit(t, f[k] / m[k], 2, w=m[k] / e[k]), t); d = f[k] / (m[k] * q) - 1
            x2 += float(np.sum((d * m[k] * q / e[k]) ** 2)); n += int(k.sum()); res.append(d); y.append((w[k], f[k], m[k] * q))
        if n:
            o["chi2_" + src], o["rms_" + src] = x2 / n, float(np.std(np.concatenate(res))); keep[src] = y
    return o, keep


def main():
    m = pd.read_parquet(c.I / "desi_dr1_hot_d57.parquet")
    with Pool(6) as p:
        R = p.map(one, m.to_dict("records"), chunksize=10)
    t = pd.DataFrame([a for a, _ in R]).merge(m, on="STAR_ID"); sp = t.REGIME.eq("hot_sp"); t["rms_adopted"] = np.where(sp, t.rms_SPMOD, t.rms_RVMOD)
    t.to_csv(c.REP / "inspection.csv", index=False); S = {"n": len(t), "no_model": int(t.rms_adopted.isna().sum())}
    for name, k in {"SP adopted, SP success": sp & (t.HOT_FLAG & 16 == 0), "SP adopted, no SP success": sp & (t.HOT_FLAG & 16 > 0), "RVS adopted": ~sp}.items():
        g = t[k]; S[name] = {"N": len(g), "rms_RVS_model": round(float(g.rms_RVMOD.median()), 4), "rms_SP_model": round(float(g.rms_SPMOD.median()), 4), "SP_better": round(float((g.chi2_SPMOD < g.chi2_RVMOD).mean()), 2),
                             "Teff_RVS": round(float(g.RVS_TEFF.median())), "Teff_SP": round(float(g.SP_TEFF.median())), "adopted_rms_p90": round(float(g.rms_adopted.quantile(.9)), 4), "adopted_rms_above_0.05": int((g.rms_adopted > .05).sum())}
    (c.REP / "inspection.json").write_text(json.dumps(S, indent=1)); print(json.dumps(S, indent=1))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    w = t.sort_values("rms_adopted", ascending=False).index[:12]; h = t[t.FINAL_TEFF > 15000].index; h = h[:12]
    for tag, ix in (("worst", w), ("hottest", h)):
        F, A = plt.subplots(4, 3, figsize=(20, 18)); col = plt.cm.plasma([.05, .45, .75])
        for a, i in zip(A.flat, ix):
            for k, (x, f, y) in enumerate(R[i][1].get("SPMOD" if sp[i] else "RVMOD", [])):
                n = np.median(f); a.plot(x, f / n + 0 * k, color=col[0], lw=.8); a.plot(x, y / n, color=col[1], lw=1.4)
            a.set_title(f"{t.STAR_ID[i]} {t.REGIME[i][4:].upper()} {t.FINAL_TEFF[i]:.0f}/{t.FINAL_LOGG[i]:.1f}/{t.FINAL_FEH[i]:.1f}/{t.FINAL_ALPHAFE[i]:.1f} rms {t.rms_adopted[i]:.3f}", fontsize=14)
        F.tight_layout(); F.savefig(c.REP / f"inspection_{tag}.png", dpi=55); plt.close(F)


if __name__ == "__main__":
    main()
