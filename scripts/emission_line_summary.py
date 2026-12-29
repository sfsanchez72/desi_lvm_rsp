"""Summarise reports/20_emission_lines/20_emission_lines.parquet (diagnostic; no cut is applied).

Reporting thresholds (descriptive, not selection rules):
  * reference pixel tests T1 (3970 A) and T2 (H-alpha), as in the MaStar notebook;
  * line measurements, for decoupling A (LVM-DAP decompose_spectrum) and B (observed - paired model):
      strong   EW <= -1.0 A and |EW| / eEW >= 5
      moderate EW <= -0.5 A and |EW| / eEW >= 5
      outlier  EW below the median of its 250-K Teff bin by more than 5 robust sigma (1.4826 MAD), and
               |EW| / eEW >= 5 (separates emission from the systematic star/model mismatch)
Per-template exposure: fraction of each template's member stars (and of its hierarchy weight 1/(B_k n_b))
that are flagged, for every cluster count.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/20_emission_lines"
LIB = ROOT / "data/processed/two_stage_d41"
NCL = (4, 12, 36, 108, 342)


def flags(d, pre, line):
    ew, eew = d[f"{pre}_{line}_EW"], d[f"{pre}_{line}_eEW"]
    snr = np.abs(ew) / eew
    strong = (ew <= -1.0) & (snr >= 5)
    moderate = (ew <= -0.5) & (snr >= 5)
    tb = np.floor(d["FINAL_TEFF"] / 250.0)
    med = ew.groupby(tb).transform("median")
    mad = (ew - med).abs().groupby(tb).transform("median") * 1.4826
    outlier = ((ew - med) < -5 * mad) & (snr >= 5)
    return strong.fillna(False), moderate.fillna(False), outlier.fillna(False)


def main():
    d = pd.read_parquet(OUT / "20_emission_lines.parquet")
    S = {"n_stars": len(d)}
    for line in ("Ha", "He", "Hb", "CaK"):
        for pre in ("A", "B"):
            s, m, o = flags(d, pre, line)
            d[f"{pre}_{line}_strong"], d[f"{pre}_{line}_moderate"], d[f"{pre}_{line}_outlier"] = s, m, o
    d["T1"] = d["T1_emis"] == 1
    d["T2"] = d["T2_emis"] == 1
    d["T_any"] = d["T1"] | d["T2"]
    d["meas_strong"] = d["B_Ha_strong"] | d["B_He_strong"]           # B is the reference decoupling
    d["meas_outlier"] = d["B_Ha_outlier"] | d["B_He_outlier"]
    d["A_strong"] = d["A_Ha_strong"] | d["A_He_strong"]
    d["any_flag"] = d["T_any"] | d["meas_strong"]

    S["valid_tests"] = {"T1": int(d["T1_emis"].notna().sum()), "T2": int(d["T2_emis"].notna().sum())}
    cols = ["T1", "T2", "T_any", "B_Ha_strong", "B_He_strong", "B_Ha_moderate", "B_Ha_outlier", "B_He_outlier",
            "A_Ha_strong", "A_He_strong", "A_Ha_outlier", "meas_strong", "meas_outlier", "A_strong", "any_flag"]
    S["counts"] = {c: int(d[c].sum()) for c in cols}
    S["by_regime"] = {r: {c: int(g[c].sum()) for c in cols} | {"n": len(g)} for r, g in d.groupby("REGIME")}
    tb = pd.cut(d["FINAL_TEFF"], [0, 3500, 4000, 4500, 5000, 6000, 7000, 10000, 15000, 1e6])
    # EM-R2: T_any = a reference test fails; any_flag = T_any or a strong B line; untested = T1 and T2 both undefined
    S["by_teff"] = {str(k): {c: int(g[c].sum()) for c in ("T1", "T2", "T_any", "meas_strong", "A_strong", "any_flag")}
                    | {"n": len(g), "untested": int((g["T1_emis"].isna() & g["T2_emis"].isna()).sum()),
                       "T1_undefined": int(g["T1_emis"].isna().sum()), "T2_undefined": int(g["T2_emis"].isna().sum())} for k, g in d.groupby(tb, observed=True)}
    # agreement between the reference tests and the measurements (H-alpha only, where both are defined)
    S["agreement_Ha"] = pd.crosstab(d["T2"], d["B_Ha_strong"]).to_dict()
    S["agreement_Ha_A_vs_B"] = pd.crosstab(d["A_Ha_strong"], d["B_Ha_strong"]).to_dict()
    S["agreement_He"] = pd.crosstab(d["T1"], d["B_He_strong"]).to_dict()

    # per-template exposure
    flag_by_sid = dict(zip(d["STAR_ID"], d["any_flag"]))
    strong_by_sid = dict(zip(d["STAR_ID"], d["meas_strong"]))
    S["templates"] = {}
    rows = []
    for n in NCL:
        with fits.open(LIB / f"desi-d41ts-obs-cl-{n}.fits") as h:
            mem = pd.DataFrame({k: np.asarray(h["MEMBERS"].data[k]).astype(np.int64) for k in ("STAR_ID", "INPUT", "cluster")})
        mem["flag"] = mem["STAR_ID"].map(flag_by_sid).astype(bool)
        mem["strong"] = mem["STAR_ID"].map(strong_by_sid).astype(bool)
        nb = mem.groupby("INPUT")["STAR_ID"].transform("size")
        bk = mem.groupby("cluster")["INPUT"].transform("nunique")
        mem["w"] = 1.0 / (nb * bk)
        g = mem.groupby("cluster")
        t = pd.DataFrame({"n_mem": g.size(), "n_flag": g["flag"].sum(), "n_strong": g["strong"].sum(),
                          "w_flag": g.apply(lambda x: (x["w"] * x["flag"]).sum(), include_groups=False)})
        t["f_flag"] = t["n_flag"] / t["n_mem"]
        S["templates"][n] = {"with_any_flagged": int((t["n_flag"] > 0).sum()),
                             "weight_flag_gt_0.1": int((t["w_flag"] > 0.1).sum()),
                             "weight_flag_gt_0.5": int((t["w_flag"] > 0.5).sum()),
                             "max_weight_flag": float(t["w_flag"].max()), "n_templates": len(t)}
        t["n"] = n
        rows.append(t.reset_index())
    pd.concat(rows).to_csv(OUT / "20_template_exposure.csv", index=False)
    d.to_parquet(OUT / "20_emission_lines_flags.parquet")
    (OUT / "20_summary.json").write_text(json.dumps(S, indent=1, default=str))
    print(json.dumps(S, indent=1, default=str))
    figures(d)


def figures(d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    for a, pre, title in ((ax[0], "B", "observed - paired DESI model"), (ax[1], "A", "LVM-DAP decompose_spectrum")):
        a.scatter(d["FINAL_TEFF"], d[f"{pre}_Ha_EW"], s=2, c="#8a8a8a", alpha=0.4, lw=0, label="all")
        s = d[f"{pre}_Ha_strong"]
        a.scatter(d["FINAL_TEFF"][s], d[f"{pre}_Ha_EW"][s], s=6, c="#c0392b", lw=0,
                  label=f"EW <= -1 A, S/N >= 5 ({int(s.sum())})")
        a.set_xscale("log"); a.set_ylim(-15, 8); a.axhline(0, c="k", lw=0.5)
        a.set_xlabel("adopted Teff (K)"); a.set_ylabel("H-alpha EW (A; < 0 emission)")
        a.set_title(f"H-alpha, {title}"); a.legend(loc="lower left", fontsize=8, markerscale=3)
    a = ax[2]
    a.scatter(d["FINAL_TEFF"], d["T2_ratio"], s=2, c="#8a8a8a", alpha=0.4, lw=0)
    a.scatter(d["FINAL_TEFF"][d["T2"]], d["T2_ratio"][d["T2"]], s=6, c="#c0392b", lw=0,
              label=f"reference test 2 fails ({int(d['T2'].sum())})")
    a.axhline(1.1, c="k", lw=0.6, ls="--"); a.set_xscale("log"); a.set_ylim(0, 4)
    a.set_xlabel("adopted Teff (K)"); a.set_ylabel("f(6563) / mean(f(6540), f(6583))")
    a.set_title("Reference pixel test 2 (H-alpha)"); a.legend(loc="upper left", fontsize=8, markerscale=3)
    fig.savefig(OUT / "20_halpha_ew_vs_teff.png", dpi=130)


if __name__ == "__main__":
    sys.exit(main())
