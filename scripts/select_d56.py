#!/usr/bin/env python
"""D-56: admit the luminous hot stars of D-55 (abundance and RVS_WARN cuts dropped, STAR kept) to the D-53 sample.

Labels follow D-28 without the SP_SUCCESS requirement: SP temperature, gravity and model where RVS is at its
15 000 K limit (>= 14 900 K) and SP gives >= 15 000 K with finite errors; RVS otherwise.  Bins: D-41 edges.
HOT_FLAG bits: 1 admitted by D-56, 2 abundance at the grid edge, 4 [alpha/Fe] < 0.3, 8 RVS_WARN, 16 SP labels with a
failed SP flag, 32 H-alpha emission removed with the LVM-DAP (set by clean_emission.py), 64 He I lines detected.
Writes the candidate table (builder --candidates) and the manifest with every admitted star.
"""
import os
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from desi_lvm_rsp import binning as B            # noqa: E402
from desi_lvm_rsp import catalog as cat          # noqa: E402

I = ROOT / "data/interim"
R31 = ROOT / "reports/31_desi_hot_stars"
PARAM = {"LOG10_TEFF": "FINAL_LOG10_TEFF", "LOGG": "FINAL_LOGG", "FEH": "FINAL_FEH", "ALPHAFE": "FINAL_ALPHAFE"}


def top_n(bin_id, kept, sn, tid, n=10):
    """Mask: every star of non-kept bins, and the n best by S/N (ties by TARGETID) of each kept bin."""
    o = np.lexsort((tid, -sn, bin_id))
    b = bin_id[o]
    start = np.r_[0, np.flatnonzero(np.diff(b)) + 1]
    pos = np.arange(b.size) - np.repeat(start, np.diff(np.r_[start, b.size]))
    out = np.zeros(b.size, bool)
    out[o] = pos < n
    return out | ~kept


def main():
    hot = pd.read_parquet(I / "desi_dr1_hot_d55.parquet")
    fl = pd.read_parquet(I / "desi_dr1_quality_selection_flags_d41.parquet", columns=["MWSALL_ROW", "REGIME", "SELECTED"] + [f"PASS_{k:02d}" for k in range(14)])
    fl = fl[fl.MWSALL_ROW.isin(hot.MWSALL_ROW)].set_index("MWSALL_ROW")
    ok = fl.REGIME.eq("hot_rvs") & fl[[f"PASS_{k:02d}" for k in range(14) if k not in (0, 12, 13)]].all(axis=1)
    rows = fl.index[ok & ~fl.SELECTED]                                  # admitted by D-56
    old = fl.index[ok & fl.SELECTED]                                    # already passed every cut
    cand = pd.read_parquet(I / "desi_dr1_quality_selected_d41.parquet")
    sn = pd.read_parquet(I / "desi_dr1_sn_selected.parquet", filters=[("MWSALL_ROW", "in", [int(x) for x in rows])]).set_index("MWSALL_ROW").loc[rows].reset_index()
    lab = ((sn.RVS_TEFF >= 14900) & (sn.SP_TEFF >= 15000) & np.isfinite(sn[["SP_TEFF_ERR", "SP_LOGG_ERR"]]).all(axis=1)
           & (sn[["SP_TEFF_ERR", "SP_LOGG_ERR"]] > 0).all(axis=1)).to_numpy()
    sn["REGIME"], sn["HOT_BY"] = np.where(lab, "hot_sp", "hot_rvs"), "RVS"
    for p in ("TEFF", "LOGG", "FEH", "ALPHAFE"):
        use = lab & (p in ("TEFF", "LOGG"))
        for e in ("", "_ERR"):
            sn[f"FINAL_{p}{e}"] = np.where(use, sn[f"SP_{p}{e}"], sn[f"RVS_{p}{e}"])
        sn[f"{p}_SOURCE"] = np.where(use, "SP", "RVS")
    sn["FINAL_LOG10_TEFF"] = np.log10(sn.FINAL_TEFF); sn["FINAL_LOG10_TEFF_ERR"] = sn.FINAL_TEFF_ERR / sn.FINAL_TEFF / np.log(10)
    from astropy.io import fits
    with fits.open(os.environ.get("DESI_MWSALL", "data/raw/mwsall-pix-iron.fits"), memmap=True) as h:
        g = h["GAIA"].data
        for c in ("DISTANCE_GSPPHOT", "AG_GSPPHOT"):
            for e in ("", "_LOWER", "_UPPER"):
                col = g[c + e]; sn["GAIA_" + c + e] = [float(col[int(i)]) for i in sn.MWSALL_ROW]
    for c in cand:
        if c not in sn:
            sn[c] = np.nan if cand[c].dtype.kind == "f" else 0
    allc = pd.concat([cand, sn[cand.columns].astype({c: cand[c].dtype for c in cand if cand[c].dtype.kind in "iufb"})], ignore_index=True)
    allc.to_parquet(I / "desi_dr1_candidates_d56.parquet")

    par = lambda t: {k: t[v].to_numpy(float) for k, v in PARAM.items()}
    edges, _, flat41, _, _ = B.bin_stars(par(cand)); e2 = B.bin_stars(par(allc))[0]
    same = {k: bool(edges[k].size == e2[k].size and np.allclose(edges[k], e2[k])) for k in edges}
    names = list(B.MIN_WIDTH); shape = [edges[k].size - 1 for k in names]
    b = np.ravel_multi_index(np.stack([B.assign(par(allc)[k], edges[k]) for k in names]), shape)
    if not np.array_equal(b[:len(cand)], flat41):
        raise SystemExit("bins of the earlier candidates changed")
    cnt = np.bincount(b); allc["BIN_ID"], allc["BIN_N"] = b, cnt[b]; allc["BIN_KEPT"] = allc.BIN_N > B.MIN_N_ST

    man, _ = cat.read_manifest(I / "desi_dr1_bins_d53.parquet"); d = pd.DataFrame({k: np.asarray(v) for k, v in man.items()})
    d["HOT_FLAG"] = 0
    full, _ = cat.read_manifest(I / "desi_dr1_bins_d41_top10_SN_B.parquet"); full = pd.DataFrame({k: np.asarray(v) for k, v in full.items()})
    back = full[full.MWSALL_ROW.isin(old) & ~full.MWSALL_ROW.isin(d.MWSALL_ROW)].copy(); back["HOT_FLAG"] = 0   # removed only by the H-alpha test
    new = sn.copy(); new["HOT_FLAG"] = 1
    hs = hot.set_index("MWSALL_ROW").loc[new.MWSALL_ROW]
    f = fl.loc[new.MWSALL_ROW]
    new["HOT_FLAG"] += 2 * (~f.PASS_12.to_numpy()) + 4 * (~f.PASS_13.to_numpy()) + 8 * (~f.PASS_00.to_numpy()) + 16 * (lab & (new.SP_SUCCESS != 1).to_numpy())
    for k in ("STAR_ID", "COADD_RELPATH", "RVMOD_RELPATH", "SPMOD_RELPATH"):
        new[k] = hs[k].to_numpy()
    new["IN_PILOT"] = new["IN_EXT1000"] = False; new["BIN_RANK_SN_B"] = new["BIN_KOPT_RANK_SN"] = -1
    he = pd.read_csv(R31 / "classes.csv").set_index("MWSALL_ROW")
    m = pd.concat([d, back, new.reindex(columns=d.columns, fill_value=0)], ignore_index=True)
    lum = m.MWSALL_ROW.isin(hot.MWSALL_ROW).to_numpy()
    good = m.MWSALL_ROW.map(he.He).isin(["clear", "probable"]).to_numpy()
    m["HOT_FLAG"] += 64 * (lum & good)
    pos = allc.drop_duplicates("MWSALL_ROW").set_index("MWSALL_ROW").loc[m.MWSALL_ROW]
    was = m.BIN_KEPT.to_numpy(bool).copy(); isold = np.arange(len(m)) < len(d)
    for k in ("BIN_ID", "BIN_N", "BIN_KEPT"):
        m[k] = pos[k].to_numpy()
    keep = top_n(m.BIN_ID.to_numpy(), m.BIN_KEPT.to_numpy(bool), m.SN_B.to_numpy(float), m.TARGETID.to_numpy())
    s = {"decision": "D-56", "admitted_by_D56": len(rows), "candidates_already_passing": len(old), "readmitted_after_Ha_cut": len(back),
         "SP_labels": int(lab.sum()), "adaptive_edges_unchanged_by_new_stars": same, "earlier_stars_displaced_from_top_ten": int((~keep & isold).sum()),
         "new_stars_not_in_top_ten": int((~keep & ~isold).sum()), "earlier_sparse_stars_now_in_kept_bins": int((~was & m.BIN_KEPT.to_numpy(bool) & isold & keep).sum()),
         "new_in_kept_bins": int((m.BIN_KEPT.to_numpy(bool) & ~isold & keep).sum()), "new_as_single_inputs": int((~m.BIN_KEPT.to_numpy(bool) & ~isold & keep).sum())}
    m = m[keep].reset_index(drop=True)
    s["n_out"] = len(m); s["hot_normal_gravity_T_ge_12000"] = int(((m.FINAL_TEFF >= 12000) & (m.FINAL_LOGG <= 6)).sum()); s["T_ge_15000"] = int(((m.FINAL_TEFF >= 15000) & (m.FINAL_LOGG <= 6)).sum())
    out = {k: m[k].to_numpy().astype(str) if m[k].dtype.kind not in "iufb" else m[k].to_numpy() for k in m}
    s["digest"] = cat.manifest_digest(out)
    cat.write_manifest(out, {"sample_type": "D-56 sample before emission cleaning", "manifest_sha256_content": s["digest"]}, I / "desi_dr1_bins_d56_raw.parquet")
    m[m.MWSALL_ROW.isin(list(rows) + list(old))].to_parquet(I / "desi_dr1_hot_d56_members.parquet")
    (R31 / "selection_d56.json").write_text(json.dumps(s, indent=1)); print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
