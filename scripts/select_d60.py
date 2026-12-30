#!/usr/bin/env python
"""D-60: D-57 plus the cool giants.  All four parameters and the model of a star come from one pipeline
(RVS if inside its grid, otherwise SP).  Stars that fail the D-48 emission test or have no complete test are left out;
stars already among the D-57 candidates are not added again.  Bins and the ten best by SN_B as D-57.
HOT_FLAG adds 512 admitted by D-60, 1024 parameters and model from SP.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from desi_lvm_rsp import binning as B, catalog as cat            # noqa: E402
from clean_emission import S, failing                            # noqa: E402
from select_d56 import PARAM, top_n                              # noqa: E402

# inspection (report 38): 820312 damaged (most of 7700-8650 A masked, wrong model), 820408 not described by its model, 820449 carbon star
LEFT_OUT = {820312, 820408, 820449}
I, REP, DS = ROOT / "data/interim", ROOT / "reports/38_cool_giants", S / "data/interim"


def main():
    new, s = [], {"decision": "D-60"}
    for f, e, d in (("cool_d60", "emission", "cool_d60_spectra"), ("cool_d60b", "emission_b", "cool_d60b_spectra")):
        m = pd.read_parquet(I / f"desi_dr1_{f}.parquet"); t = pd.read_parquet(REP / e / "20_emission_lines.parquet").set_index("STAR_ID").reindex(m.STAR_ID)
        unt = (t.T2_emis.isna() | ~np.isfinite(t.B_Ha_EW.astype(float))).to_numpy(); bad = failing(t).to_numpy()
        s[f] = {"n": len(m), "emission": m.STAR_ID[bad].tolist(), "untested": m.STAR_ID[unt].tolist()}; new.append(m[~bad & ~unt].assign(_dir=d))
    n = pd.concat(new, ignore_index=True); s["left_out_inspection"] = sorted(LEFT_OUT); n = n[~n.STAR_ID.isin(LEFT_OUT)].reset_index(drop=True); cand = pd.read_parquet(I / "desi_dr1_candidates_d57.parquet"); s["already_candidates"] = int(n.MWSALL_ROW.isin(cand.MWSALL_ROW).sum()); n = n[~n.MWSALL_ROW.isin(cand.MWSALL_ROW)].reset_index(drop=True)
    c = pd.read_parquet(I / "desi_dr1_sn_candidates.parquet", filters=[("MWSALL_ROW", "in", n.MWSALL_ROW.tolist())]).drop_duplicates("MWSALL_ROW").set_index("MWSALL_ROW").reindex(n.MWSALL_ROW).reset_index()
    for k in n:
        if k in cand and k not in c:
            c[k] = n[k].to_numpy()
    c["FINAL_LOG10_TEFF_ERR"] = c.FINAL_TEFF_ERR / c.FINAL_TEFF / np.log(10)
    for k in cand:
        if k not in c:
            c[k] = np.nan if cand[k].dtype.kind == "f" else 0
    allc = pd.concat([cand, c[cand.columns].astype({k: cand[k].dtype for k in cand if cand[k].dtype.kind in "iufb"})], ignore_index=True); allc.to_parquet(I / "desi_dr1_candidates_d60.parquet")
    par = lambda x: {a: x[b].to_numpy(float) for a, b in PARAM.items()}
    edges = B.bin_stars(par(pd.read_parquet(I / "desi_dr1_quality_selected_d41.parquet", columns=list(PARAM.values()))))[0]; names = list(B.MIN_WIDTH)
    b = np.ravel_multi_index(np.stack([B.assign(par(allc)[a], edges[a]) for a in names]), [edges[a].size - 1 for a in names]); cnt = np.bincount(b); pos = pd.Series(np.arange(len(allc)), index=allc.MWSALL_ROW)
    d, _ = cat.read_manifest(I / "desi_dr1_bins_d57.parquet"); d = pd.DataFrame({k: np.asarray(v) for k, v in d.items()})
    n["HOT_FLAG"] = 512 + 1024 * n.TEFF_SOURCE.eq("SP"); n["IN_PILOT"] = n["IN_EXT1000"] = False; n["BIN_RANK_SN_B"] = n["BIN_KOPT_RANK_SN"] = -1
    m = pd.concat([d, n[d.columns]], ignore_index=True); m["BIN_ID"] = b[pos.loc[m.MWSALL_ROW].to_numpy()]; m["BIN_N"] = cnt[m.BIN_ID]; m["BIN_KEPT"] = m.BIN_N > B.MIN_N_ST
    isnew = np.arange(len(m)) >= len(d); keep = top_n(m.BIN_ID.to_numpy(), m.BIN_KEPT.to_numpy(bool), m.SN_B.to_numpy(float), m.TARGETID.to_numpy())
    s.update(new_passing=len(n), new_in_library=int((keep & isnew).sum()), D57_displaced=m.STAR_ID[~keep & ~isnew].tolist()); a = m[keep & isnew]
    s.update(Teff={f"<{x}": int((a.FINAL_TEFF < x).sum()) for x in (3300, 3500, 3700, 4000, 5000)}, source=a.TEFF_SOURCE.value_counts().to_dict(), bins_of_new=int(a.BIN_ID.nunique()), new_in_sparse_bins=int((~a.BIN_KEPT).sum()))
    m = m[keep].reset_index(drop=True); out = {k: m[k].to_numpy().astype(str) if m[k].dtype.kind not in "iufb" else m[k].to_numpy() for k in m}; s["n_total"], s["digest"] = len(m), cat.manifest_digest(out)
    cat.write_manifest(out, {"sample_type": "D-60 sample", "manifest_sha256_content": s["digest"]}, I / "desi_dr1_bins_d60.parquet")
    O = DS / "bins_d60_spectra"; O.mkdir(exist_ok=True)
    for src in ("bins_d57_spectra", "cool_d60_spectra", "cool_d60b_spectra"):
        for f in (DS / src).glob("star_*.npz"):
            if not os.path.lexists(O / f.name):
                os.symlink(os.path.realpath(f), O / f.name)
    (REP / "selection_d60.json").write_text(json.dumps(s, indent=1)); print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
