#!/usr/bin/env python3
"""PROPOSAL (catalogue only, no network): complete-bin sample for the all-members vs best-subset test.

D-39.6 (user, provisional): unweighted mean is the baseline; compare all members against the
constrained best subset (k_opt_min3, SN_B) before adopting one rule.  review BIN-corrections audit:
the test needs EVERY member of each tested bin, exceptional bins plus ordinary controls spanning
occupancy and label regimes, homogeneous and broad.

Selection (deterministic):
  * exceptional: every kept bin with SN(k_opt_min3)/SN(all) > 1.05 for SN_B (24 bins; the 7 bins
    > 1.10 are a subset);
  * controls: kept bins with gain <= 1.01 ("ordinary"), in occupancy strata 3-5, 6-20, 21-100,
    101-300, 301-1000 and label groups cool dwarf (median log g >= 4), cool giant (< 4), hot (any
    hot_rvs/hot_sp member); in each stratum x group the bins with the LOWEST and HIGHEST label-spread
    index (median over the 4 parameters of within-bin std / reference minimum width), ties by BIN_ID.
Bins larger than 1000 are not used as controls (complete membership would dominate the cost).
Costs scale from the measured ext1000 retrieval (as scripts/propose_binning.py).  Stars already
retrieved in ext1000 are marked; the interrupted phase-1 data are NOT counted as available.

    PYTHONNOUSERSITE=1 python -I scripts/propose_comparison_sample.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from desi_lvm_rsp import binning as B        # noqa: E402
from desi_lvm_rsp import catalog as cat      # noqa: E402
import propose_pilot as pp_                   # noqa: E402

RANK = "SN_B"
STRATA = ((3, 5), (6, 20), (21, 100), (101, 300), (301, 1000))
PCOLS = {"LOG10_TEFF": "FINAL_LOG10_TEFF", "LOGG": "FINAL_LOGG", "FEH": "FINAL_FEH", "ALPHAFE": "FINAL_ALPHAFE"}
OUT = ROOT / "reports/12_comparison_sample"
MANIFEST = ROOT / "data/interim/desi_dr1_bincomp_proposed.parquet"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    man, prov = cat.read_manifest(ROOT / "data/interim/desi_dr1_quality_selected.parquet")
    if prov.get("manifest_sha256_content") != cat.manifest_digest(man):
        raise SystemExit("candidate digest mismatch")
    asg, aprov = cat.read_manifest(ROOT / "data/interim/desi_dr1_bins_proposed.parquet")
    if aprov.get("manifest_sha256_content") != cat.manifest_digest(asg):
        raise SystemExit("assignment digest mismatch")
    flat = np.asarray(asg["BIN_ID"], np.int64)
    kept = np.asarray(asg["BIN_KEPT"], bool)
    in_ext = np.asarray(asg["IN_EXT1000"], bool)
    sn = np.asarray(man[RANK], float)
    reg = np.asarray(man["REGIME"]).astype(str)
    par = {k: np.asarray(man[c], float) for k, c in PCOLS.items()}
    order = np.argsort(flat, kind="stable")
    fs = flat[order]
    ids = np.unique(flat[kept])
    lo, hi = np.searchsorted(fs, ids, "left"), np.searchsorted(fs, ids, "right")

    rows = []
    for b, l, h in zip(ids, lo, hi):
        m = order[l:h]
        s = np.sort(sn[m])[::-1]
        curve = B.sn_of_mean_topk(s)
        k3 = B.k_opt(curve, 3)
        spread = float(np.median([np.std(par[k][m]) / B.MIN_WIDTH[k] for k in PCOLS]))
        hot = bool(np.isin(reg[m], ("hot_rvs", "hot_sp")).any())
        g = float(np.median(par["LOGG"][m]))
        rows.append({"BIN_ID": int(b), "n": int(h - l), "gain_kopt_min3_over_all": float(curve[k3 - 1] / curve[-1]),
                     "k_opt_min3": int(k3), "sn_max": float(s[0]), "sn_min": float(s[-1]),
                     "spread_index": spread, "group": "hot" if hot else ("cool_dwarf" if g >= 4 else "cool_giant"),
                     "n_in_ext1000": int(in_ext[m].sum()),
                     **{f"median_{k}": float(np.median(par[k][m])) for k in PCOLS}})
    R = {r["BIN_ID"]: r for r in rows}
    exc = sorted([r for r in rows if r["gain_kopt_min3_over_all"] > 1.05], key=lambda r: -r["gain_kopt_min3_over_all"])
    for r in exc:
        r["role"] = "exceptional_gt10pct" if r["gain_kopt_min3_over_all"] > 1.10 else "exceptional_5_10pct"
    ctrl = []
    ordinary = [r for r in rows if r["gain_kopt_min3_over_all"] <= 1.01]
    for (u, v) in STRATA:
        for grp in ("cool_dwarf", "cool_giant", "hot"):
            c = sorted([r for r in ordinary if u <= r["n"] <= v and r["group"] == grp],
                       key=lambda r: (r["spread_index"], r["BIN_ID"]))
            if not c:
                continue
            picks = [("control_homogeneous", c[0])]
            if len(c) > 1:
                picks.append(("control_broad", c[-1]))
            for role, r in picks:
                ctrl.append({**r, "role": role, "stratum": f"{u}-{v}"})
    sel_bins = exc + ctrl
    sel_ids = np.array([r["BIN_ID"] for r in sel_bins])
    if np.unique(sel_ids).size != sel_ids.size:
        raise RuntimeError("duplicate bin")
    member = np.isin(flat, sel_ids)
    idx = np.flatnonzero(member)

    # ------------------------------------------------------------------ cost (ext1000-measured scaling)
    rs = json.loads((ROOT / "data/raw/ext1000/retrieval_summary.json").read_text())
    es = json.loads((ROOT / "reports/08_extension_proposal/08_extension_summary.json").read_text())["cost"]["extension_new"]
    over = (rs["reserved_bytes"] - es["row_bytes"]) / rs["n_files"]
    spf, rpf = rs["wall_s"] / rs["n_files"], rs["requests"] / rs["n_files"]

    def cost(sel):
        new = np.flatnonzero(sel & ~in_ext)
        if new.size == 0:
            return {"n_stars": int(sel.sum()), "n_new": 0}
        _, _, est = pp_.retrieval(man, new)
        nf = est["n_distinct_coadd_files"] + est["n_distinct_rvmod_files"] + est["n_distinct_spmod_files"]
        rb = (est["row_range_total_MB"]["coadd_with_resolution"] + est["row_range_total_MB"]["rvmod"]
              + est["row_range_total_MB"]["spmod_all_columns"]) * 1e6
        return {"n_stars": int(sel.sum()), "n_already_retrieved": int((sel & in_ext).sum()), "n_new": int(new.size),
                "n_files": int(nf), "total_GB": round((rb + over * nf) / 1e9, 2), "requests": int(rpf * nf),
                "wall_h": round(spf * nf / 3600, 2)}
    c_all = cost(member)
    c_exc = cost(np.isin(flat, [r["BIN_ID"] for r in exc]))
    c_ctrl = cost(np.isin(flat, [r["BIN_ID"] for r in ctrl]))
    c_small = cost(np.isin(flat, [r["BIN_ID"] for r in exc + [x for x in ctrl if x["n"] <= 300]]))

    # ------------------------------------------------------------------ outputs
    cols = ["BIN_ID", "role", "stratum", "group", "n", "n_in_ext1000", "k_opt_min3", "gain_kopt_min3_over_all",
            "sn_max", "sn_min", "spread_index", *[f"median_{k}" for k in PCOLS]]
    with open(OUT / "12_bins.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in sel_bins:
            w.writerow([r.get(k, "") if not isinstance(r.get(k), float) else round(r[k], 4) for k in cols])
    rank = np.full(flat.size, -1)
    for b in sel_ids:
        m = np.flatnonzero(flat == b)
        o = m[np.lexsort((np.asarray(man["TARGETID"], np.int64)[m], -sn[m]))]
        rank[o] = np.arange(o.size)
    with open(OUT / "12_members.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["STAR_ID", "TARGETID", "BIN_ID", "ROLE", f"RANK_{RANK}", RANK, "IN_EXT1000", "REGIME", *PCOLS])
        role_of = {r["BIN_ID"]: r["role"] for r in sel_bins}
        for i in idx[np.lexsort((rank[idx], flat[idx]))]:
            w.writerow([i + 1, int(man["TARGETID"][i]), int(flat[i]), role_of[int(flat[i])], int(rank[i]),
                        round(float(sn[i]), 3), bool(in_ext[i]), reg[i], *[round(float(par[k][i]), 4) for k in PCOLS]])
    keep = {k: np.asarray(man[k])[idx] for k in pp_.KEEP}
    rel = cat.spectra_relpaths(keep["SURVEY"], keep["PROGRAM"], keep["HEALPIX"])
    role_arr = np.array([{r["BIN_ID"]: r["role"] for r in sel_bins}[int(b)] for b in flat[idx]])
    pm = {"STAR_ID": idx + 1, "BIN_ID": flat[idx], "BIN_ROLE": role_arr, f"BIN_RANK_{RANK}": rank[idx],
          "IN_PILOT": in_ext[idx], "IN_EXT1000": in_ext[idx], **keep,
          "COADD_RELPATH": np.array(rel["coadd"]), "RVMOD_RELPATH": np.array(rel["rvmod"]),
          "SPMOD_RELPATH": np.array(rel["spmod"])}
    mp = {"sample_type": "PROPOSED complete-bin comparison sample (all members vs k_opt_min3; not retrieved)",
          "note": "IN_PILOT = already retrieved in ext1000; interrupted phase-1 data not counted",
          "input_content_digest": prov["manifest_sha256_content"], "assign_digest": aprov["manifest_sha256_content"],
          "rank_by": RANK}
    mp["manifest_sha256_content"] = cat.manifest_digest(pm)
    cat.write_manifest(pm, mp, MANIFEST)
    summ = {"rank_by": RANK, "n_bins": len(sel_bins), "n_exceptional": len(exc),
            "n_exceptional_gt10pct": sum(r["role"] == "exceptional_gt10pct" for r in exc), "n_controls": len(ctrl),
            "controls_by_stratum_group": {f"{r['stratum']}|{r['group']}|{r['role']}": r["BIN_ID"] for r in ctrl},
            "n_members": int(idx.size), "members_by_role": {k: int((role_arr == k).sum()) for k in np.unique(role_arr)},
            "cost": {"all": c_all, "exceptional_only": c_exc, "controls_only": c_ctrl,
                     "without_301_1000_controls": c_small},
            "manifest": {"path": str(MANIFEST.relative_to(ROOT)), "content_digest": mp["manifest_sha256_content"]}}
    (OUT / "12_comparison_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
