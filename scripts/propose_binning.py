#!/usr/bin/env python3
"""D-39 stage 1 on the approved candidate sample (catalogue only, no network).

  A. reference binning (binning.find_bins_fix port; widths log Teff 0.03, log g 0.3, [Fe/H] 0.2,
     [alpha/Fe] 0.15; open outer bins; (min, max]; bins with >= 3 stars kept) and the census of
     stars in dropped (1-2 star) bins;
  B. noise-only S/N model per bin for SN_B, SN_R, SN_MIN_BRZ (unweighted mean of the k best,
     k_opt, inverse-variance comparison);
  C. per-bin cap cost table (members by descending rank S/N, ties by TARGETID), costs scaled from
     the measured ext1000 retrieval;
  --manifest-n N --select top: retrieval manifest of the N best members of every kept bin, plus
     (--include-dropped) every star of the dropped 1-2-star bins;
  --manifest-n N --select rest: the complementary manifest (kept-bin members ranked >= N).
  STAR_ID = candidate-sample row + 1 (stable across manifests).  IN_PILOT marks stars already
  retrieved in ext1000, so retrieve/assemble --skip-in-pilot skip them.

    PYTHONNOUSERSITE=1 python -I scripts/propose_binning.py [--manifest-n N --select top|rest]
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from desi_lvm_rsp import binning as B        # noqa: E402
from desi_lvm_rsp import catalog as cat      # noqa: E402
import propose_pilot as pp_                   # noqa: E402

PARAM_COLS = {"LOG10_TEFF": "FINAL_LOG10_TEFF", "LOGG": "FINAL_LOGG", "FEH": "FINAL_FEH", "ALPHAFE": "FINAL_ALPHAFE"}
SN_COLS = ("SN_B", "SN_R", "SN_MIN_BRZ")
CAPS = (3, 5, 10, 20, None)


def pct(a, q=(0, 10, 50, 90, 100)):
    a = np.asarray(a, float)
    return [round(float(v), 4) for v in np.percentile(a, q)] if a.size else None


def rank_within_bins(flat, sn, tid):
    """Rank (0 = best) of each star inside its bin: descending S/N, ties by TARGETID."""
    order = np.lexsort((tid, -sn, flat))
    rank = np.full(flat.size, -1, np.int64)
    f = flat[order]
    start = np.r_[0, np.flatnonzero(np.diff(f)) + 1]
    pos = np.arange(f.size) - np.repeat(start, np.diff(np.r_[start, f.size]))
    rank[order] = pos
    return rank


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=str(ROOT / "data/interim/desi_dr1_quality_selected.parquet"))
    ap.add_argument("--ext-manifest", default=str(ROOT / "data/interim/desi_dr1_ext1000_proposed.parquet"))
    ap.add_argument("--ext-retrieval", default=str(ROOT / "data/raw/ext1000/retrieval_summary.json"))
    ap.add_argument("--ext-summary", default=str(ROOT / "reports/08_extension_proposal/08_extension_summary.json"))
    ap.add_argument("--out-dir", default=str(ROOT / "reports/11_binning"))
    ap.add_argument("--assign-parquet", default=str(ROOT / "data/interim/desi_dr1_bins_proposed.parquet"))
    ap.add_argument("--rank", default="SN_B", choices=SN_COLS)
    ap.add_argument("--manifest-n", type=int, default=None)
    ap.add_argument("--manifest-parquet", default=None)
    ap.add_argument("--select", choices=("top", "rest"), default="top")
    ap.add_argument("--include-dropped", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    man, prov = cat.read_manifest(a.input)
    if prov.get("manifest_sha256_content") != cat.manifest_digest(man):
        raise SystemExit("input content digest does not match its provenance")
    n = len(man["TARGETID"])
    params = {k: np.asarray(man[c], float) for k, c in PARAM_COLS.items()}
    edges, idx, flat, ids, counts = B.bin_stars(params)
    reg = np.asarray(man["REGIME"]).astype(str)
    tid = np.asarray(man["TARGETID"], np.int64)
    rows = np.asarray(man["MWSALL_ROW"], np.int64)
    em, _ = cat.read_manifest(a.ext_manifest)
    in_ext = np.isin(rows, np.asarray(em["MWSALL_ROW"], np.int64))
    cnt_of = dict(zip(ids.tolist(), counts.tolist()))
    nbin = np.array([cnt_of.get(int(f), 0) for f in flat])
    kept = nbin > B.MIN_N_ST

    # ---------------------------------------------------------------- A: bins and dropped census
    summ = {"input_content_digest": prov["manifest_sha256_content"], "n_candidates": n,
            "widths": B.MIN_WIDTH, "min_points": B.MIN_POINTS, "min_stars_per_bin": B.MIN_N_ST + 1,
            "edges": {k: [float(v) for v in e] for k, e in edges.items()},
            "n_edges": {k: int(e.size) for k, e in edges.items()},
            "n_stars_unbinned": int((flat < 0).sum()),
            "n_occupied_bins": int(ids.size), "n_kept_bins": int((counts > B.MIN_N_ST).sum()),
            "n_stars_in_kept_bins": int(kept.sum()),
            "bin_size_pct_kept_0_10_50_90_100": pct(counts[counts > B.MIN_N_ST]),
            "by_regime": {}}
    for r in ("cool", "hot_rvs", "hot_sp"):
        m = reg == r
        summ["by_regime"][r] = {"n": int(m.sum()), "in_kept_bins": int((m & kept).sum()),
                                "dropped": int((m & ~kept).sum()),
                                "kept_bins_with_regime": int(np.unique(flat[m & kept]).size)}
    drop = ~kept
    summ["dropped"] = {"n": int(drop.sum()), "ext1000_stars_dropped": int((drop & in_ext).sum()),
                       "ext1000_stars_kept": int((~drop & in_ext).sum()),
                       "param_pct_dropped": {k: pct(v[drop]) for k, v in params.items()},
                       "param_pct_kept": {k: pct(v[kept]) for k, v in params.items()}}
    # parameter coverage lost: kept-bin ranges per parameter vs all
    summ["coverage_range"] = {k: {"all": [float(np.min(v)), float(np.max(v))],
                                  "kept": [float(np.min(v[kept])), float(np.max(v[kept]))]} for k, v in params.items()}

    # ---------------------------------------------------------------- B: S/N per bin
    kept_ids = ids[counts > B.MIN_N_ST]
    order = np.argsort(flat, kind="stable")
    fs = flat[order]
    lo = np.searchsorted(fs, kept_ids, "left"); hi = np.searchsorted(fs, kept_ids, "right")
    sn_report, kopt_by, kopt3_by = {}, {}, {}
    Q = (0, 10, 50, 90, 99, 100)
    for col in SN_COLS:
        sn = np.asarray(man[col], float)
        if not np.all(np.isfinite(sn[kept]) & (sn[kept] > 0)):
            raise SystemExit(f"{col}: non-finite or non-positive S/N in kept bins")
        M = [B.bin_sn_metrics(sn[order[l:h]]) for l, h in zip(lo, hi)]
        g = lambda key: np.array([m[key] for m in M], float)   # noqa: E731
        nn, kk, k3 = g("n"), g("k_opt"), g("k_opt_min3")
        kopt_by[col] = kk.astype(int)
        kopt3_by[col] = k3.astype(int)
        r_kopt = g("sn_kopt") / g("sn_all")            # paired per-bin ratios (review BIN-R4)
        r_k3 = g("sn_kopt_min3") / g("sn_all")
        clip = np.maximum(kk, 3).astype(int)            # the superseded clipped rule (BIN-R1)
        sn_clip = np.array([B.sn_of_mean_topk(np.sort(sn[order[l:h]])[::-1])[c - 1] for l, h, c in zip(lo, hi, clip)])
        sn_report[col] = {
            "per_bin_paired_ratios": {
                "sn_kopt_over_sn_all_pct_0_10_50_90_99_100": pct(r_kopt, Q),
                "n_bins_kopt_gain_over_all_gt_5pct": int((r_kopt > 1.05).sum()),
                "n_bins_kopt_gain_over_all_gt_10pct": int((r_kopt > 1.10).sum()),
                "sn_kopt_min3_over_sn_all_pct_0_10_50_90_99_100": pct(r_k3, Q),
                "n_bins_kopt_min3_gain_over_all_gt_5pct": int((r_k3 > 1.05).sum()),
                "n_bins_kopt_min3_gain_over_all_gt_10pct": int((r_k3 > 1.10).sum()),
                "sn_all_over_sn_max_pct_0_10_50_90_99_100": pct(g("sn_all") / g("sn_max"), Q),
                "n_bins_k_opt_min3_ne_clipped_rule": int((k3 != clip).sum()),
                "max_gain_constrained_over_clipped": float(np.max(g("sn_kopt_min3") / sn_clip)),
                "bins_k_opt_min3_ne_clipped": [{"BIN_ID": int(kept_ids[j]), "n": int(nn[j]), "clipped": int(clip[j]),
                                                "k_opt_min3": int(k3[j]), "gain": round(float(g("sn_kopt_min3")[j] / sn_clip[j]), 4)}
                                               for j in np.flatnonzero(k3 != clip)]},
            "frac_bins_mean_all_below_best_single": float(np.mean(g("sn_all") < g("sn_max"))),
            "frac_bins_kopt_lt_n": float(np.mean(kk < nn)),
            "frac_bins_kopt_eq_1": float(np.mean(kk == 1)),
            "k_opt_min3_pct": pct(k3), "frac_bins_kopt_min3_lt_n": float(np.mean(k3 < nn)),
            "k_opt_pct": pct(kk), "k_opt_over_n_pct": pct(kk / nn),
            "gain_sn_all_over_max_pct": pct(g("sn_all") / g("sn_max")),
            "gain_sn_kopt_over_max_pct": pct(g("sn_kopt") / g("sn_max")),
            "gain_sn_weighted_over_max_pct": pct(g("sn_weighted") / g("sn_max")),
            "sn_max_pct": pct(g("sn_max")), "star_sn_pct": pct(sn[kept]),
            "by_bin_size": {}}
        for lab, (u, v) in {"3-5": (3, 5), "6-20": (6, 20), "21-100": (21, 100), ">100": (101, 10 ** 9)}.items():
            s = (nn >= u) & (nn <= v)
            if s.any():
                sn_report[col]["by_bin_size"][lab] = {
                    "n_bins": int(s.sum()), "frac_mean_all_below_best": float(np.mean((g("sn_all") < g("sn_max"))[s])),
                    "median_k_opt": float(np.median(kk[s])), "median_gain_kopt": float(np.median((g("sn_kopt") / g("sn_max"))[s])),
                    "median_gain_all": float(np.median((g("sn_all") / g("sn_max"))[s]))}
    summ["sn_model"] = {"assumption": "noise-only: sigma_i proportional to 1/SN_i, independent, identical spectra in a bin",
                        "metrics": sn_report}

    # ---------------------------------------------------------------- C: cap cost table
    rs = json.loads(Path(a.ext_retrieval).read_text())
    es = json.loads(Path(a.ext_summary).read_text())["cost"]["extension_new"]
    n_f = rs["n_files"]
    over_per_file = (rs["reserved_bytes"] - es["row_bytes"]) / n_f
    s_per_file, req_per_file = rs["wall_s"] / n_f, rs["requests"] / n_f
    rank_sn = np.asarray(man[a.rank], float)
    rank = rank_within_bins(np.where(kept, flat, -1), rank_sn, tid)
    kopt_star = np.zeros(n, np.int64)
    kpos = {int(i): int(k) for i, k in zip(kept_ids, kopt_by[a.rank])}
    kopt_star[kept] = [kpos[int(f)] for f in flat[kept]]       # unrestricted (descriptive; manifest column)
    kopt3_star = np.zeros(n, np.int64)
    kpos3 = {int(i): int(k) for i, k in zip(kept_ids, kopt3_by[a.rank])}
    kopt3_star[kept] = [kpos3[int(f)] for f in flat[kept]]
    cost = {"measured_ext1000": {"n_files": n_f, "reserved_bytes": rs["reserved_bytes"], "row_bytes_estimate": es["row_bytes"],
                                 "overhead_bytes_per_file": over_per_file, "wall_s_per_file": s_per_file,
                                 "requests_per_file": req_per_file},
            "rank_by": a.rank, "policies": {}}

    def policy_cost(sel):
        new = np.flatnonzero(sel & ~in_ext)
        if new.size and np.any(np.diff(np.flatnonzero(sel)) <= 0):
            raise RuntimeError("selection order")
        if new.size == 0:
            return {"n_stars": int(sel.sum()), "n_new": 0}
        _, _, est = pp_.retrieval(man, new)
        nf = est["n_distinct_coadd_files"] + est["n_distinct_rvmod_files"] + est["n_distinct_spmod_files"]
        rb = (est["row_range_total_MB"]["coadd_with_resolution"] + est["row_range_total_MB"]["rvmod"]
              + est["row_range_total_MB"]["spmod_all_columns"]) * 1e6
        tot = rb + over_per_file * nf
        return {"n_stars": int(sel.sum()), "n_already_retrieved": int((sel & in_ext).sum()), "n_new": int(new.size),
                "n_files": int(nf), "row_GB": round(rb / 1e9, 3), "total_GB": round(tot / 1e9, 2),
                "requests": int(req_per_file * nf), "wall_h": round(s_per_file * nf / 3600, 1),
                "assembled_npz_GB_est": round(new.size * 1.3e9 / 1002 / 1e9, 1)}
    for N in CAPS:
        sel = kept & ((rank < N) if N else True)
        cost["policies"][f"N={N if N else 'all'}"] = policy_cost(sel)
    sel = kept & (rank < kopt3_star)                  # constrained optimum over k = 3..n (BIN-R1)
    cost["policies"]["k_opt_min3"] = policy_cost(sel)
    summ["cost"] = cost

    # ---------------------------------------------------------------- outputs
    with open(out / "11_bins.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["BIN_ID", *[f"I_{k}" for k in PARAM_COLS], "N", "N_EXT1000", *[f"KOPT_{c}" for c in SN_COLS], *[f"KOPT_MIN3_{c}" for c in SN_COLS],
                    *[f"MEDIAN_{k}" for k in PARAM_COLS]])
        for j, (bid, l, h) in enumerate(zip(kept_ids, lo, hi)):
            mem = order[l:h]
            w.writerow([int(bid), *idx[mem[0]].tolist(), int(h - l), int(in_ext[mem].sum()),
                        *[int(kopt_by[c][j]) for c in SN_COLS], *[int(kopt3_by[c][j]) for c in SN_COLS],
                        *[round(float(np.median(params[k][mem])), 4) for k in PARAM_COLS]])
    assign = {"MWSALL_ROW": rows, "TARGETID": tid, "BIN_ID": flat, "BIN_N": nbin, "BIN_KEPT": kept,
              f"BIN_RANK_{a.rank}": rank, "IN_EXT1000": in_ext,
              **{f"BIN_I_{k}": idx[:, i] for i, k in enumerate(PARAM_COLS)}}
    aprov = {"sample_type": "PROPOSED D-39 stage-1 bin assignment (catalogue only)",
             "input_content_digest": prov["manifest_sha256_content"], "widths": B.MIN_WIDTH, "rank_by": a.rank}
    aprov["manifest_sha256_content"] = cat.manifest_digest(assign)
    cat.write_manifest(assign, aprov, a.assign_parquet)
    summ["assign_parquet"] = {"path": os.path.relpath(a.assign_parquet, ROOT), "content_digest": aprov["manifest_sha256_content"]}

    if a.manifest_n:
        if a.select == "top":
            m = kept & (rank < a.manifest_n)
            if a.include_dropped:
                m |= ~kept
        else:
            m = kept & (rank >= a.manifest_n)
        sel = np.flatnonzero(m)
        keep = {k: np.asarray(man[k])[sel] for k in pp_.KEEP}
        rel = cat.spectra_relpaths(keep["SURVEY"], keep["PROGRAM"], keep["HEALPIX"])
        pm = {"STAR_ID": sel + 1, "BIN_ID": flat[sel], "BIN_N": nbin[sel], "BIN_KEPT": kept[sel],
              f"BIN_RANK_{a.rank}": rank[sel], "BIN_KOPT_RANK_SN": kopt_star[sel],   # unrestricted k_opt, descriptive only
              "IN_PILOT": in_ext[sel], "IN_EXT1000": in_ext[sel], **keep,
              "SN_MIN_BRZ": np.asarray(man["SN_MIN_BRZ"], float)[sel],
              "COADD_RELPATH": np.array(rel["coadd"]), "RVMOD_RELPATH": np.array(rel["rvmod"]),
              "SPMOD_RELPATH": np.array(rel["spmod"])}
        what = (f"{a.manifest_n} best ({a.rank}) members of every kept bin"
                + (" plus all stars of dropped bins" if a.include_dropped else "")) if a.select == "top" \
            else f"kept-bin members ranked >= {a.manifest_n} ({a.rank})"
        mp = {"sample_type": f"D-39 stage-1 retrieval manifest: {what}", "select": a.select,
              "include_dropped": bool(a.include_dropped),
              "note": "IN_PILOT = already retrieved in ext1000 (retrieve/assemble --skip-in-pilot skip these rows)",
              "input_content_digest": prov["manifest_sha256_content"], "assign_digest": aprov["manifest_sha256_content"],
              "n_per_bin": a.manifest_n, "rank_by": a.rank}
        mp["manifest_sha256_content"] = cat.manifest_digest(pm)
        path = a.manifest_parquet or str(ROOT / f"data/interim/desi_dr1_bins_{a.select}{a.manifest_n}_{a.rank}.parquet")
        cat.write_manifest(pm, mp, path)
        summ["manifest"] = {"path": os.path.relpath(path, ROOT), "content_digest": mp["manifest_sha256_content"],
                            "n_stars": int(sel.size), "n_new": int((~in_ext[sel]).sum()), "cost": policy_cost(m)}
    (out / "11_binning_summary.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps({k: summ[k] for k in summ if k not in ("edges", "sn_model")}, indent=1, default=float))
    print(json.dumps(summ["sn_model"]["metrics"][a.rank], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
