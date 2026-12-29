#!/usr/bin/env python3
"""PROPOSAL (not adopted, nothing retrieved): ~1 000-star extension of the 100-star pilot.

Purpose (docs/PILOT_PROPOSAL.md; review recommendation 5): an operational cost/coverage test,
not a production sample.  Same method as the approved pilot (pilot.select_pilot), larger budget:
  cool farthest-point (4-D) 700, hot_rvs farthest-point (Teff, log g) 100, hot_sp 100 (the whole
  pool), common densest-cell picks 100; plus any pilot star the larger run does not reproduce, so
  the extension contains all 100 pilot stars (their spectra are already retrieved).
The greedy farthest-point sequences are deterministic, so the first 70/10/10 picks equal the pilot.

Cost estimate: row bytes from the verified FITS formats (propose_pilot.ROW_BYTES) and the per-file
overhead (headers, layout, FIBERMAP lookups) and per-file wall time measured in the pilot retrieval
(reports/04_pilot_retrieval/retrieval_summary.json).  The pilot's 100 stars are excluded from the
new transfer.

    PYTHONNOUSERSITE=1 python scripts/propose_extension.py
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from desi_lvm_rsp import catalog as cat     # noqa: E402
from desi_lvm_rsp import pilot as pl        # noqa: E402
import propose_pilot as pp_                  # noqa: E402

CFG = pl.PilotConfig(n_cool=700, n_hot_rvs=100, n_hot_sp=100, n_common=100)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=str(ROOT / "data/interim/desi_dr1_quality_selected.parquet"))
    ap.add_argument("--pilot", default=str(ROOT / "data/interim/desi_dr1_pilot_proposed.parquet"))
    ap.add_argument("--out-dir", default=str(ROOT / "reports/08_extension_proposal"))
    ap.add_argument("--manifest-parquet", default=str(ROOT / "data/interim/desi_dr1_ext1000_proposed.parquet"))
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    man, prov = cat.read_manifest(a.input)
    if prov.get("manifest_sha256_content") != cat.manifest_digest(man):
        raise SystemExit("input content digest does not match its provenance")
    pman, _ = cat.read_manifest(a.pilot)
    rows = np.asarray(man["MWSALL_ROW"], np.int64)
    pos = {r: i for i, r in enumerate(rows)}
    pilot_idx = np.array([pos[r] for r in np.asarray(pman["MWSALL_ROW"], np.int64)])
    pilot_role = np.asarray(pman["PILOT_ROLE"]).astype(str)

    sel = pl.select_pilot(man, CFG)
    idx, role = sel["idx"].tolist(), sel["role"].tolist()
    order, radius = sel["order"].tolist(), sel["radius"].tolist()
    missing = [k for k, i in enumerate(pilot_idx) if i not in set(idx)]
    for k in missing:                                   # keep every pilot star
        idx.append(int(pilot_idx[k])); role.append(pilot_role[k]); order.append(-1); radius.append(np.nan)
    idx = np.array(idx); role = np.array(role)
    if np.unique(idx).size != idx.size:
        raise RuntimeError("duplicate star")
    sel2 = {**sel, "idx": idx, "role": role}
    cov, _ = pp_.coverage(man, sel2, CFG)
    # pilot coverage on the same metric, for comparison
    psel = {**sel, "idx": pilot_idx, "role": pilot_role}
    pcov, _ = pp_.coverage(man, psel, CFG)

    in_pilot = np.isin(idx, pilot_idx)
    new = idx[~in_pilot]
    rel, files, est = pp_.retrieval(man, new)
    reg = np.asarray(man["REGIME"]).astype(str)
    # measured pilot retrieval costs
    rs = json.loads((ROOT / "reports/04_pilot_retrieval/retrieval_summary.json").read_text())
    whole = sum(v["bytes"] for v in rs["whole_files"].values()) + sum(v["bytes"] for v in rs["checksum_lists"].values())
    prel, pfiles, pest = pp_.retrieval(man, pilot_idx)
    p_rows = (pest["row_range_total_MB"]["coadd_with_resolution"] + pest["row_range_total_MB"]["rvmod"]
              + pest["row_range_total_MB"]["spmod_all_columns"]) * 1e6
    n_pf = rs["n_files"]
    over_per_file = (rs["reserved_bytes"] - whole - p_rows) / n_pf
    s_per_file = rs["wall_s"] / n_pf
    req_per_file = rs["requests"] / n_pf
    n_new_files = est["n_distinct_coadd_files"] + est["n_distinct_rvmod_files"] + est["n_distinct_spmod_files"]
    new_rows = (est["row_range_total_MB"]["coadd_with_resolution"] + est["row_range_total_MB"]["rvmod"]
                + est["row_range_total_MB"]["spmod_all_columns"]) * 1e6
    cost = {"pilot_measured": {"reserved_bytes": rs["reserved_bytes"], "validation_whole_files_bytes": whole,
                               "row_bytes_estimate": p_rows, "n_files": n_pf,
                               "overhead_bytes_per_file": over_per_file, "wall_s_per_file": s_per_file,
                               "requests_per_file": req_per_file},
            "extension_new": {"n_new_stars": int(new.size), "n_files": n_new_files, **{k: est[k] for k in (
                "n_distinct_coadd_files", "n_distinct_rvmod_files", "n_distinct_spmod_files")},
                "row_bytes": new_rows, "overhead_bytes": over_per_file * n_new_files,
                "total_bytes_estimate": new_rows + over_per_file * n_new_files,
                "requests_estimate": req_per_file * n_new_files, "wall_h_estimate": s_per_file * n_new_files / 3600,
                "note": "SPMOD rows are counted for every star, as in the pilot (all three products per star)"}}
    keep = {k: np.asarray(man[k])[idx] for k in pp_.KEEP}
    rel_all = cat.spectra_relpaths(keep["SURVEY"], keep["PROGRAM"], keep["HEALPIX"])
    pm = {"EXT_ID": np.arange(1, idx.size + 1), "EXT_ROLE": role, "EXT_ORDER": np.array(order),
          "EXT_SELECTION_RADIUS": np.array(radius, float), "IN_PILOT": in_pilot,
          "ABUNDANCES_USED_FOR_COVERAGE": keep["REGIME"] == "cool", **keep,
          "COADD_RELPATH": np.array(rel_all["coadd"]), "RVMOD_RELPATH": np.array(rel_all["rvmod"]),
          "SPMOD_RELPATH": np.array(rel_all["spmod"])}
    pprov = {"sample_type": "PROPOSED ~1000-star extension manifest (cost/coverage test; not adopted, no spectra retrieved)",
             "config": CFG.__dict__ if hasattr(CFG, "__dict__") else str(CFG), "pilot_stars_added_back": len(missing),
             "input_path": os.path.abspath(a.input), "input_content_digest": prov["manifest_sha256_content"],
             "pilot_manifest": os.path.abspath(a.pilot), "pilot_content_digest": cat.manifest_digest(pman)}
    pprov["manifest_sha256_content"] = cat.manifest_digest(pm)
    cat.write_manifest(pm, pprov, a.manifest_parquet)
    import csv
    with open(os.path.join(a.out_dir, "08_extension_manifest_proposed.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(pm))
        for i in range(idx.size):
            w.writerow([pm[k][i] for k in pm])
    summ = {"provenance": pprov, "n_total": int(idx.size), "n_in_pilot": int(in_pilot.sum()),
            "by_role": {r: int((role == r).sum()) for r in np.unique(role)},
            "by_regime": {r: int((keep["REGIME"] == r).sum()) for r in ("cool", "hot_rvs", "hot_sp")},
            "pool_sizes": {r: int((reg == r).sum()) for r in ("cool", "hot_rvs", "hot_sp")},
            "cool_covering_radius_vs_budget": {str(k): float(sel["parts"]["cool_fps"]["curve"][k - 1])
                                                for k in (70, 100, 300, 700, 1000, 3000)},
            "coverage_extension": cov, "coverage_pilot_same_metric": pcov, "cost": cost}
    with open(os.path.join(a.out_dir, "08_extension_summary.json"), "w") as f:
        json.dump(summ, f, indent=1, default=float)
    print(json.dumps({k: summ[k] for k in ("n_total", "n_in_pilot", "by_role", "by_regime", "pool_sizes",
                                           "cool_covering_radius_vs_budget", "cost")}, indent=1, default=float))
    print("digest", pprov["manifest_sha256_content"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
