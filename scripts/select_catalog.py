#!/usr/bin/env python3
"""Milestone 2 CLI: S/N candidate manifest + coverage diagnostics from the DESI DR1 MWS VAC.

    PYTHONNOUSERSITE=1 python scripts/select_catalog.py --config config/project.yaml \
        --catalog /path/to/mwsall-pix-iron.fits [--max-rows 500000]   # pilot

Applies only the approved S/N threshold (as a superset over the candidate S/N definitions,
D-01 open).  Quality flags, de-duplication, parameter source and coverage subsampling are
recorded/quantified, not applied (D-02..D-05, D-18 open).  Deterministic: no random numbers.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from desi_lvm_rsp import catalog as cat      # noqa: E402
from desi_lvm_rsp import coverage as cov     # noqa: E402

VALID_MASK = cat.VALUE_ERROR_FLAGS_MASK   # bits 0-7: non-finite value or invalid error
EDGE_TOL = {"TEFF": (1e-3, 1.0, 10.0), "LOGG": (1e-6, 1e-3, 1e-2),
            "FEH": (1e-6, 1e-3, 1e-2), "ALPHAFE": (1e-6, 1e-3, 1e-2)}   # illustrative, D-05


def sample_counts(man, m):
    """Descriptive counts of the rows selected by boolean mask ``m`` (nothing is filtered)."""
    rvs_valid = (man["RVS_PARAM_FLAGS"] & VALID_MASK) == 0      # finite raw values + errors
    sp_valid = ((man["SP_PARAM_FLAGS"] & VALID_MASK) == 0)
    rvs_4d = cov.usable_4d(man, "RVS")    # additionally log10 Teff defined (M2-R2)
    sp_4d = cov.usable_4d(man, "SP")
    sp_ok = man["SP_SUCCESS"] == 1
    files = np.char.add(np.char.add(man["SURVEY"].astype(str), "/"),
                        np.char.add(np.char.add(man["PROGRAM"].astype(str), "/"), man["HEALPIX"].astype(str)))
    real = m & man["PRIMARY"] & man["GAIA_SOURCE_ID_VALID"]
    return {
        "rows": int(m.sum()),
        "unique_TARGETID": int(np.unique(man["TARGETID"][m]).size),
        "PRIMARY": int((m & man["PRIMARY"]).sum()),
        "tutorial_example_flags": int((m & man["TUTORIAL_EXAMPLE_FLAGS"]).sum()),
        "RVS_params_and_errors_valid": int((m & rvs_valid).sum()),
        "RVS_4D_coordinates_usable": int((m & rvs_4d).sum()),
        "RVS_valid_raw_but_log10_teff_undefined": int((m & rvs_valid & ~rvs_4d).sum()),
        "RVS_SUCCESS": int((m & man["RVS_SUCCESS"]).sum()),
        "RVS_WARN_0": int((m & (man["RVS_WARN"] == 0)).sum()),
        "RR_SPECTYPE_STAR": int((m & (man["RR_SPECTYPE"] == "STAR")).sum()),
        "SP_SUCCESS_1": int((m & sp_ok).sum()),
        "SP_SUCCESS_1_and_valid": int((m & sp_ok & sp_valid).sum()),
        "SP_SUCCESS_1_and_4D_usable": int((m & sp_ok & sp_4d).sum()),
        "SP_SUCCESS_1_FEH_le_-9.999_sentinel": int((m & sp_ok & (man["SP_FEH"] <= -9.999)).sum()),
        "SP_SUCCESS_1_LOGG_gt_6": int((m & sp_ok & (man["SP_LOGG"] > 6)).sum()),
        "PRIMARY_without_valid_gaia_source_id": int((m & man["PRIMARY"] & ~man["GAIA_SOURCE_ID_VALID"]).sum()),
        "PRIMARY_real_source_id_unique": int(np.unique(man["GAIA_SOURCE_ID"][real]).size),
        "PRIMARY_real_source_id_rows": int(real.sum()),
        "distinct_coadd_files": int(np.unique(files[m]).size),
    }


def summarize(man, fp, prov):
    n = len(man["TARGETID"])
    rvs_4d = cov.usable_4d(man, "RVS")    # additionally log10 Teff defined (M2-R2)
    sp_4d = cov.usable_4d(man, "SP")
    sp_ok = man["SP_SUCCESS"] == 1
    out = {"provenance": prov, "n_manifest_rows": n, "by_sn_definition": {}}
    for d in cat.SN_DEFINITIONS:
        out["by_sn_definition"][d] = sample_counts(man, man[f"PASS_{d}"])
    # per-bit validity counts in the superset (each bit counted independently)
    bits = {}
    for src in ("RVS", "SP"):
        f = man[f"{src}_PARAM_FLAGS"]
        for i, p in enumerate(cat.PARAMS):
            bits[f"{src}_{p}_nonfinite"] = int(((f >> (cat.FLAG_NONFINITE + i)) & 1).sum())
            bits[f"{src}_{p}_bad_error"] = int(((f >> (cat.FLAG_BADERR + i)) & 1).sum())
        bits[f"{src}_LOG10_TEFF_undefined"] = int((~np.isfinite(man[f"{src}_LOG10_TEFF"])).sum())
        bits[f"{src}_valid_raw_but_log10_teff_undefined"] = int(
            (((f & VALID_MASK) == 0) & ~cov.usable_4d(man, src)).sum())
    out["param_flag_counts_superset"] = bits
    out["rvs_success_equals_rvs_warn_0"] = bool(np.all(man["RVS_SUCCESS"] == (man["RVS_WARN"] == 0)))
    # edge proximity (D-05 evidence): PASS_SN_R rows; SP restricted to SP_SUCCESS==1
    edge = {}
    for src in ("RVS", "SP"):
        sel = man["PASS_SN_R"] & (sp_ok if src == "SP" else True)
        for p in cat.PARAMS:
            edge[f"{src}_{p}"] = cat.edge_proximity(man[f"{src}_{p}"][sel], EDGE_TOL[p])
    out["edge_proximity_PASS_SN_R"] = edge
    # coverage statistics
    cv = {}
    for src in ("RVS", "SP"):
        cv[src] = {"all_catalogue_rows": cov.coverage_stats(fp["all_coords"][src].astype(float))}
        for d in cat.SN_DEFINITIONS:
            cv[src][f"PASS_{d}"] = cov.coverage_stats(cov.dims_array(man, src, man[f"PASS_{d}"]))
    out["coverage"] = cv
    # illustrative occupancy (NOT an adopted scale): widths = k x median uncertainty
    occ = {}
    for src, valid in (("RVS", rvs_4d), ("SP", sp_4d & sp_ok)):
        base = man["PASS_SN_R"] & valid
        x, e = cov.dims_array(man, src, base), cov.errs_array(man, src, base)
        med = cov.median_errors(e)
        occ[src] = {"sample": f"PASS_SN_R & {src} 4-D usable" + (" & SP_SUCCESS==1" if src == "SP" else ""),
                    "median_errors": med,
                    **{f"k={k}": cov.occupancy(x, [k * m for m in med]) for k in (1, 2, 4)}}
    out["illustrative_occupancy"] = occ
    return out


def make_plots(man, fp, outdir, thr):
    paths = []
    for src in ("RVS", "SP"):
        extra = man["SP_SUCCESS"] == 1 if src == "SP" else np.ones(len(man["TARGETID"]), bool)
        stages = [("all catalogue rows", fp["all_coords"][src].astype(float)),
                  (f"any S/N > {thr:g} (superset)", cov.dims_array(man, src)),
                  (f"SN_MIN_BRZ > {thr:g}", cov.dims_array(man, src, man["PASS_SN_MIN_BRZ"])),
                  (f"SN_R > {thr:g}" + (" & SP_SUCCESS==1" if src == "SP" else ""),
                   cov.dims_array(man, src, man["PASS_SN_R"] & extra))]
        p = os.path.join(outdir, f"02_coverage_{src}.png")
        cov.plot_coverage(stages, p, f"DESI DR1 MWS {src} parameters: coverage before/after the S/N "
                                     f"threshold (no other cut applied)")
        paths.append(p)
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config" / "project.yaml"))
    ap.add_argument("--catalog", help="override config catalog_path")
    ap.add_argument("--out-manifest", help="override outputs.candidate_manifest")
    ap.add_argument("--out-dir", help="override outputs.catalog_diagnostics_dir")
    ap.add_argument("--max-rows", type=int, help="pilot: scan only the first N catalogue rows")
    ap.add_argument("--chunk-rows", type=int)
    ap.add_argument("--verify-sha256", help="expected catalogue sha256 (computed and checked)")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)
    conf = yaml.safe_load(open(a.config))
    sel = conf["selection"]
    path = a.catalog or conf["catalog_path"]
    if not os.path.isabs(path) and not a.catalog:
        path = str(ROOT / path)
    if not os.path.exists(path):
        ap.error(f"catalogue not found: {path} (config catalog_path is open decision D-22; use --catalog)")
    outs = conf.get("outputs", {})
    man_path = a.out_manifest or str(ROOT / outs.get("candidate_manifest", "data/interim/candidates.parquet"))
    outdir = a.out_dir or str(ROOT / outs.get("catalog_diagnostics_dir", "reports/02_catalog"))
    os.makedirs(outdir, exist_ok=True)
    cfg = cat.ScanConfig(catalog_path=path, sn_threshold=float(sel["sn_threshold"]),
                         sn_comparison=sel.get("sn_comparison", ">"),
                         chunk_rows=a.chunk_rows or int(conf.get("catalog_scan", {}).get("chunk_rows", 500_000)),
                         max_rows=a.max_rows, verify_sha256=a.verify_sha256)
    man, prov, fp = cat.scan(cfg)
    prov["manifest_sha256_content"] = cat.manifest_digest(man)
    cat.write_manifest(man, prov, man_path)
    summ = summarize(man, fp, prov)
    summ["manifest_path"] = os.path.abspath(man_path)
    tag = "pilot" if a.max_rows else "full"
    with open(os.path.join(outdir, f"02_catalog_summary_{tag}.json"), "w") as f:
        json.dump(summ, f, indent=1, default=float)
    if not a.no_plots:
        for p in make_plots(man, fp, outdir, cfg.sn_threshold):
            print("figure", p)
    print(json.dumps(summ["by_sn_definition"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
