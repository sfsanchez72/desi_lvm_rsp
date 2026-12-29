#!/usr/bin/env python3
"""Milestone 2: apply the approved D-01 S/N criterion to the stage-1 candidate manifest.

    PYTHONNOUSERSITE=1 python scripts/apply_sn_selection.py [--config config/project.yaml]
        [--parent data/interim/desi_dr1_sn_candidates.parquet]
        [--out data/interim/desi_dr1_sn_selected.parquet] [--out-dir reports/02_catalog]

Criterion (config ``selection.sn_criterion``)::

    finite(SN_B,SN_R,SN_Z) & max(SN_B,SN_R,SN_Z) > max_threshold & min(SN_B,SN_R,SN_Z) >= min_threshold

A pure filter of the parent manifest (no catalogue re-read; containment is checked from the
parent provenance).  The parent file is only read.  The output is the S/N-selected
intermediate sample: no quality, duplicate, parameter-source, grid-edge or coverage cut.
Deterministic (parent/catalogue order, no random numbers).
"""
import argparse
import collections
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from desi_lvm_rsp import catalog as cat          # noqa: E402
from desi_lvm_rsp import coverage as cov         # noqa: E402
from desi_lvm_rsp import sn_selection as sns     # noqa: E402
import select_catalog as sc                      # noqa: E402


def tails(man, m):
    """Descriptive tail/edge table (same definitions as 02_policy_scenarios.log)."""
    u = m & cov.usable_4d(man, "RVS")
    w0, star = man["RVS_WARN"] == 0, man["RR_SPECTYPE"] == "STAR"
    g, f, a = man["RVS_LOGG"], man["RVS_FEH"], man["RVS_ALPHAFE"]
    near = {"LOGG<=-0.499": g <= -0.499, "LOGG>=6.499": g >= 6.499,
            "FEH<=-3.999": f <= -3.999, "FEH>=0.999": f >= 0.999,
            "ALPHAFE<=-0.399": a <= -0.399, "ALPHAFE>=1.199": a >= 1.199,
            "LOGG<1 (not at edge)": (g < 1) & (g > -0.499),
            "FEH<-3 (not at edge)": (f < -3) & (f > -3.999)}
    return {k: {"rows": int((u & v).sum()), "RVS_WARN_0": int((u & v & w0).sum()),
                "PRIMARY": int((u & v & man["PRIMARY"]).sum()), "STAR": int((u & v & star).sum())}
            for k, v in near.items()}


def summarize(parent, pprov, child, prov, ok, crit):
    fin, mx, mn = sns.sn_extrema(parent["SN_B"], parent["SN_R"], parent["SN_Z"])
    with np.errstate(invalid="ignore"):
        hi, lo_ok = mx > crit.max_threshold, mn >= crit.min_threshold
    arms = np.column_stack([parent[a] for a in sns.ARMS]).astype(float)
    argmax = np.array(sns.ARMS)[np.argmax(np.where(np.isfinite(arms), arms, -np.inf), axis=1)]
    argmin = np.array(sns.ARMS)[np.argmin(np.where(np.isfinite(arms), arms, np.inf), axis=1)]
    out = {"provenance": {k: v for k, v in prov.items() if k != "parent_provenance"},
           "parent_provenance_summary": {k: pprov.get(k) for k in (
               "catalog_path", "catalog_sha256_verified", "rows_scanned", "sn_threshold",
               "sn_comparison", "superset_rule", "manifest_sha256_content", "n_manifest_rows")},
           "counts": {
               "parent_rows": int(len(ok)), "selected_rows": int(ok.sum()),
               "parent_any_arm_nonfinite": int((~fin).sum()),
               "parent_finite_max_le_max_threshold": int((fin & ~hi).sum()),
               "parent_finite_max_gt_but_min_lt_min_threshold": int((fin & hi & ~lo_ok).sum()),
               "selected_arm_of_max": dict(collections.Counter(argmax[ok].tolist())),
               "selected_arm_of_min": dict(collections.Counter(argmin[ok].tolist())),
               "selected_also_PASS_SN_R_gt20": int((ok & parent["PASS_SN_R"]).sum()),
               "selected_also_PASS_SN_MIN_BRZ_gt20": int((ok & parent["PASS_SN_MIN_BRZ"]).sum()),
               "parent_PASS_SN_R_gt20_not_selected": int((~ok & parent["PASS_SN_R"]).sum()),
               "parent_PASS_SN_MIN_BRZ_gt20_not_selected": int((~ok & parent["PASS_SN_MIN_BRZ"]).sum())},
           "selected_sample_counts": sc.sample_counts(child, np.ones(len(child["TARGETID"]), bool)),
           "empty_sample": bool(ok.sum() == 0),
           "selected_sn_percentiles_p0.5_p50_p99.5": {      # None when the sample is empty (M2-F1)
               k: cov.percentiles(child[k], (0.5, 50, 99.5))
               for k in ("SN_B", "SN_R", "SN_Z", "SN_MAX_BRZ", "SN_MIN_BRZ")},
           "selected_coord4d_usable": {s: int(child[f"{s}_COORD4D_USABLE"].sum()) for s in ("RVS", "SP")}}
    sp_ok_p, sp_ok_c = parent["SP_SUCCESS"] == 1, child["SP_SUCCESS"] == 1
    out["coverage"] = {
        "RVS": {"parent_superset": cov.coverage_stats(cov.dims_array(parent, "RVS")),
                "parent_PASS_SN_R_gt20": cov.coverage_stats(cov.dims_array(parent, "RVS", parent["PASS_SN_R"])),
                "selected": cov.coverage_stats(cov.dims_array(child, "RVS"))},
        "SP": {"parent_superset_SP_SUCCESS_1": cov.coverage_stats(cov.dims_array(parent, "SP", sp_ok_p)),
               "selected_SP_SUCCESS_1": cov.coverage_stats(cov.dims_array(child, "SP", sp_ok_c))}}
    # illustrative occupancy (NOT an adopted scale, D-25).  Fixed widths use the recipe of
    # 02_policy_scenarios.log (2 x median RVS error of parent PASS_SN_R>20 & RVS 4-D usable), so
    # cell counts are comparable with the stage-1 scenarios.
    pb = parent["PASS_SN_R"] & cov.usable_4d(parent, "RVS")
    W = [2 * v for v in cov.median_errors(cov.errs_array(parent, "RVS", pb))]
    cu = cov.usable_4d(child, "RVS")
    occ = {"fixed_widths_from_02_policy_scenarios": {
        "widths": W,
        "parent_PASS_SN_R_gt20_RVS_usable": cov.occupancy(cov.dims_array(parent, "RVS", pb), W),
        "selected_RVS_usable": cov.occupancy(cov.dims_array(child, "RVS", cu), W)}}
    for src, valid in (("RVS", cu), ("SP", cov.usable_4d(child, "SP") & sp_ok_c)):
        x, e = cov.dims_array(child, src, valid), cov.errs_array(child, src, valid)
        med = cov.median_errors(e)
        occ[f"{src}_own_median_errors"] = {
            "sample": f"selected & {src} 4-D usable" + (" & SP_SUCCESS==1" if src == "SP" else ""),
            "median_errors": med, **{f"k={k}": cov.occupancy(x, [k * m for m in med]) for k in (1, 2, 4)}}
    out["illustrative_occupancy"] = occ
    out["tails_RVS_usable"] = {"parent_PASS_SN_R_gt20": tails(parent, parent["PASS_SN_R"]),
                               "selected": tails(child, np.ones(len(child["TARGETID"]), bool))}
    out["edge_proximity_selected"] = {
        f"{s}_{p}": cat.edge_proximity(child[f"{s}_{p}"][sp_ok_c if s == "SP" else slice(None)], sc.EDGE_TOL[p])
        for s in ("RVS", "SP") for p in cat.PARAMS}
    return out


def plot_paths(outdir):
    return [os.path.join(outdir, f"02_coverage_sn_selected_{src}.png") for src in ("RVS", "SP")]


def make_plots(parent, child, outdir, crit):
    paths = []
    for src in ("RVS", "SP"):
        pm = parent["SP_SUCCESS"] == 1 if src == "SP" else None
        cm = child["SP_SUCCESS"] == 1 if src == "SP" else None
        tag = " & SP_SUCCESS==1 (display only)" if src == "SP" else ""
        stages = [("parent: any arm S/N > 20" + tag, cov.dims_array(parent, src, pm)),
                  ("parent: SN_R > 20" + tag, cov.dims_array(parent, src, parent["PASS_SN_R"] & (True if pm is None else pm))),
                  (f"D-01: max > {crit.max_threshold:g} & min >= {crit.min_threshold:g}" + tag,
                   cov.dims_array(child, src, cm))]
        p = os.path.join(outdir, f"02_coverage_sn_selected_{src}.png")
        cov.plot_coverage(stages, p, f"DESI DR1 MWS {src} parameters: approved D-01 S/N criterion "
                                     f"(no other cut applied)")
        paths.append(p)
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config" / "project.yaml"))
    ap.add_argument("--parent", help="override outputs.candidate_manifest")
    ap.add_argument("--out", help="override outputs.sn_selected_manifest")
    ap.add_argument("--out-dir", help="override outputs.catalog_diagnostics_dir")
    ap.add_argument("--allow-partial-parent", action="store_true", help="accept a pilot (max_rows) parent")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)
    conf = yaml.safe_load(open(a.config))
    crit = sns.SNCriterion.from_config(conf["selection"])
    outs = conf.get("outputs", {})
    parent_path = a.parent or str(ROOT / outs["candidate_manifest"])
    out_path = a.out or str(ROOT / outs["sn_selected_manifest"])
    outdir = a.out_dir or str(ROOT / outs.get("catalog_diagnostics_dir", "reports/02_catalog"))
    if os.path.abspath(out_path) == os.path.abspath(parent_path):
        ap.error("output path equals parent path; the parent manifest must be preserved")
    os.makedirs(outdir, exist_ok=True)
    parent, pprov = cat.read_manifest(parent_path)
    child, prov, ok = sns.apply(parent, pprov, crit, parent_path=parent_path,
                                allow_partial=a.allow_partial_parent)
    summ = summarize(parent, pprov, child, prov, ok, crit)     # before any output is written
    summ["manifest_path"] = os.path.abspath(out_path)
    cat.write_manifest(child, prov, out_path)
    tag = "pilot" if pprov.get("max_rows") is not None else "full"
    if summ["empty_sample"] or a.no_plots:
        # M2-F1: never leave figures from an earlier run presented as the current result
        summ["plots"] = "not produced (empty sample)" if summ["empty_sample"] else "not produced (--no-plots)"
        for p in cov.remove_stale(plot_paths(outdir)):
            print("removed stale figure", p)
    with open(os.path.join(outdir, f"02_sn_selected_summary_{tag}.json"), "w") as f:
        json.dump(summ, f, indent=1, default=float)
    if summ["empty_sample"]:
        print("EMPTY SELECTION: zero rows pass; summary written with zero counts, no plots")
    elif not a.no_plots:
        for p in make_plots(parent, child, outdir, crit):
            print("figure", p)
    print(f"{crit.expression()}: {prov['n_parent_rows']} parent rows -> {prov['n_selected_rows']} selected")
    print("content digest", prov["manifest_sha256_content"])
    print(json.dumps(summ["counts"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
