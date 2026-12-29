#!/usr/bin/env python3
"""Milestone 2: apply the user-approved quality / Gaia / SP-RVS-consistency selection to the D-01
S/N-selected intermediate sample.

    PYTHONNOUSERSITE=1 python scripts/apply_quality_selection.py --catalog /path/mwsall-pix-iron.fits \
        [--verify-sha256 <sha>] [--config config/project.yaml] [--input ...] [--out ...] \
        [--flags-out ...] [--out-dir reports/02_catalog] [--no-plots]

Requirements (config ``selection``; docs/DECISIONS.md D-02, D-03, D-04, D-26, D-27):
RVS_WARN==0, RR_SPECTYPE=='STAR', PRIMARY, Gaia DISTANCE_GSPPHOT finite >0 and AG_GSPPHOT
finite >=0, and |SP-RVS| <= 3 sqrt(eSP^2+eRVS^2) for LOGG, FEH, ALPHAFE and (only where RVS
TEFF < 10 000 K) linear TEFF.  The catalogue is read only for the GAIA fields (and FIBERMAP
EBV for the row-association check).  Input files are only read.  Deterministic.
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
sys.path.insert(0, str(ROOT / "scripts"))

from desi_lvm_rsp import catalog as cat               # noqa: E402
from desi_lvm_rsp import coverage as cov              # noqa: E402
from desi_lvm_rsp import quality_selection as qs      # noqa: E402
import apply_sn_selection as asn                      # noqa: E402
import select_catalog as sc                           # noqa: E402


def _pct(v):
    return cov.percentiles(v, (0.5, 16, 50, 84, 99.5))


def summarize(sn, flags, child, prov, cnt, qc):
    n = len(flags["SELECTED"])
    final = flags["SELECTED"]
    names = prov["requirements_in_order"]
    pm = {k: flags[f"PASS_{i:02d}"] for i, k in enumerate(names)}
    flag_stage, gaia_stage = np.ones(n, bool), np.ones(n, bool)
    for k in names:
        if k.startswith(("RVS_WARN", "RR_SPECTYPE", "PRIMARY")):
            flag_stage &= pm[k]
        elif k.startswith(("DISTANCE_GSPPHOT", "AG_GSPPHOT")):
            gaia_stage &= pm[k]
    gaia_stage &= flag_stage
    empty = int(final.sum()) == 0
    out = {"provenance": {k: v for k, v in prov.items() if k not in ("input_provenance", "counts")},
           "empty_sample": empty, "counts": cnt,
           "stages": {"input_D01": n,
                      "after_RVS_WARN_or_SP_SUCCESS_hot_sp__STAR__PRIMARY": int(flag_stage.sum()),
                      "after_Gaia_distance_AG_cool_only": int(gaia_stage.sum()), "final": int(final.sum())},
           "duplicates": {"input_D01": qs.duplicate_report(sn, np.ones(n, bool)),
                          "final": qs.duplicate_report(sn, final)},
           "teff_test": {"final_rows_with_teff_test_applied": int((flags["TEFF_SP_TEST_APPLIED"] & final).sum()),
                         "final_rows_exempt_by_hot_regime": int((~flags["TEFF_SP_TEST_APPLIED"] & final).sum()),
                         "final_rows_rvs_teff_ge_10000K": int((final & (np.asarray(sn["RVS_TEFF"], float) >= 10000)).sum()),
                         "final_rows_hot_by_sp_only": int((final & (flags["HOT_BY"] == "SP")).sum()),
                         "input_rows_rvs_teff_ge_10000K": int((np.asarray(sn["RVS_TEFF"], float) >= 10000).sum()),
                         "input_rows_rvs_teff_nonfinite": int((~np.isfinite(np.asarray(sn["RVS_TEFF"], float))).sum())},
           "final_sample_counts": sc.sample_counts(child, np.ones(int(final.sum()), bool)),
           "final_SP_SUCCESS_values (descriptive, not a cut)": {
               str(k): int(v) for k, v in zip(*np.unique(child["SP_SUCCESS"], return_counts=True))},
           "sp_rvs_z_percentiles_0.5_16_50_84_99.5": {
               p: {"input_testable": _pct(flags[f"SP_RVS_Z_{p}"]), "final": _pct(child[f"SP_RVS_Z_{p}"])}
               for p in qs.CONSISTENCY_PARAMS},
           "gaia_final_percentiles_0.5_16_50_84_99.5": {
               c: _pct(child[f"GAIA_{c}"]) for c in ("DISTANCE_GSPPHOT", "AG_GSPPHOT")},
           "gaia_final_AG_eq_0": int((child["GAIA_AG_GSPPHOT"] == 0).sum())}
    stages = {"input_D01": np.ones(n, bool), "after_flags": flag_stage, "after_gaia": gaia_stage,
              "final": final}
    # coverage in FINAL-parameter space (RVS; SP TEFF/LOGG for hot_sp rows), D-28
    fa = qs.final_parameters(sn, flags["REGIME"], qc)
    out["coverage_FINAL"] = {k: cov.coverage_stats(cov.dims_array(fa, "FINAL", v)) for k, v in stages.items()}
    base = cov.usable_4d(fa, "FINAL") & (flags["REGIME"] == "cool")
    W = [2 * v for v in cov.median_errors(cov.errs_array(fa, "FINAL", base))]
    out["illustrative_occupancy"] = {
        "widths_2x_median_error_of_D01_cool_rows": W,
        **{k: cov.occupancy(cov.dims_array(fa, "FINAL", v & cov.usable_4d(fa, "FINAL")), W)
           for k, v in stages.items()}}
    fu = cov.usable_4d(child, "FINAL")
    med = cov.median_errors(cov.errs_array(child, "FINAL", fu))
    out["illustrative_occupancy"]["final_own_median_errors"] = {
        "median_errors": med, **{f"k={k}": cov.occupancy(cov.dims_array(child, "FINAL", fu), [k * x for x in med])
                                 for k in (1, 2, 4)}}
    out["tails_RVS_usable"] = {"input_D01": asn.tails(sn, np.ones(n, bool)), "final": asn.tails(sn, final)}
    # D-28 regimes
    reg = flags["REGIME"]
    out["regimes"] = {}
    for r in ("cool", "hot_rvs", "hot_sp"):
        rm = reg == r
        sub = {k: v[rm] for k, v in pm.items()}
        c_r, _ = qs.counts(sub) if rm.any() else ({"n_input": 0, "n_final": 0}, None)
        out["regimes"][r] = {"input": int(rm.sum()), "final": int((rm & final).sum()),
                             "after_flags": int((rm & flag_stage).sum()), "after_gaia": int((rm & gaia_stage).sum()),
                             "counts": c_r,
                             "hot_by_final": {str(k): int(v) for k, v in zip(*np.unique(flags["HOT_BY"][rm & final],
                                                                                          return_counts=True))},
                             "final_TEFF_percentiles_0_50_100": cov.percentiles(fa["FINAL_TEFF"][rm & final], (0, 50, 100)),
                             "final_LOGG_percentiles_0_50_100": cov.percentiles(fa["FINAL_LOGG"][rm & final], (0, 50, 100))}
    hs = (reg == "hot_sp") & final
    out["regimes"]["hot_sp"]["rvs_metallicity_reliability (descriptive)"] = {
        "RVS_WARN_ne_0": int((hs & (np.asarray(sn["RVS_WARN"]) != 0)).sum()),
        "RVS_FEH_le_-3.999_or_ge_0.999": int((hs & ((sn["RVS_FEH"] <= -3.999) | (sn["RVS_FEH"] >= 0.999))).sum()),
        "RVS_ALPHAFE_le_-0.399_or_ge_1.199": int((hs & ((sn["RVS_ALPHAFE"] <= -0.399) | (sn["RVS_ALPHAFE"] >= 1.199))).sum()),
        "RVS_LOGG_ge_6.499": int((hs & (sn["RVS_LOGG"] >= 6.499)).sum()),
        "RVS_TEFF_ge_14999": int((hs & (sn["RVS_TEFF"] >= 14999)).sum()),
        "SP_LOGG_percentiles_0_50_100": cov.percentiles(np.asarray(sn["SP_LOGG"])[hs], (0, 50, 100))}
    edge = {}
    for r in ("cool", "hot_rvs", "hot_sp"):
        rm = (reg == r) & final
        rv = lambda p: fa[f"{p}_SOURCE"][rm] == "RVS"     # only parameters that come from RVS
        e = {"LOGG_ge_6.499": rv("LOGG") & (fa["FINAL_LOGG"][rm] >= 6.499),
             "FEH_le_-3.999": rv("FEH") & (fa["FINAL_FEH"][rm] <= -3.999),
             "FEH_ge_0.999": rv("FEH") & (fa["FINAL_FEH"][rm] >= 0.999),
             "ALPHAFE_le_-0.399": rv("ALPHAFE") & (fa["FINAL_ALPHAFE"][rm] <= -0.399),
             "ALPHAFE_ge_1.199": rv("ALPHAFE") & (fa["FINAL_ALPHAFE"][rm] >= 1.199)}
        anyedge = np.zeros(int(rm.sum()), bool)
        for v in e.values():
            anyedge |= v
        edge[r] = {**{k: int(v.sum()) for k, v in e.items()}, "any_of_these": int(anyedge.sum()), "rows": int(rm.sum())}
    out["final_RVS_sourced_params_at_RVS_grid_edges (descriptive; D-29 cuts [Fe/H], [a/Fe] edges; log g not cut)"] = edge
    out["final_with_gaia_distance"] = int((final & np.isfinite(flags["GAIA_DISTANCE_GSPPHOT"])).sum())
    return out, stages


def plot_paths(outdir):
    return [os.path.join(outdir, "02_coverage_quality_selected.png"),
            os.path.join(outdir, "02_quality_selection_checks.png"),
            os.path.join(outdir, "02_final_param_distribution.png")]


def make_plots(sn, flags, child, stages, outdir, qc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p_cov, p_chk, p_fin = plot_paths(outdir)
    x = cov.dims_array(qs.final_parameters(sn, flags["REGIME"], qc), "FINAL")
    cov.plot_coverage([("D-01 S/N-selected", x),
                       ("+ RVS_WARN==0 (hot_sp: SP_SUCCESS==1) & STAR & PRIMARY", x[stages["after_flags"]]),
                       ("+ Gaia DISTANCE_GSPPHOT>0 & AG_GSPPHOT>=0 (cool only)", x[stages["after_gaia"]]),
                       (f"+ SP-RVS consistency ({qc.n_sigma:g}σ, cool) / hot-regime rules = final", x[stages["final"]])],
                      p_cov, "DESI DR1 MWS final parameters (RVS; SP Teff/log g for hot_sp): approved "
                             "quality / Gaia / consistency / hot-regime selection (no coverage subsampling)")
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    INK, MUTED = "#1f2328", "#6e7781"
    for a, p in zip(ax.flat[:4], qs.CONSISTENCY_PARAMS):
        z_in = flags[f"SP_RVS_Z_{p}"]
        z_in = z_in[np.isfinite(z_in) & (flags["TEFF_SP_TEST_APPLIED"] if p == "TEFF" else True)]
        z_f = child[f"SP_RVS_Z_{p}"][child["TEFF_SP_TEST_APPLIED"]] if p == "TEFF" else child[f"SP_RVS_Z_{p}"]
        bins = np.linspace(0, 10, 101)
        a.hist(np.clip(z_in, 0, 10), bins=bins, histtype="step", color="#2a78b5", lw=1.5,
               label=f"D-01 sample, testable ({z_in.size:,}; >10 in last bin)")
        a.hist(z_f, bins=bins, histtype="stepfilled", color="#2a78b5", alpha=0.35,
               label=f"final ({z_f.size:,})")
        a.axvline(qc.n_sigma, color=INK, lw=1, ls="--")
        a.set(yscale="log", xlabel=f"|SP − RVS| / √(σ²_SP + σ²_RVS)   {p}"
              + (" (RVS Teff < 10 000 K)" if p == "TEFF" else ""), ylabel="stars")
        a.legend(fontsize=8, frameon=False)
    for a, c, lab in ((ax.flat[4], "DISTANCE_GSPPHOT", "Gaia GSP-Phot distance [pc]"),
                      (ax.flat[5], "AG_GSPPHOT", "Gaia GSP-Phot A_G [mag]")):
        v = child[f"GAIA_{c}"]
        v = v[np.isfinite(v)]
        if not v.size:
            a.text(0.5, 0.5, "no finite values", transform=a.transAxes, ha="center")
            continue
        if c.startswith("DIST"):
            lo, hi = np.log10(np.nanmin(v)), np.log10(np.nanmax(v))
            bins = np.logspace(lo - 0.05, max(hi, lo + 0.1) + 0.05, 80)
        else:
            bins = np.linspace(0, max(np.nanmax(v), 0.1) * 1.02, 80)
        a.hist(v, bins=bins, color="#2a78b5", alpha=0.6)
        a.set(xscale="log" if c.startswith("DIST") else "linear", yscale="log", xlabel=lab, ylabel="stars")
        a.text(0.97, 0.95, f"final with value: {v.size:,}\nmedian {np.nanmedian(v):.3g}", transform=a.transAxes,
               ha="right", va="top", fontsize=9, color=INK)
    for a in ax.flat:
        a.tick_params(labelsize=8.5)
        for s in a.spines.values():
            s.set_color(MUTED)
    fig.suptitle(f"SP–RVS consistency (dashed: {qc.n_sigma:g}σ operational limit) and Gaia GSP-Phot "
                 f"distance / attenuation of the final sample (attenuation carried, not applied)",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(p_chk, dpi=110)
    plt.close(fig)
    final_distribution_plot(child, p_fin)
    return [p_cov, p_chk, p_fin]


def final_distribution_plot(child, path):
    """Corner plot of the FINAL parameters of the selected stars, coloured by D-28 regime."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    INK, MUTED = "#1f2328", "#6e7781"
    lab = [r"log$_{10}$ T$_{\rm eff}$ [K]", "log g", "[Fe/H]", r"[$\alpha$/Fe]"]
    X = cov.dims_array(child, "FINAL")
    reg = np.asarray(child["REGIME"]).astype(str)
    hot = {"hot_rvs": ("#d1650f", "hot, RVS parameters"), "hot_sp": ("#b51f5a", "hot, SP Teff/log g + RVS [Fe/H]/[α/Fe]")}
    lims = []
    for j in range(4):
        v = X[:, j][np.isfinite(X[:, j])]
        lo, hi = v.min(), v.max()
        pad = 0.03 * (hi - lo)
        lims.append((lo - pad, hi + pad))
    fig, ax = plt.subplots(4, 4, figsize=(12.5, 12.5))
    cool = reg == "cool"
    for i in range(4):
        for j in range(4):
            a = ax[i, j]
            if j > i:
                a.axis("off")
                continue
            if i == j:
                bins = np.linspace(*lims[i], 80)
                a.hist(X[cool, i], bins=bins, color="#2a78b5", alpha=0.7, label=f"cool ({int(cool.sum()):,})")
                for r, (col, name) in hot.items():
                    sel = reg == r
                    a.hist(X[sel, i], bins=bins, histtype="step", color=col, lw=1.6,
                           label=f"{name} ({int(sel.sum()):,})")
                a.set_yscale("log")
                if i == 0:
                    a.legend(fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.04), frameon=False)
            else:
                ok = cool & np.isfinite(X[:, j]) & np.isfinite(X[:, i])
                h = a.hist2d(X[ok, j], X[ok, i], bins=90, range=[lims[j], lims[i]], cmap="Blues",
                             norm=LogNorm(), cmin=1, rasterized=True)
                for r, (col, _) in hot.items():
                    sel = reg == r
                    a.scatter(X[sel, j], X[sel, i], s=9, color=col, edgecolor="white", linewidth=0.4)
                a.set_ylim(lims[i])
            a.set_xlim(lims[j])
            if i == 3:
                a.set_xlabel(lab[j])
            else:
                a.set_xticklabels([])
            if j == 0 and i > 0:
                a.set_ylabel(lab[i])
            elif i != j:
                a.set_yticklabels([])
            a.tick_params(labelsize=8)
            for s in a.spines.values():
                s.set_color(MUTED)
    t = np.asarray(child["FINAL_TEFF"], float)
    fig.text(0.62, 0.78, f"Final candidate sample: {len(t):,} stars\n\n"
             f"Teff {np.nanmin(t):,.0f} – {np.nanmax(t):,.0f} K\n"
             f"≥ 10 000 K: {int((t >= 10000).sum()):,};  ≥ 15 000 K: {int((t >= 15000).sum()):,}\n\n"
             "cool: 2-D density (blue)\nhot stars: individual points\n\n"
             "hot_sp [Fe/H], [α/Fe] come from RVS fits\nbeyond the RVS Teff range (doubtful)\n"
             "[Fe/H], [α/Fe] grid-edge values removed (D-29)\nno coverage subsampling", fontsize=10, color=INK, va="top")
    fig.suptitle("Final parameters of the selected stars (RVS; SP Teff/log g for hot_sp)", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=115)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config" / "project.yaml"))
    ap.add_argument("--catalog", help="original mwsall catalogue (default: path recorded in input provenance)")
    ap.add_argument("--verify-sha256", help="expected catalogue sha256 (computed and checked)")
    ap.add_argument("--input", help="override outputs.sn_selected_manifest")
    ap.add_argument("--out", help="override outputs.quality_selected_manifest")
    ap.add_argument("--flags-out", help="override outputs.quality_selection_flags")
    ap.add_argument("--out-dir", help="override outputs.catalog_diagnostics_dir")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)
    conf = yaml.safe_load(open(a.config))
    qc = qs.QualityConfig.from_config(conf["selection"])
    outs = conf.get("outputs", {})
    in_path = a.input or str(ROOT / outs["sn_selected_manifest"])
    out_path = a.out or str(ROOT / outs["quality_selected_manifest"])
    flags_path = a.flags_out or str(ROOT / outs["quality_selection_flags"])
    outdir = a.out_dir or str(ROOT / outs.get("catalog_diagnostics_dir", "reports/02_catalog"))
    if len({os.path.abspath(p) for p in (in_path, out_path, flags_path)}) != 3:
        ap.error("input, output and flags paths must differ; the input manifest must be preserved")
    os.makedirs(outdir, exist_ok=True)
    sn, sprov = cat.read_manifest(in_path)
    root_prov = sprov.get("parent_provenance", {})
    catalog = a.catalog or root_prov.get("catalog_path")
    if not catalog or not os.path.exists(catalog):
        ap.error(f"catalogue not found: {catalog}")
    if root_prov.get("catalog_bytes") is not None and os.path.getsize(catalog) != root_prov["catalog_bytes"]:
        ap.error("catalogue size differs from the one recorded in the input provenance")
    cat_check = {"path": os.path.abspath(catalog), "bytes": os.path.getsize(catalog),
                 "recorded_sha256": root_prov.get("catalog_sha256_verified")}
    if a.verify_sha256:
        got = cat.sha256_file(catalog)
        if got != a.verify_sha256 or (cat_check["recorded_sha256"] not in (None, got)):
            ap.error(f"catalogue sha256 {got} does not match expected/recorded value")
        cat_check["sha256_verified"] = got
    gaia, meta = qs.read_gaia_rows(catalog, sn["MWSALL_ROW"])
    if meta["nrows"] != root_prov.get("rows_scanned", meta["nrows"]):
        ap.error("GAIA row count differs from the scanned catalogue row count")
    assoc, sep = qs.gaia_association(sn, gaia)
    child, prov, flags, cnt = qs.apply(sn, sprov, gaia, meta, assoc, sep, qc, sn_path=in_path)
    prov["catalogue_read_for_gaia"] = cat_check
    summ, stages = summarize(sn, flags, child, prov, cnt, qc)
    summ["manifest_path"], summ["flags_path"] = os.path.abspath(out_path), os.path.abspath(flags_path)
    cat.write_manifest(child, prov, out_path)
    cat.write_manifest(flags, {"description": "per-row pass flags over the D-01 S/N-selected sample",
                               "flag_columns": prov["flag_columns"], "input_manifest_path": prov["input_manifest_path"],
                               "input_manifest_content_digest": prov["input_manifest_content_digest"],
                               "selected_manifest_content_digest": prov["manifest_sha256_content"]}, flags_path)
    if summ["empty_sample"] or a.no_plots:
        summ["plots"] = "not produced (empty sample)" if summ["empty_sample"] else "not produced (--no-plots)"
        for p in cov.remove_stale(plot_paths(outdir)):
            print("removed stale figure", p)
    with open(os.path.join(outdir, "02_quality_selected_summary.json"), "w") as f:
        json.dump(summ, f, indent=1, default=float)
    if summ["empty_sample"]:
        print("EMPTY SELECTION: zero rows pass; summary written with zero counts, no plots")
    elif not a.no_plots:
        for p in make_plots(sn, flags, child, stages, outdir, qc):
            print("figure", p)
    print(f"{cnt['n_input']} D-01 rows -> {cnt['n_final']} selected; digest {prov['manifest_sha256_content']}")
    print(json.dumps({"sequential": cnt["sequential"], "individual": cnt["individual"]}, indent=1))
    print("gaia association:", json.dumps(assoc))
    print("duplicates (final):", json.dumps(summ["duplicates"]["final"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
