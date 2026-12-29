#!/usr/bin/env python3
"""PROPOSAL (not adopted): build the ~100-star paired-library pilot manifest from the approved
final candidate sample, quantify its 4-D coverage, and estimate retrieval sizes.

    PYTHONNOUSERSITE=1 python scripts/propose_pilot.py [--input data/interim/desi_dr1_quality_selected.parquet]
        [--out-dir reports/03_pilot] [--manifest-parquet data/interim/desi_dr1_pilot_proposed.parquet]

No spectra are read or downloaded.  The final candidate sample is only read.  Deterministic.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from desi_lvm_rsp import catalog as cat     # noqa: E402
from desi_lvm_rsp import pilot as pl        # noqa: E402

# Per-star bytes of a row-range read (FITS formats verified: coadd/RVMOD headers in
# reports/evidence/01_remote_headers.log, SPMOD headers in reports/03_pilot/03_spmod_headers.log).
NPIX = 2751 + 2326 + 2881                      # coadd/RVMOD B+R+Z pixels
ROW_BYTES = {"coadd_flux_ivar_mask": NPIX * (4 + 4 + 4),
             "coadd_resolution": NPIX * 11 * 4,
             "rvmod_model": NPIX * 8,
             "spmod_all_columns": (4759 + 4231 + 4797) * 5 * 8,
             "spmod_flx_only": (4759 + 4231 + 4797) * 8}
KEEP = ["MWSALL_ROW", "TARGETID", "SURVEY", "PROGRAM", "HEALPIX", "TARGET_RA", "TARGET_DEC",
        "GAIA_SOURCE_ID", "REGIME", "HOT_BY",
        "FINAL_TEFF", "FINAL_TEFF_ERR", "TEFF_SOURCE", "FINAL_LOGG", "FINAL_LOGG_ERR", "LOGG_SOURCE",
        "FINAL_FEH", "FINAL_FEH_ERR", "FEH_SOURCE", "FINAL_ALPHAFE", "FINAL_ALPHAFE_ERR", "ALPHAFE_SOURCE",
        "FINAL_LOG10_TEFF", "SN_B", "SN_R", "SN_Z", "RVS_VRAD", "RVS_VRAD_ERR", "SP_RV_ADOP",
        "SP_SUCCESS", "SP_BESTGRID", "RVS_TEFF", "RVS_LOGG", "SP_TEFF", "SP_LOGG",
        "GAIA_DISTANCE_GSPPHOT", "GAIA_AG_GSPPHOT"]


def coverage(man, sel, cfg):
    reg = np.asarray(man["REGIME"]).astype(str)
    z = sel["z"]
    idx, role = sel["idx"], sel["role"]
    out = {}
    cool = np.nonzero(reg == "cool")[0]
    pc = idx[np.isin(role, ["cool_fps", "common_dense"])]
    n_pc = pc.size
    rng = np.random.default_rng(cfg.baseline_seed)
    rnd = rng.choice(cool, size=n_pc, replace=False)
    dense, _ = pl.dense_cell_picks(z[cool], n_pc, cfg.common_cell, sel["sn_min"][cool],
                                   np.asarray(man["MWSALL_ROW"])[cool])
    dists = {}
    for name, p in (("pilot", pc), (f"random_{n_pc}_seed{cfg.baseline_seed}", rnd), (f"densest_cells_{n_pc}", cool[dense])):
        d = pl.nearest_distance(z[cool], z[p])
        dists[name] = d
        out[f"cool_4D_nearest_pilot_distance__{name}"] = pl.coverage_stats(d)
    out["cool_4D_n_pilot_stars"] = int(n_pc)
    for r in ("hot_rvs", "hot_sp"):
        pool = np.nonzero(reg == r)[0]
        p = idx[role == f"{r}_fps"]
        d = pl.nearest_distance(z[pool][:, pl.HOT_DIMS], z[p][:, pl.HOT_DIMS])
        rr = np.random.default_rng(cfg.baseline_seed).choice(pool, size=p.size, replace=False)
        dr = pl.nearest_distance(z[pool][:, pl.HOT_DIMS], z[rr][:, pl.HOT_DIMS])
        out[f"{r}_2D_nearest_pilot_distance__pilot"] = pl.coverage_stats(d)
        out[f"{r}_2D_nearest_pilot_distance__random_{p.size}"] = pl.coverage_stats(dr)
        dists[r] = d
    # 1-D ranges
    x = pl.coords(man)
    rng1 = {}
    for j, dname in enumerate(pl.DIMS):
        for lab, m in (("cool", reg == "cool"), ("hot", reg != "cool")):
            v = x[m, j]
            pv = x[idx[np.isin(idx, np.nonzero(m)[0])], j]
            rng1[f"{dname}_{lab}"] = {"sample_min_p0.5_p99.5_max": [float(np.min(v)), *[float(q) for q in np.percentile(v, [0.5, 99.5])], float(np.max(v))],
                                      "pilot_min_max": [float(pv.min()), float(pv.max())] if pv.size else None}
    out["ranges_1D"] = rng1
    # gaps: cool stars farthest from any pilot star
    d = dists["pilot"]
    far = cool[np.argsort(-d, kind="stable")[:10]]
    out["cool_largest_gaps_top10"] = [
        {"MWSALL_ROW": int(man["MWSALL_ROW"][i]), "distance": float(d[np.searchsorted(cool, i)]),
         **{dname: float(x[i, j]) for j, dname in enumerate(pl.DIMS)}} for i in far]
    return out, dists


def retrieval(man, idx):
    rel = cat.spectra_relpaths(np.asarray(man["SURVEY"])[idx], np.asarray(man["PROGRAM"])[idx],
                               np.asarray(man["HEALPIX"])[idx])
    files = {k: sorted(set(v)) for k, v in rel.items()}
    n = idx.size
    est = {"n_stars": int(n), "n_distinct_coadd_files": len(files["coadd"]),
           "n_distinct_rvmod_files": len(files["rvmod"]), "n_distinct_spmod_files": len(files["spmod"]),
           "row_bytes_per_star": ROW_BYTES,
           "row_range_total_MB": {
               "coadd_with_resolution": n * (ROW_BYTES["coadd_flux_ivar_mask"] + ROW_BYTES["coadd_resolution"]) / 1e6,
               "rvmod": n * ROW_BYTES["rvmod_model"] / 1e6,
               "spmod_all_columns": n * ROW_BYTES["spmod_all_columns"] / 1e6,
               "spmod_flx_only": n * ROW_BYTES["spmod_flx_only"] / 1e6},
           "note": ("row-range bytes exclude per-file headers and the FIBERMAP/TARGETID lookup needed "
                    "to locate each row (one bounded read per file); whole-file sizes: "
                    "03_pilot_file_sizes.log (HEAD only)")}
    return rel, files, est


def plots(man, sel, cov, dists, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    INK, MUTED = "#1f2328", "#6e7781"
    x = pl.coords(man)
    reg = np.asarray(man["REGIME"]).astype(str)
    idx, role = sel["idx"], sel["role"]
    lab = [r"log$_{10}$ T$_{\rm eff}$", "log g", "[Fe/H]", r"[$\alpha$/Fe]"]
    style = {"cool_fps": ("#2a78b5", "o", "cool, farthest-point (4-D)"),
             "common_dense": ("#2e9e4f", "s", "cool, common (densest cells)"),
             "hot_rvs_fps": ("#d1650f", "^", "hot_rvs, farthest-point (Teff, log g)"),
             "hot_sp_fps": ("#b51f5a", "D", "hot_sp, farthest-point (Teff, log g)")}
    lims = []
    for j in range(4):
        lo, hi = np.nanmin(x[:, j]), np.nanmax(x[:, j])
        lims.append((lo - 0.03 * (hi - lo), hi + 0.03 * (hi - lo)))
    fig, ax = plt.subplots(4, 4, figsize=(13, 13))
    cool = reg == "cool"
    for i in range(4):
        for j in range(4):
            a = ax[i, j]
            if j > i:
                a.axis("off")
                continue
            if i == j:
                a.hist(x[cool, i], bins=70, range=lims[i], color="#9ab8d6", label="final sample, cool")
                a.hist(x[~cool, i], bins=70, range=lims[i], histtype="step", color=MUTED, label="final sample, hot")
                a.set_yscale("log")
                for r, (c, mk, l) in style.items():
                    v = x[idx[role == r], i]
                    a.plot(v, np.full(v.size, 0.7), mk, color=c, ms=5, ls="none")
            else:
                a.hist2d(x[cool, j], x[cool, i], bins=80, range=[lims[j], lims[i]], cmap="Greys",
                         norm=LogNorm(), cmin=1, rasterized=True)
                a.scatter(x[~cool, j], x[~cool, i], s=2, color="#bbbbbb")
                for r, (c, mk, l) in style.items():
                    p = idx[role == r]
                    a.scatter(x[p, j], x[p, i], s=22, marker=mk, color=c, edgecolor="white", linewidth=0.5)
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
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker=mk, color=c, ls="none", ms=7, label=f"{l} ({int((role == r).sum())})")
               for r, (c, mk, l) in style.items()]
    handles += [Line2D([], [], color="#9ab8d6", lw=6, label="final sample, cool (density / histogram)"),
                Line2D([], [], color="#bbbbbb", marker="o", ls="none", ms=4, label="final sample, hot")]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.97, 0.93), fontsize=10, frameon=False)
    fig.text(0.60, 0.70, f"PROPOSED pilot: {idx.size} stars\n" + "\n".join(
        f"{style[r][2]}: {int((role == r).sum())}" for r in style) +
        "\n\nhot-star [Fe/H], [α/Fe] are doubtful\nand NOT used to select or to claim coverage",
        fontsize=10, color=INK, va="top")
    fig.suptitle("Proposed pilot over the final candidate sample (FINAL parameters)", color=INK)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.06, top=0.95, wspace=0.08, hspace=0.08)
    p1 = os.path.join(outdir, "03_pilot_proposed_corner.png")
    fig.savefig(p1, dpi=110)
    plt.close(fig)
    # covering radius vs budget + nearest-distance CDFs
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    curve = sel["parts"]["cool_fps"]["curve"]
    k = np.arange(1, curve.size + 1)
    ax[0].loglog(k, curve, color="#2a78b5", lw=2)
    for kk in (100, 300, 1000, 3000):
        if kk <= curve.size:
            ax[0].plot(kk, curve[kk - 1], "o", color=INK, ms=4)
            ax[0].annotate(f"{kk}: {curve[kk - 1]:.3f}", (kk, curve[kk - 1]), fontsize=8, xytext=(4, 4),
                           textcoords="offset points")
    ax[0].set(xlabel="number of cool stars selected (farthest-point)", ylabel="covering radius (scaled 4-D units)",
              title="cool: covering radius vs budget")
    for name, c in (("pilot", "#2a78b5"), ("random", "#d1650f"), ("densest", MUTED)):
        key = next(kk for kk in dists if kk.startswith(name))
        d = np.sort(dists[key])
        ax[1].plot(d, np.linspace(0, 1, d.size), color=c, lw=2, label=key)
    ax[1].set(xscale="log", xlabel="distance to nearest selected star (scaled 4-D)", ylabel="fraction of cool stars",
              title="cool: nearest-selected-star distance")
    ax[1].legend(fontsize=8, frameon=False)
    for r, c in (("hot_rvs", "#d1650f"), ("hot_sp", "#b51f5a")):
        d = np.sort(dists[r])
        ax[2].plot(d, np.linspace(0, 1, d.size), color=c, lw=2, label=f"{r} pilot")
    ax[2].set(xlabel="distance to nearest pilot star (scaled Teff, log g)", ylabel="fraction of stars",
              title="hot: nearest-pilot distance (2-D)")
    ax[2].legend(fontsize=8, frameon=False)
    for a in ax:
        a.tick_params(labelsize=8)
    fig.tight_layout()
    p2 = os.path.join(outdir, "03_pilot_coverage_metrics.png")
    fig.savefig(p2, dpi=110)
    plt.close(fig)
    return [p1, p2]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=str(ROOT / "data/interim/desi_dr1_quality_selected.parquet"))
    ap.add_argument("--out-dir", default=str(ROOT / "reports/03_pilot"))
    ap.add_argument("--manifest-parquet", default=str(ROOT / "data/interim/desi_dr1_pilot_proposed.parquet"))
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    man, prov = cat.read_manifest(a.input)
    if prov.get("manifest_sha256_content") != cat.manifest_digest(man):
        raise SystemExit("input content digest does not match its provenance")
    cfg = pl.PilotConfig()
    sel = pl.select_pilot(man, cfg)
    cov, dists = coverage(man, sel, cfg)
    idx = sel["idx"]
    rel, files, est = retrieval(man, idx)
    pm = {k: np.asarray(man[k])[idx] for k in KEEP}
    pm = {"PILOT_ID": np.arange(1, idx.size + 1), "PILOT_ROLE": sel["role"], "PILOT_ORDER": sel["order"],
          "PILOT_SELECTION_RADIUS": sel["radius"],
          "ABUNDANCES_USED_FOR_COVERAGE": pm["REGIME"] == "cool", **pm,
          "COADD_RELPATH": np.array(rel["coadd"]), "RVMOD_RELPATH": np.array(rel["rvmod"]),
          "SPMOD_RELPATH": np.array(rel["spmod"])}
    pprov = {"sample_type": "PROPOSED pilot manifest (D-25 proposal; not adopted, no spectra retrieved)",
             "config": sel["config"], "scales": sel["scales"].tolist(), "dims": list(pl.DIMS),
             "input_path": os.path.abspath(a.input), "input_file_sha256": cat.sha256_file(a.input),
             "input_content_digest": prov["manifest_sha256_content"]}
    pprov["manifest_sha256_content"] = cat.manifest_digest(pm)
    cat.write_manifest(pm, pprov, a.manifest_parquet)
    import csv
    with open(os.path.join(a.out_dir, "03_pilot_manifest_proposed.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(pm))
        for i in range(idx.size):
            w.writerow([pm[k][i] for k in pm])
    reg = np.asarray(pm["REGIME"]).astype(str)
    summ = {"provenance": pprov, "n_pilot": int(idx.size),
            "by_role": {r: int((sel["role"] == r).sum()) for r in np.unique(sel["role"])},
            "by_regime": {r: int((reg == r).sum()) for r in ("cool", "hot_rvs", "hot_sp")},
            "param_sources": {f"{p}_SOURCE": {s: int((pm[f'{p}_SOURCE'] == s).sum()) for s in ("RVS", "SP")}
                              for p in ("TEFF", "LOGG", "FEH", "ALPHAFE")},
            "scales_p0.5_p99.5_range": dict(zip(pl.DIMS, sel["scales"].tolist())),
            "cool_covering_radius_vs_budget": {str(k): float(sel["parts"]["cool_fps"]["curve"][k - 1])
                                                for k in (1, 10, 30, 70, 100, 300, 1000, 3000)
                                                if k <= sel["parts"]["cool_fps"]["curve"].size},
            "hot_covering_radius_after_pilot": {r: float(sel["parts"][f"{r}_fps"]["curve"][min(n, sel["parts"][f"{r}_fps"]["curve"].size) - 1])
                                                 for r, n in (("hot_rvs", cfg.n_hot_rvs), ("hot_sp", cfg.n_hot_sp))},
            "common_dense_top_cell_counts": sel["parts"]["common_dense"]["cell_counts_top"],
            "coverage": cov, "retrieval_estimate": est,
            "manifest_csv": "reports/03_pilot/03_pilot_manifest_proposed.csv",
            "manifest_parquet": os.path.abspath(a.manifest_parquet)}
    with open(os.path.join(a.out_dir, "03_pilot_summary.json"), "w") as f:
        json.dump(summ, f, indent=1, default=float)
    with open(os.path.join(a.out_dir, "03_pilot_files.txt"), "w") as f:
        for k in ("coadd", "rvmod", "spmod"):
            for p in files[k]:
                f.write(f"{k} {p}\n")
    if not a.no_plots:
        for p in plots(man, sel, cov, dists, a.out_dir):
            print("figure", p)
    print(json.dumps({k: summ[k] for k in ("n_pilot", "by_role", "by_regime", "cool_covering_radius_vs_budget")}, indent=1))
    print("digest", pprov["manifest_sha256_content"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
