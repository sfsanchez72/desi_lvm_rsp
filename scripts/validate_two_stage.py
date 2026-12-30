#!/usr/bin/env python
"""Validation of the two-stage paired libraries.

Checks per cluster count: reference HDU layout, observed/model pairing (MEMBERS, NCONTRIB, ORG_PARAM and
PARAMETERS labels, PDF cubes identical), PDF normalisation, finite spectra/errors on the stored grid,
star -> stage-1 input -> cluster provenance (kept-bin members share one input, every input one cluster,
MEMBERS cluster sizes equal PARAMETERS N_ST of the stage-1 table), contributor counts.
Figures: coverage (Teff-log g and [Fe/H]-[alpha/Fe]: D-41 candidates, stage-1 inputs with sparse inputs and
cool giants marked, templates), representative observed/model spectra, observed-model residuals, parameter
PDFs.  Run with python -I; reads only.

  python -I scripts/validate_two_stage.py --lib-dir data/processed/two_stage_d41 --label d41ts \
      --out reports/17_two_stage_d41/validation
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt               # noqa: E402
from astropy.io import fits                   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from desi_lvm_rsp import library as lib       # noqa: E402
from desi_lvm_rsp import figstyle as fs       # noqa: E402

fs.apply()

REF = ROOT / "references" / "mstar-stlib-cl-12.fits.gz"
MANIFEST = ROOT / "data/interim/desi_dr1_bins_d41_top10_SN_B.parquet"
CANDIDATES = ROOT / "data/interim/desi_dr1_quality_selected_d41.parquet"
PDF_NAMES = ("PDF_TEFF_LOGG", "PDF_TEFF_MET", "PDF_TEFF_ALPHAM", "PDF_MET_ALPHAM", "PDF_MET_LOGG", "PDF_LOGG_MET")
COOL_GIANT = (np.log10(5000.0), 3.5)          # reports/15: Teff < 5000 K and log g < 3.5


# D-46 limit raised for one set only (user 2026-12-29: D-57 without log g > 6, n = 342)
# and for version 60, n >= 36 (user 2026-12-30); 6 px for its n = 729 (D-61)
GAP_EXCEPTIONS = {("d57tsnowd", 342): 5, **{(v, n): 5 for v in ("d60ts", "d60tsnowd") for n in (36, 108, 342)}, **{(v, 729): 6 for v in ("d60ts", "d60tsnowd")}}


def gap_limit(label, ncl):
    return GAP_EXCEPTIONS.get((label, int(ncl)), lib.D46_MAX_GAP_PX)


def ncontrib_problems(nc, n_inp, ngap, ngaptpl, max_gap=lib.D46_MAX_GAP_PX):
    """review VAL-R2 + D-46: NCONTRIB must be an integer (templates, pixels) array with
    0 <= count <= that template's number of stage-1 inputs and >= 1 everywhere except the D-46
    interpolated runs: interior, each <= max_gap px, totalling the header NGAPPX over NGAPTPL templates."""
    P = []
    nc = np.asarray(nc)
    if nc.ndim != 2 or nc.shape[0] != len(n_inp):
        return [f"NCONTRIB shape {nc.shape} does not match {len(n_inp)} templates"]
    if not np.issubdtype(nc.dtype, np.integer):
        return [f"NCONTRIB dtype {nc.dtype} is not integer"]
    if np.any(nc < 0):
        P.append("negative NCONTRIB")
    over = nc > np.asarray(n_inp)[:, None]
    if np.any(over):
        P.append(f"{int(over.sum())} NCONTRIB values exceed the template's number of stage-1 inputs")
    z = nc == 0
    if int(z.sum()) != int(ngap):
        P.append(f"{int(z.sum())} NCONTRIB = 0 pixels, header NGAPPX = {int(ngap)}")
    if np.any(z[:, [0, -1]]):
        P.append("zero-contributor pixel at a grid end")
    if int(z.any(1).sum()) != int(ngaptpl):
        P.append(f"{int(z.any(1).sum())} templates with zero-contributor pixels, header NGAPTPL = {int(ngaptpl)}")
    for t in np.nonzero(z.any(1))[0]:
        run = 0
        for v in np.append(z[t], False):
            if v:
                run += 1
            elif run:
                if run > max_gap:
                    P.append(f"template {t}: {run}-px zero-contributor run exceeds the D-46 limit {max_gap}")
                run = 0
    return P


def star_set_problems(pairs_by_n, manifest_pairs, smoke):
    """review VAL-R1: every cluster count must contain the same (STAR_ID, TARGETID) set, once each;
    a production set must equal the intended manifest set, a smoke set must be a subset of it.
    Row order alone is reported, not failed."""
    P, info = [], {}
    sets = {}
    for n, pr in pairs_by_n.items():
        pr = [tuple(int(v) for v in x) for x in pr]
        if len(set(pr)) != len(pr):
            P.append(f"n={n}: duplicated (STAR_ID, TARGETID) rows in MEMBERS")
        sets[n] = set(pr)
    ns = sorted(sets)
    for n in ns[1:]:
        if sets[n] != sets[ns[0]]:
            P.append(f"n={n}: MEMBERS source set differs from n={ns[0]} "
                     f"({len(sets[n] - sets[ns[0]])} extra, {len(sets[ns[0]] - sets[n])} missing)")
    info["same_row_order_all_n"] = all([tuple(map(tuple, np.asarray(pairs_by_n[n]).tolist())) ==
                                        tuple(map(tuple, np.asarray(pairs_by_n[ns[0]]).tolist())) for n in ns[1:]])
    if manifest_pairs is not None and ns:
        man = set(tuple(int(v) for v in x) for x in manifest_pairs)
        s0 = sets[ns[0]]
        if smoke:
            if not s0 <= man:
                P.append(f"smoke MEMBERS contain {len(s0 - man)} sources not in the manifest")
        elif s0 != man:
            P.append(f"MEMBERS vs manifest: {len(s0 - man)} extra, {len(man - s0)} missing")
    return P, info


def wave_of(h):
    hd = h[0].header
    return hd["CRVAL1"] + hd["CDELT1"] * (np.arange(hd["NAXIS1"]) + 1 - hd.get("CRPIX1", 1))


def check_pair(po, pm_, ref_names, max_gap=lib.D46_MAX_GAP_PX):
    ho, hm = fits.open(po), fits.open(pm_)
    r = {"files": [str(po), str(pm_)], "problems": []}
    P = r["problems"]
    names = [x.name for x in ho]
    if names[:10] != ref_names[:10]:
        P.append(f"HDU layout {names[:10]} differs from the reference {ref_names[:10]}")
    if [x.name for x in hm] != names:
        P.append("observed/model HDU lists differ")
    so, sm = ho["SPECTRA"].data, hm["SPECTRA"].data
    n, npx = so.shape
    w = wave_of(ho)
    r.update(n_templates=int(n), n_pixels=int(npx), wave_min=float(w[0]), wave_max=float(w[-1]),
             dwave=float(ho[0].header["CDELT1"]))
    if not np.array_equal(w, wave_of(hm)):
        P.append("observed/model wavelength grids differ")
    for k, h in (("obs", ho), ("mod", hm)):
        for e in ("SPECTRA", "ERROR", "LSF_SIGMA"):
            if not np.all(np.isfinite(h[e].data)):
                P.append(f"{k} {e} has non-finite values")
        if np.any(h["ERROR"].data < 0):
            P.append(f"{k} ERROR negative")
    # pairing
    if ho["MEMBERS"].data.tobytes() != hm["MEMBERS"].data.tobytes():
        P.append("MEMBERS differ between observed and model")
    if not np.array_equal(ho["NCONTRIB"].data, hm["NCONTRIB"].data):
        P.append("NCONTRIB differs")
    for t in ("PARAMETERS", "ORG_PARAM"):
        for c in ho[t].columns.names:
            if c == "FNORM":
                continue
            if not np.array_equal(np.asarray(ho[t].data[c]), np.asarray(hm[t].data[c])):
                P.append(f"{t}.{c} differs between observed and model")
    pdf_err = 0.0
    for nm in PDF_NAMES:
        if not np.array_equal(ho[nm].data, hm[nm].data):
            P.append(f"{nm} differs between observed and model")
        d = ho[nm].data
        if not np.all(np.isfinite(d)) or np.any(d < 0):
            P.append(f"{nm} non-finite or negative")
        pdf_err = max(pdf_err, float(np.max(np.abs(d.reshape(n, -1).sum(1) - 1))))
    r["pdf_norm_max_err"] = pdf_err
    if pdf_err > 1e-9:
        P.append(f"PDF normalisation error {pdf_err:.2e}")
    # provenance
    M = ho["MEMBERS"].data
    inp, cl = np.asarray(M["INPUT"]), np.asarray(M["cluster"])
    kept, bid = np.asarray(M["BIN_KEPT"], bool), np.asarray(M["BIN_ID"])
    org = ho["ORG_PARAM"].data
    if np.unique(inp).size != len(org):
        P.append(f"{np.unique(inp).size} MEMBERS inputs vs {len(org)} ORG_PARAM rows")
    for i in np.unique(inp):
        if np.unique(cl[inp == i]).size != 1:
            P.append(f"input {i} in more than one cluster"); break
    for b in np.unique(bid[kept]):
        if np.unique(inp[kept & (bid == b)]).size != 1:
            P.append(f"kept bin {b} split over inputs"); break
    if np.any(np.asarray(org["cluster"])[inp] != cl):
        P.append("ORG_PARAM cluster disagrees with MEMBERS cluster")
    n_star = np.bincount(cl, minlength=n)
    n_inp = np.bincount(np.asarray(org["cluster"]), minlength=n)
    if not np.array_equal(np.bincount(inp, minlength=len(org)), np.asarray(org["N_ST"])):
        P.append("ORG_PARAM N_ST is not the number of member stars per input")
    nc = ho["NCONTRIB"].data
    ngap = int(ho[0].header.get("NGAPPX", 0))
    if nc.shape[1] != npx:
        P.append(f"NCONTRIB has {nc.shape[1]} pixels, SPECTRA {npx}")
    P += ncontrib_problems(nc, n_inp, ngap, int(ho[0].header.get("NGAPTPL", 0)), max_gap)
    r.update(stars_per_template=[int(n_star.min()), int(np.median(n_star)), int(n_star.max())],
             inputs_per_template=[int(n_inp.min()), int(np.median(n_inp)), int(n_inp.max())],
             templates_single_input=int((n_inp == 1).sum()),
             d46_filled_px=ngap, d46_templates=int(ho[0].header.get("NGAPTPL", 0)),
             ncontrib_min_over_grid=int(nc.min()), ncontrib_median=float(np.median(nc)),
             frac_pixels_ncontrib_lt2=float((nc < 2).mean()),
             n_stars=int(len(M)), n_inputs=int(len(org)),
             n_sparse_inputs=int(np.unique(inp[~kept]).size),
             a0_source={s: int(c) for s, c in zip(*np.unique(np.asarray(M["A0_SOURCE"]).astype(str), return_counts=True))}
             if "A0_SOURCE" in M.names else None,
             obs_minus_mod_rel_median=float(np.median(np.abs(so - sm) / np.abs(so).clip(1e-6))))
    return r, ho, hm


def _coverage_axes(ns):
    """2 x 3 grid at page width: five panels plus a legend/key panel (print-size fonts)."""
    fig, axs = plt.subplots(2, 3, figsize=(fs.PAGE_W, 4.9), sharex=True, sharey=True)
    return fig, axs.ravel()


def fig_coverage(hs, cand, out):
    ns = sorted(hs)
    M = hs[ns[0]][0]["MEMBERS"].data
    org = hs[ns[0]][0]["ORG_PARAM"].data
    kept = np.asarray(M["BIN_KEPT"], bool)
    sparse_inp = np.zeros(len(org), bool); sparse_inp[np.asarray(M["INPUT"])[~kept]] = True
    # review VAL-R3: the standard frames are display limits; count what falls outside them and add a
    # full-range abundance view covering every retained star, input and template
    allx = np.concatenate([np.asarray(M["FINAL_FEH"], float), np.asarray(org["MET"], float)]
                          + [np.asarray(hs[k][0]["PARAMETERS"].data["MET"], float) for k in ns])
    ally = np.concatenate([np.asarray(M["FINAL_ALPHAFE"], float), np.asarray(org["ALPHAM"], float)]
                          + [np.asarray(hs[k][0]["PARAMETERS"].data["ALPHAM"], float) for k in ns])
    pad = lambda v: (np.nanmin(v) - 0.05 * np.ptp(v[np.isfinite(v)]), np.nanmax(v) + 0.05 * np.ptp(v[np.isfinite(v)]))
    frames = {"coverage_teff_logg": ((4.65, 3.45), (9.0, -0.7)), "coverage_met_alpha": ((-3.2, 0.8), (-0.4, 0.8))}
    out_of_frame = {}
    for fn, (xc, yc, xs, ys) in {"coverage_teff_logg": ("TEFF", "LOGG", np.log10(np.asarray(M["FINAL_TEFF_K"], float)),
                                                        np.asarray(M["FINAL_LOGG"], float)),
                                 "coverage_met_alpha": ("MET", "ALPHAM", np.asarray(M["FINAL_FEH"], float),
                                                        np.asarray(M["FINAL_ALPHAFE"], float))}.items():
        (x0, x1), (y0, y1) = (sorted(frames[fn][0]), sorted(frames[fn][1]))
        outside = lambda x, y: int((~((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1))).sum())
        out_of_frame[fn] = {"member_stars": outside(xs, ys),
                            "stage1_inputs": outside(np.asarray(org[xc], float), np.asarray(org[yc], float)),
                            "templates": {int(k): outside(np.asarray(hs[k][0]["PARAMETERS"].data[xc], float),
                                                          np.asarray(hs[k][0]["PARAMETERS"].data[yc], float)) for k in ns}}
    for xc, yc, xl, yl, lims, fn in (("TEFF", "LOGG", r"log $T_{\rm eff}$ (K)", r"log $g$", frames["coverage_teff_logg"], "coverage_teff_logg"),
                                     ("MET", "ALPHAM", "[Fe/H]", r"[$\alpha$/Fe]", frames["coverage_met_alpha"], "coverage_met_alpha"),
                                     ("MET", "ALPHAM", "[Fe/H]", r"[$\alpha$/Fe]", (pad(allx), pad(ally)), "coverage_met_alpha_full")):
        fig, axs = _coverage_axes(ns)
        cx = np.log10(cand["FINAL_TEFF"]) if xc == "TEFF" else cand["FINAL_" + {"MET": "FEH"}[xc]]
        cy = cand["FINAL_LOGG"] if yc == "LOGG" else cand["FINAL_ALPHAFE"]
        ok = np.isfinite(cx) & np.isfinite(cy)
        ox, oy = np.asarray(org[xc]), np.asarray(org[yc])
        oof = out_of_frame.get(fn)
        for ax, ncl in zip(axs, ns):
            hb = ax.hexbin(cx[ok], cy[ok], gridsize=60, bins="log", cmap="Greys", mincnt=1, linewidths=0, zorder=0,
                           extent=(min(lims[0]), max(lims[0]), min(lims[1]), max(lims[1])))
            hb.set_clim(0.15, float(hb.get_array().max()))   # LogNorm: a single-star cell stays visible
            ax.scatter(ox[sparse_inp], oy[sparse_inp], s=1.2, c=fs.ORANGE, alpha=0.9, lw=0, zorder=1, rasterized=True)
            ax.scatter(ox[~sparse_inp], oy[~sparse_inp], s=1.2, c=fs.BLUE, alpha=0.9, lw=0, zorder=2, rasterized=True)
            p = hs[ncl][0]["PARAMETERS"].data
            ax.scatter(p[xc], p[yc], s=9 if ncl > 100 else 22, facecolor="none", edgecolor=fs.INK,
                       lw=0.6 if ncl > 100 else 0.9, zorder=3)
            if xc == "TEFF":
                ax.plot([COOL_GIANT[0], COOL_GIANT[0]], [lims[1][1], COOL_GIANT[1]], color=fs.PURPLE, lw=1.1, zorder=4)
                ax.plot([lims[0][1], COOL_GIANT[0]], [COOL_GIANT[1]] * 2, color=fs.PURPLE, lw=1.1, zorder=4)
                ax.text(COOL_GIANT[0] + 0.015, -0.35, "cool giants", color=fs.PURPLE, ha="right", va="top",
                        fontsize=7, fontweight="bold", zorder=5)
            ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1])
            txt = f"n = {ncl}"
            if oof and oof["member_stars"]:
                txt += f"\n{oof['templates'][ncl]} templates outside"
            fs.label_box(ax, 0.04, 0.96, txt, fontsize=7.5)
        for ax in axs[3:5]:
            ax.set_xlabel(xl)
        axs[2].tick_params(labelbottom=True); axs[2].set_xlabel(xl)
        axs[0].set_ylabel(yl); axs[3].set_ylabel(yl)
        key = axs[5]
        key.axis("off")
        h = [plt.Line2D([], [], ls="", marker="h", ms=7, mfc="0.6", mec="none", label="D-41 candidates (density)"),
             plt.Line2D([], [], ls="", marker="o", ms=4, mfc=fs.BLUE, mec="none", label="stage-1 bin inputs"),
             plt.Line2D([], [], ls="", marker="o", ms=4, mfc=fs.ORANGE, mec="none", label="sparse single-star inputs"),
             plt.Line2D([], [], ls="", marker="o", ms=6, mfc="none", mec=fs.INK, label="template labels")]
        if xc == "TEFF":
            h.append(plt.Line2D([], [], color=fs.PURPLE, lw=1.4, label="cool-giant region"))
        key.legend(handles=h, loc="center", frameon=False, fontsize=7.5, handletextpad=0.6, borderaxespad=0)
        if oof and oof["member_stars"]:
            key.text(0.5, 0.04, f"outside this frame: {oof['member_stars']:,} stars,\n"
                     f"{oof['stage1_inputs']} stage-1 inputs", transform=key.transAxes, ha="center", va="bottom",
                     fontsize=7)
        fig.tight_layout(pad=0.3, w_pad=0.4, h_pad=0.4)
        fig.savefig(out / f"{fn}.png", dpi=300); plt.close(fig)
    return out_of_frame


def fig_spectra(ho, hm, out, ncl):
    w = wave_of(ho)
    so, sm = ho["SPECTRA"].data, hm["SPECTRA"].data
    p = ho["PARAMETERS"].data
    order = np.argsort(p["TEFF"])[::-1]
    pick = order[np.linspace(0, len(order) - 1, min(8, len(order))).astype(int)]
    fig, axs = plt.subplots(len(pick), 1, figsize=(fs.PAGE_W, 0.95 * len(pick) + 0.5), sharex=True, squeeze=False)
    for ax, t in zip(axs[:, 0], pick[::-1]):          # coolest at the top, as before
        s = np.nanmedian(so[t][(w >= 5450) & (w <= 5550)]) or 1
        ax.plot(w, so[t] / s, color=fs.OBS, lw=0.5, label="observed")
        ax.plot(w, sm[t] / s, color=fs.MOD, lw=0.5, label="model", alpha=0.9)
        lo, hi = np.nanpercentile(np.r_[so[t], sm[t]] / s, [0.2, 99.8])
        ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.30 * (hi - lo))
        fs.label_box(ax, 0.01, 0.95, f"#{t}:  {10 ** p['TEFF'][t]:.0f} K,  log g {p['LOGG'][t]:.2f},  "
                     f"[Fe/H] {p['MET'][t]:+.2f}", fontsize=7)
        ax.tick_params(labelsize=6.5)
    axs[0, 0].legend(loc="upper right", ncol=2, fontsize=7, borderaxespad=0.3)
    axs[0, 0].set_xlim(w[0], w[-1])
    axs[-1, 0].set_xlabel("rest-frame air wavelength (Å)")
    fig.supylabel("flux / median(5450–5550 Å)", fontsize=8, x=0.005)
    fig.tight_layout(pad=0.3, h_pad=0.15)
    fig.savefig(out / f"spectra_cl{ncl}.png", dpi=300); plt.close(fig)


def fig_residuals(hs, out):
    ns = sorted(hs)
    fig, axs = plt.subplots(len(ns), 1, figsize=(fs.PAGE_W, 1.15 * len(ns) + 0.45), sharex=True, squeeze=False)
    stats = {}
    for ax, ncl in zip(axs[:, 0], ns):
        ho, hm = hs[ncl]
        w = wave_of(ho)
        so, sm, eo = ho["SPECTRA"].data, hm["SPECTRA"].data, ho["ERROR"].data
        rel = (so - sm) / np.where(np.abs(so) > 0, so, np.nan)
        q = np.nanpercentile(rel, [16, 50, 84], axis=0)
        ax.fill_between(w, q[0], q[2], color=fs.SKY, alpha=0.75, lw=0, label="16th–84th percentile over templates")
        ax.plot(w, q[1], color=fs.INK, lw=0.45, label="median")
        ax.axhline(0, color=fs.VERMILLION, lw=0.7)
        ax.set_ylim(-0.25, 0.25); ax.set_yticks([-0.2, -0.1, 0, 0.1, 0.2])
        fs.label_box(ax, 0.008, 0.93, f"n = {ncl}", fontsize=7.5)
        stats[ncl] = {"median_abs_rel": float(np.nanmedian(np.abs(rel))),
                      "median_rel_by_window": {f"{a}-{b}": float(np.nanmedian(rel[:, (w >= a) & (w < b)]))
                                               for a, b in ((3600, 4500), (4500, 6000), (6000, 7600), (7600, 9900))},
                      "median_err_over_flux": float(np.nanmedian(eo / np.abs(so).clip(1e-6)))}
    axs[0, 0].legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2, frameon=False, borderaxespad=0)
    axs[-1, 0].set_xlabel("rest-frame air wavelength (Å)")
    axs[0, 0].set_xlim(3550, 9900)
    fig.supylabel("(observed − model) / observed", fontsize=8, x=0.005)
    fig.tight_layout(pad=0.3, h_pad=0.15)
    fig.savefig(out / "residuals_obs_minus_model.png", dpi=300); plt.close(fig)
    return stats


PDF_AXIS = {"TEFF": r"log $T_{\rm eff}$", "LOGG": r"log $g$", "MET": "[Fe/H]", "ALPHAM": r"[$\alpha$/Fe]"}


def fig_pdfs(ho, out, ncl, lims=lib.DESI_PDF_LIMITS):
    from matplotlib.colors import PowerNorm
    import matplotlib.patheffects as pe
    p = ho["PARAMETERS"].data
    order = np.argsort(p["TEFF"])
    pick = order[np.linspace(0, len(order) - 1, min(4, len(order))).astype(int)]
    ncol = len(pick) + 1
    fig, axs = plt.subplots(2, ncol, figsize=(fs.PAGE_W, 3.2), squeeze=False)
    cmap = fs.white_magma()
    for row, (nm, xc, yc) in enumerate((("PDF_TEFF_LOGG", "TEFF", "LOGG"), ("PDF_MET_ALPHAM", "MET", "ALPHAM"))):
        cube = ho[nm].data
        ext = (lims[xc][0], lims[xc][1], lims[yc][0], lims[yc][1])
        for col, (img, ttl) in enumerate([(cube.sum(0), f"all {ncl} templates")] +
                                         [(cube[t], f"template #{t}") for t in pick]):
            ax = axs[row, col]
            ax.imshow(img, origin="lower", extent=ext, aspect="auto", cmap=cmap,
                      norm=PowerNorm(0.5, vmin=0, vmax=float(img.max()) or 1), interpolation="nearest")
            if col:
                ax.plot(p[xc][pick[col - 1]], p[yc][pick[col - 1]], "+", color=fs.BLUE, ms=7, mew=1.3,
                        path_effects=[pe.Stroke(linewidth=2.6, foreground="white"), pe.Normal()])
            if row == 0:
                ax.set_title(ttl, fontsize=7.5, pad=3)
            ax.set_xlabel(PDF_AXIS[xc], fontsize=7.5, labelpad=1)
            if col == 0:
                ax.set_ylabel(PDF_AXIS[yc], fontsize=7.5, labelpad=1)
            else:
                ax.tick_params(labelleft=False)
            ax.tick_params(labelsize=6.5, length=2.5)
            if xc == "TEFF":
                ax.invert_xaxis(); ax.invert_yaxis()
    fig.tight_layout(pad=0.3, w_pad=0.3, h_pad=0.5)
    fig.savefig(out / f"pdfs_cl{ncl}.png", dpi=300); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lib-dir", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-clusters", type=int, nargs="+", default=[4, 12, 36, 108, 342])
    ap.add_argument("--manifest", default=str(MANIFEST),
                    help="intended manifest; MEMBERS must equal it (subset for SMOKE products)")
    ap.add_argument("--candidates", default=str(CANDIDATES), help="candidate table for the coverage figure")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ref_names = [x.name for x in fits.open(REF)]
    rep, hs = {"libraries": {}, "problems": []}, {}
    for ncl in a.n_clusters:
        po = Path(a.lib_dir) / f"desi-{a.label}-obs-cl-{ncl}.fits"
        pm_ = Path(a.lib_dir) / f"desi-{a.label}-mod-cl-{ncl}.fits"
        if not (po.exists() and pm_.exists()):
            rep["problems"].append(f"n={ncl}: missing {po.name} or {pm_.name}")
            continue
        r, ho, hm = check_pair(po, pm_, ref_names, gap_limit(a.label, ncl))
        rep["libraries"][ncl] = r
        rep["problems"] += [f"n={ncl}: {x}" for x in r["problems"]]
        hs[ncl] = (ho, hm)
    if hs:
        import pyarrow.parquet as pq
        pairs = {k: np.column_stack([np.asarray(hs[k][0]["MEMBERS"].data["STAR_ID"]),
                                     np.asarray(hs[k][0]["MEMBERS"].data["TARGETID"])]) for k in sorted(hs)}
        h0 = hs[sorted(hs)[0]][0][0].header
        smoke, sparse = bool(h0.get("SMOKE", False)), bool(h0.get("SPARSE", True))
        mt = pq.read_table(a.manifest, columns=["STAR_ID", "TARGETID", "BIN_KEPT"]).to_pydict()
        mk = np.ones(len(mt["STAR_ID"]), bool) if sparse else np.asarray(mt["BIN_KEPT"], bool)
        man_pairs = np.column_stack([np.asarray(mt["STAR_ID"]), np.asarray(mt["TARGETID"])])[mk]
        sp, info = star_set_problems(pairs, man_pairs, smoke)
        rep["problems"] += sp
        rep["same_star_set_all_n"] = not any("source set differs" in x or "duplicated" in x for x in sp)
        rep["members_vs_manifest"] = {"manifest": a.manifest, "smoke": smoke, "sparse": sparse,
                                      "n_manifest_sources": int(len(man_pairs)), **info}
        cand = {k: np.asarray(v, float) for k, v in pq.read_table(
            a.candidates, columns=["FINAL_TEFF", "FINAL_LOGG", "FINAL_FEH", "FINAL_ALPHAFE"]).to_pydict().items()}
        rep["coverage_out_of_frame"] = fig_coverage(hs, cand, out)
        mid = 12 if 12 in hs else sorted(hs)[0]
        fig_spectra(*hs[mid], out, mid)
        rep["residuals"] = fig_residuals(hs, out)
        for ncl in sorted(hs):
            fig_pdfs(hs[ncl][0], out, ncl)
        # coverage counts in the cool-giant region
        org = hs[sorted(hs)[0]][0]["ORG_PARAM"].data
        g_in = (np.asarray(org["TEFF"]) < COOL_GIANT[0]) & (np.asarray(org["LOGG"]) < COOL_GIANT[1])
        rep["cool_giant_inputs"] = int(g_in.sum())
        rep["cool_giant_templates"] = {int(k): int(((hs[k][0]["PARAMETERS"].data["TEFF"] < COOL_GIANT[0]) &
                                                    (hs[k][0]["PARAMETERS"].data["LOGG"] < COOL_GIANT[1])).sum())
                                       for k in sorted(hs)}
    (out / "validation.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "libraries"}, indent=1))
    for k, v in rep["libraries"].items():
        print(k, {kk: vv for kk, vv in v.items() if kk not in ("files", "problems")})
    return 1 if rep["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
