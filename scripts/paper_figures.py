#!/usr/bin/env python
"""Article figures (RMxAA) with one density colour map and one normalisation per figure.

Presentation only: reads the recorded D-48 libraries, the candidate manifest and the selection flags.  Nothing is
rebuilt, refitted, reselected or validated.  Density maps use plasma (empty cells white, dark = low, yellow = high):
  coverage  candidate counts, LogNorm(1, common maximum of both label planes), one colour bar per figure
  pdfs      each panel divided by its own peak (below 1 % of it: white), PowerNorm(0.5, 0, 1), one shared colour bar
  corner    star counts, LogNorm(1, common maximum over all twelve panels), one colour bar
Same style as the articles of the LVM-DAP (D-65): text of 20 pt on a canvas of 14.4 in, twice the printed width, plasma for
one-sided quantities, coolwarm for differences, and one pastel palette for points and lines.
Labels use the article's wording instead of the internal decision codes.

  python -I scripts/paper_figures.py --out <dir> [--only workflow corner ...]
"""
import os
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                              # noqa: E402
import matplotlib.patheffects as pe                          # noqa: E402
from astropy.io import fits                                  # noqa: E402
from matplotlib.colors import LogNorm, PowerNorm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from desi_lvm_rsp import figstyle as fs, library as lib      # noqa: E402

# Palette of the articles of the LVM-DAP; set here, so that the notebooks keep their own colours
fs.BLUE = fs.SKY = fs.OBS = "#4F9BD9"
fs.VERMILLION = fs.MOD = "#F0705A"
fs.GREEN, fs.ORANGE, fs.PURPLE, fs.LIGHT = "#4DB37E", "#F2B134", "#A97FD1", "#D9DCE0"
LIB, LABEL = ROOT / "data/processed/two_stage_d48", "d48ts"          # --lib-dir, --label
CAND = ROOT / "data/interim/desi_dr1_quality_selected_d41.parquet"
W2, W1 = 14.4, 7.0            # canvas widths (in) for full-page and one-column figures, twice the printed size
FS, TS = 20, 20               # labels/legends and tick labels (pt)
NS = (4, 12, 36, 108, 342)
SPN = 12                      # library shown in the figure of spectra (--spectra-n)
COOL_GIANT = (np.log10(5000.0), 3.5)
AX = {"TEFF": r"log ($T_{\rm eff}$/K)", "LOGG": r"log $g$", "MET": "[Fe/H]", "ALPHAM": r"[$\alpha$/Fe]"}
HALO = [pe.Stroke(linewidth=2.2, foreground="white"), pe.Normal()]



CMAP = "plasma"


def style():
    fs.apply(FS)
    plt.rcParams.update({"xtick.labelsize": TS, "ytick.labelsize": TS, "legend.fontsize": FS, "axes.linewidth": 1.4,
                         "xtick.major.width": 1.4, "ytick.major.width": 1.4, "xtick.major.size": 7,
                         "ytick.major.size": 7, "lines.linewidth": 2.0, "legend.handletextpad": 0.5, "legend.frameon": False,
                         "savefig.bbox": None, "xtick.major.pad": 7})


def label(ax, x, y, text, **k):
    return ax.text(x, y, text, transform=ax.transAxes, va="top", zorder=10,
                   bbox=dict(fc="white", ec="none", alpha=0.85, pad=3), **k)


def libs():
    return {n: (fits.open(LIB / f"desi-{LABEL}-obs-cl-{n}.fits"), fits.open(LIB / f"desi-{LABEL}-mod-cl-{n}.fits")) for n in NS}


def coverage(out):
    import pyarrow.parquet as pq
    hs = libs(); h0 = hs[4][0]
    c = {k: np.asarray(v, float) for k, v in pq.read_table(
        CAND, columns=["FINAL_TEFF", "FINAL_LOGG", "FINAL_FEH", "FINAL_ALPHAFE"]).to_pydict().items()}
    M, org = h0["MEMBERS"].data, h0["ORG_PARAM"].data
    sparse = np.zeros(len(org), bool); sparse[np.asarray(M["INPUT"])[~np.asarray(M["BIN_KEPT"], bool)]] = True

    def full(col, star):                                     # full range of stars, inputs and templates
        v = np.concatenate([np.asarray(M[star], float), np.asarray(org[col], float)]
                           + [np.asarray(hs[n][0]["PARAMETERS"].data[col], float) for n in NS])
        return np.nanmin(v) - 0.05 * np.ptp(v), np.nanmax(v) + 0.05 * np.ptp(v)
    planes = {"coverage_teff_logg": ("TEFF", "LOGG", np.log10(c["FINAL_TEFF"]), c["FINAL_LOGG"], (4.65, 3.45), (9.0, -0.7)),
              "coverage_met_alpha": ("MET", "ALPHAM", c["FINAL_FEH"], c["FINAL_ALPHAFE"],
                                     full("MET", "FINAL_FEH"), full("ALPHAM", "FINAL_ALPHAFE"))}
    hist = {}
    for k, (xc, yc, x, y, xl, yl) in planes.items():
        ex, ey = np.linspace(min(xl), max(xl), 91), np.linspace(min(yl), max(yl), 81)
        ok = np.isfinite(x) & np.isfinite(y)
        hist[k] = (ex, ey, np.histogram2d(x[ok], y[ok], bins=[ex, ey])[0])
    norm = LogNorm(1, max(h[2].max() for h in hist.values()))
    for k, (xc, yc, _, _, xl, yl) in planes.items():
        ex, ey, H = hist[k]
        fig, axs = plt.subplots(2, 3, figsize=(W2, 10.4), sharex=True, sharey=True)
        axs = axs.ravel()
        for ax, n in zip(axs, NS):
            im = ax.pcolormesh(ex, ey, np.ma.masked_equal(H.T, 0), cmap=CMAP, norm=norm, rasterized=True)
            for sel, col, s in ((sparse, fs.GREEN, 5), (~sparse, fs.SKY, 5)):
                ax.scatter(org[xc][sel], org[yc][sel], s=s, c=col, lw=0, rasterized=True, zorder=2)
            p = hs[n][0]["PARAMETERS"].data
            big = n <= 36
            ax.scatter(p[xc], p[yc], s=95 if big else 38, facecolor="none", edgecolor="white", lw=4.0 if big else 2.6, zorder=3)
            ax.scatter(p[xc], p[yc], s=95 if big else 38, facecolor="none", edgecolor=fs.INK, lw=1.9 if big else 1.2, zorder=4)
            if xc == "TEFF":
                ax.plot([COOL_GIANT[0]] * 2 + [xl[1]], [yl[1]] + [COOL_GIANT[1]] * 2, color=fs.INK, lw=1.8, ls="--", zorder=5)
            ax.set_xlim(*xl); ax.set_ylim(*yl)
            label(ax, 0.04, 0.96 if xc == "TEFF" else 0.13, f"n = {n}", fontsize=FS)
        for i in (2, 3, 4):
            axs[i].tick_params(labelbottom=True); axs[i].set_xlabel(AX[xc])
        axs[0].set_ylabel(AX[yc]); axs[3].set_ylabel(AX[yc])
        key = axs[5]; key.axis("off")
        L = lambda **k_: plt.Line2D([], [], **k_)
        h = [L(ls="", marker="o", ms=9, mfc=fs.SKY, mec="none", label="bin averages"),
             L(ls="", marker="o", ms=9, mfc=fs.GREEN, mec="none", label="individual stars"),
             L(ls="", marker="o", ms=11, mfc="none", mec=fs.INK, label="templates")]
        if xc == "TEFF":
            h.append(L(color=fs.INK, lw=1.8, ls="--", label="cool-giant region"))
        key.legend(handles=h, loc="upper center", frameon=False, borderaxespad=0)
        fig.tight_layout(pad=0.3, w_pad=0.4, h_pad=0.4)
        b = key.get_position()
        cax = fig.add_axes([b.x0 + 0.03, b.y0 + 0.085, b.width - 0.06, 0.022])
        fig.colorbar(im, cax=cax, orientation="horizontal").set_label("candidate stars per cell")
        fig.savefig(out / f"{k}.pdf", dpi=300); plt.close(fig)


def pdfs(out):
    n = 342
    ho = fits.open(LIB / f"desi-{LABEL}-obs-cl-{n}.fits"); p = ho["PARAMETERS"].data
    order = np.argsort(p["TEFF"]); pick = order[np.linspace(0, len(order) - 1, 4).astype(int)]
    lims = lib.DESI_PDF_LIMITS
    fig, axs = plt.subplots(2, 5, figsize=(W2, 7.6))
    for row, (nm, xc, yc) in enumerate((("PDF_TEFF_LOGG", "TEFF", "LOGG"), ("PDF_MET_ALPHAM", "MET", "ALPHAM"))):
        cube = ho[nm].data
        for col, t in enumerate([None, *pick]):
            ax = axs[row, col]; img = cube.sum(0) if t is None else cube[t]
            im = ax.imshow(np.ma.masked_less(img / img.max(), 0.01), origin="lower", extent=(*lims[xc], *lims[yc]), aspect="auto",
                           cmap=CMAP, norm=PowerNorm(0.5, 0, 1), interpolation="nearest")
            if t is not None:
                ax.plot(p[xc][t], p[yc][t], "+", color=fs.INK, ms=17, mew=2.8, path_effects=HALO)
            if row == 0:
                ax.set_title(f"all {n} templates" if t is None else f"{10 ** p['TEFF'][t]:.0f} K", fontsize=FS, pad=6)
                ax.invert_xaxis(); ax.invert_yaxis()
            ax.set_xlabel(AX[xc], labelpad=2)
            if col == 0:
                ax.set_ylabel(AX[yc], labelpad=2)
            else:
                ax.tick_params(labelleft=False)
            ax.set_xticks([4.0, 3.5] if xc == "TEFF" else [-3, -1])
    fig.tight_layout(pad=0.3, w_pad=0.4, h_pad=0.8, rect=(0, 0, 0.90, 1))
    cax = fig.add_axes([0.912, 0.13, 0.013, 0.80])
    cb = fig.colorbar(im, cax=cax, ticks=[0, 0.05, 0.2, 0.5, 1]); cb.set_label("relative density", labelpad=2)
    cax.set_yticklabels(["0", "0.05", "0.2", "0.5", "1"])
    fig.savefig(out / "template_pdfs.pdf", dpi=300); plt.close(fig)


def corner(out):
    import yaml
    import plot_selection_coverage as psc; style()
    from desi_lvm_rsp import catalog as cat, coverage as cov, quality_selection as qs
    qc = qs.QualityConfig.from_config(yaml.safe_load(open(ROOT / "config/project.yaml"))["selection"])
    sn, _ = cat.read_manifest(psc.SN); fl, prov = cat.read_manifest(psc.FLAGS)
    if not np.array_equal(np.asarray(sn["MWSALL_ROW"]), np.asarray(fl["MWSALL_ROW"])):
        raise SystemExit("flags are not row-aligned with the S/N-selected manifest")
    X = cov.dims_array(qs.final_parameters(sn, np.asarray(fl["REGIME"]).astype(str), qc), "FINAL")
    names = ("S/N selection", "+ quality", "+ Gaia", "+ RVS–SP agreement")
    st = [(nm, X[m]) for nm, (_, m) in zip(names, psc.stages_from_flags(fl, prov))]
    e = cov._edges(st[0][1]); nd = len(cov.DIMS); H = {}
    for i in range(nd):
        for j in range(nd):
            if i != j:
                x = st[-1 if i > j else 0][1]; ok = np.isfinite(x[:, j]) & np.isfinite(x[:, i])
                H[i, j] = np.histogram2d(x[ok, j], x[ok, i], bins=[e[j], e[i]])[0]
    norm = LogNorm(1, max(h.max() for h in H.values()))
    lab = [AX["TEFF"], AX["LOGG"], AX["MET"], AX["ALPHAM"]]
    fig, ax = plt.subplots(nd, nd, figsize=(W2, W2 * 0.95))
    for i in range(nd):
        for j in range(nd):
            a = ax[i, j]
            if i == j:
                for (nm, x), col in zip(st, ("#9AA0A6", fs.ORANGE, fs.BLUE, fs.VERMILLION)):
                    v = x[:, i][np.isfinite(x[:, i])]
                    a.hist(v, bins=e[i], histtype="step", log=True, color=col, lw=2.4, label=f"{nm} ({len(x):,})")
                a.set_xlim(e[i][0], e[i][-1]); a.set_yticks([1e1, 1e3, 1e5]); a.tick_params(labelleft=False, labelright=True)
            else:
                im = a.pcolormesh(e[j], e[i], np.ma.masked_equal(H[i, j].T, 0), norm=norm, cmap=CMAP, rasterized=True)
                a.set_xlim(e[j][0], e[j][-1]); a.set_ylim(e[i][0], e[i][-1])
                if j > 0:
                    a.tick_params(labelleft=False)
            if i < nd - 1:
                a.tick_params(labelbottom=False)
            else:
                a.set_xlabel(lab[j])
            if j == 0 and i > 0:
                a.set_ylabel(lab[i])
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 0.90, 0.92), pad=0.3, w_pad=0.5, h_pad=0.5)
    cax = fig.add_axes([0.915, 0.08, 0.016, 0.80]); fig.colorbar(im, cax=cax).set_label("stars per cell")
    fig.savefig(out / "selection_coverage.pdf", dpi=300); plt.close(fig)


def spectra(out):
    import validate_two_stage as v; style()              # its import resets the figure style
    ho, hm = (fits.open(LIB / f"desi-{LABEL}-{s}-cl-{SPN}.fits") for s in ("obs", "mod"))
    w = v.wave_of(ho); so, sm, p = ho["SPECTRA"].data, hm["SPECTRA"].data, ho["PARAMETERS"].data
    order = np.argsort(p["TEFF"])[::-1]; pick = order[np.linspace(0, len(order) - 1, 8).astype(int)][::-1]
    fig, axs = plt.subplots(8, 1, figsize=(W2, 18.5), sharex=True)
    for ax, t in zip(axs, pick):
        s = np.nanmedian(so[t][(w >= 5450) & (w <= 5550)]) or 1
        ax.plot(w, so[t] / s, color=fs.OBS, lw=0.9, label="observed", rasterized=True)
        ax.plot(w, sm[t] / s, color=fs.MOD, lw=0.9, label="model", alpha=0.9, rasterized=True)
        lo, hi = np.nanpercentile(np.r_[so[t], sm[t]] / s, [0.2, 99.8])
        ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.45 * (hi - lo)); ax.locator_params(axis="y", nbins=4)
        cool = p["TEFF"][t] < np.log10(4000)             # keep the label clear of the curve
        label(ax, 0.01 if cool else 0.99, 0.93, f"{10 ** p['TEFF'][t]:.0f} K,  log g = {p['LOGG'][t]:.2f},  "
                     f"[Fe/H] = {p['MET'][t]:+.2f}", fontsize=TS, ha="left" if cool else "right")
    h, l = axs[0].get_legend_handles_labels()
    leg = fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.53, 1.0))
    for x in leg.get_lines():
        x.set_linewidth(4)
    axs[0].set_xlim(w[0], w[-1]); axs[-1].set_xlabel("rest-frame wavelength in air (Å)")
    fig.supylabel("normalized flux", fontsize=FS, x=0.004)
    fig.tight_layout(pad=0.4, h_pad=0.25, rect=(0.012, 0, 1, 0.975))
    fig.savefig(out / "template_spectra.pdf", dpi=300); plt.close(fig)


def residuals(out):
    import validate_two_stage as v; style()              # its import resets the figure style
    fig, axs = plt.subplots(5, 1, figsize=(W2, 13.5), sharex=True)
    for ax, (n, (ho, hm)) in zip(axs, libs().items()):
        w = v.wave_of(ho); so, sm = ho["SPECTRA"].data, hm["SPECTRA"].data
        q = np.nanpercentile((so - sm) / np.where(np.abs(so) > 0, so, np.nan), [16, 50, 84], axis=0)
        ax.fill_between(w, q[0], q[2], color=fs.SKY, alpha=0.75, lw=0, label="16th–84th percentiles", rasterized=True)
        ax.plot(w, q[1], color=fs.INK, lw=0.9, label="median", rasterized=True)
        ax.axhline(0, color=fs.VERMILLION, lw=1.4)
        ax.set_ylim(-0.25, 0.25); ax.set_yticks([-0.2, 0, 0.2]); ax.set_xlim(3550, 9900)
        label(ax, 0.985, 0.93, f"n = {n}", fontsize=FS, ha="right")
    axs[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, borderaxespad=0.1)
    axs[-1].set_xlabel("rest-frame wavelength in air (Å)")
    fig.supylabel("(observed − model) / observed", fontsize=FS, x=0.004)
    fig.tight_layout(pad=0.4, h_pad=0.25, rect=(0.012, 0, 1, 1))
    fig.savefig(out / "paired_residuals.pdf", dpi=300); plt.close(fig)


def workflow(out):
    steps = ["6,372,607 catalogue rows\n1,143,933 after S/N selection\n707,696 candidates",
             "Ten stars of highest blue S/N per bin,\nplus all stars in sparse bins: 21,908 stars",
             "Exclude 664 stars with Hα emission: 21,244 stars",
             "2425 bin averages (19,080 stars) + 2164 individual stars\n= 4589 input spectra",
             "Spectral clustering: 4, 12, 36, 108 and 342 templates,\neach with an observed and a model version"]
    if LABEL == "d56ts":
        steps[2] = "Exclude 663 stars with Hα emission, add the next in rank (226 stars)\nand 113 luminous hot stars: 21,584 stars"
        steps[3] = "2429 bin averages (19,322 stars) + 2262 individual stars\n= 4691 input spectra"
    if LABEL == "d57ts":
        steps[2] = "Exclude 663 stars with Hα emission, add the next in rank (226 stars)\nand 784 hot stars of normal gravity: 22,255 stars"
        steps[3] = "2484 bin averages (19,555 stars) + 2700 individual stars\n= 5184 input spectra"
    if LABEL == "d60ts":
        steps[2] = "Exclude 663 stars with Hα emission, add the next in rank (226 stars),\n784 hot stars of normal gravity and 351 cool giants: 22,600 stars"
        steps[3] = "2529 bin averages (19,839 stars) + 2761 individual stars\n= 5290 input spectra"
    fig, ax = plt.subplots(figsize=(W2, 7.4)); fig.subplots_adjust(0, 0, 1, 1)
    ax.axis("off"); ax.set(xlim=(0, 1), ylim=(0, 1))
    y = (0.88, 0.66, 0.485, 0.31, 0.09); half = (0.095, 0.07, 0.07 if LABEL in ("d56ts", "d57ts", "d60ts") else 0.045, 0.07, 0.07)
    for yy, s, c in zip(y, steps, (fs.GREY, fs.GREY, fs.VERMILLION, fs.GREY, fs.BLUE)):
        ax.text(0.5, yy, s, ha="center", va="center", fontsize=FS, linespacing=1.3,
                bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=c, lw=2.2))
    for i in range(4):
        ax.annotate("", xy=(0.5, y[i + 1] + half[i + 1]), xytext=(0.5, y[i] - half[i]),
                    arrowprops=dict(arrowstyle="-|>", color=fs.INK, lw=2, mutation_scale=22, shrinkA=0, shrinkB=0))
    fig.savefig(out / "workflow.pdf"); plt.close(fig)


def extinction(out):
    rows = list(csv.DictReader((ROOT / "manuscript/figure_data/extinction_summary.csv").open()))
    a = [r for r in rows if r["series"] == "high_latitude_within_200pc"]
    b = [r for r in rows if r["series"].startswith("supported_cool_manifest")]
    fig, ax = plt.subplots(1, 2, figsize=(W2, 5.6), gridspec_kw={"width_ratios": (1.35, 1)})
    ax[0].plot([float(r["teff_mid_k"]) for r in a], [float(r["a0_mag"]) for r in a], "o-", color=fs.BLUE, ms=10, lw=2.6)
    ax[0].set(xlabel=r"$T_{\rm eff}$ (K)", ylabel=r"median GSP-Phot $A_0$ (mag)", ylim=(0, 0.85))
    ax[1].bar([0, 1], [float(r["a0_mag"]) for r in b], color=[fs.VERMILLION, fs.BLUE], width=0.55)
    ax[1].set_xticks([0, 1], ["GSP-Phot", "neighbours"]); ax[1].set(ylabel=r"median $A_0$ (mag)", ylim=(0, 0.5), xlim=(-0.6, 1.6))
    for i, r in enumerate(b):
        ax[1].text(i, float(r["a0_mag"]) + 0.012, r["a0_mag"], ha="center", va="bottom", fontsize=FS)
    fig.tight_layout(pad=0.4, w_pad=2); fig.savefig(out / "extinction_summary.pdf"); plt.close(fig)


def cap(out):
    r = list(csv.DictReader((ROOT / "manuscript/figure_data/capped_bin_counts_2026_11_17.csv").open()))
    occ, sel = (np.array([int(x[k]) for x in r]) for k in ("candidate_stars", "retained_stars"))
    if len(occ) != 2444 or sel.sum() != 19631 or not np.array_equal(sel, np.minimum(occ, 10)):
        raise SystemExit("recorded bin counts do not reproduce the ten-star limit")
    fig, ax = plt.subplots(1, 2, figsize=(W2, 6)); e = np.geomspace(2.5, occ.max() * 1.05, 30)
    ax[0].hist(occ, bins=e, histtype="step", lw=2.8, color=fs.BLUE, label="candidates")
    ax[0].hist(sel, bins=e, histtype="step", lw=2.8, color=fs.VERMILLION, label="kept")
    ax[0].set(xscale="log", xlabel="stars per bin", ylabel="number of bins"); ax[0].legend(loc="upper right")
    ax[1].scatter(occ, sel / occ, s=22, color=fs.BLUE, alpha=0.5, lw=0, rasterized=True)
    ax[1].set(xscale="log", yscale="log", xlabel="candidates per bin", ylabel="fraction kept")
    for x in ax:
        x.axvline(10, color=fs.GREY, ls=":", lw=2)
    fig.tight_layout(pad=0.4, w_pad=2); fig.savefig(out / "cap_sampling.pdf", dpi=300); plt.close(fig)


def resolution(out):
    """Relabelled redraw of reports/07_resolution (same inputs); stops if the recorded numbers are not reproduced."""
    import json
    import tempfile
    sys.path.insert(0, str(ROOT / "reports/evidence/probes"))
    import resolution_compare as rc
    ref = json.loads((ROOT / "reports/07_resolution/07_resolution_compare.json").read_text())

    def plot(w, mean, rms, eff, L, lw, sci, spec, _):
        fig, ax = plt.subplots(figsize=(W1, 8.8))
        ax.plot(w, np.nanmedian(mean, 0), color=fs.BLUE, lw=2.4, label="templates, native")
        ax.plot(w, np.nanmedian(eff, 0), color=fs.VERMILLION, lw=2.4, label="templates, with resampling")
        for sp, ls in ((1, ":"), (2, "--"), (3, "-.")):
            ax.plot(lw, np.nanmedian(L[sci & (spec == sp)], 0), color=fs.INK, lw=1.8, ls=ls, label=f"LVM spectrograph {sp}")
        ax.set(xlim=(3600, 9800), ylim=(0.5, 0.9), xlabel="wavelength (Å)", ylabel=r"Gaussian width $\sigma$ (Å)")
        fig.legend(loc="lower center", ncol=1, frameon=False)
        fig.tight_layout(pad=0.4, rect=(0, 0.27, 1, 1)); fig.savefig(out / "resolution.pdf"); plt.close(fig)
    rc.plot = plot
    with tempfile.TemporaryDirectory() as d:
        rc.main(ROOT / ref["library"], ref["lvm_sframe"], d)
        new = json.loads((Path(d) / "07_resolution_compare.json").read_text())
    if new["windows"] != ref["windows"]:
        raise SystemExit("recorded resolution numbers not reproduced")


def extinction_slope(out):
    import json
    r = json.loads((ROOT / "reports/26_within_bin_extinction/26_within_bin_extinction.json").read_text()); r.pop("4500-10000")
    x = np.arange(len(r)); lab = [k.replace("-", "–") for k in r]
    fig, ax = plt.subplots(figsize=(W1, 6.2))
    for dx, k, c, m, l in ((-0.1, "f_ols", fs.VERMILLION, "s", "star's own $A_0$"), (0.1, "f_iv", fs.BLUE, "o", "with neighbours")):
        ax.errorbar(x + dx, [v[k] for v in r.values()], [v[k + "_err"] for v in r.values()], fmt=m, color=c, ms=11, lw=2.4, label=l)
    ax.axhline(1, color=fs.INK, lw=1.8, ls="--")
    ax.set_xticks(x, lab, rotation=45, ha="right"); ax.set(xlabel=r"$T_{\rm eff}$ (K)", ylabel="fraction $f$ of the correction", ylim=(0.4, 1.4))
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout(pad=0.4); fig.savefig(out / "extinction_slope.pdf"); plt.close(fig)


def hot_stars(out):
    """D-56: sequence of the admitted hot stars at 4000-5030 A, ordered by adopted temperature."""
    import pandas as pd
    R = ROOT / "reports/31_desi_hot_stars"
    m = pd.read_parquet(ROOT / "data/interim/desi_dr1_hot_d56_members.parquet").set_index("MWSALL_ROW")
    c = pd.read_csv(R / "classes.csv").set_index("MWSALL_ROW").loc[m.index]
    z = np.load(R / "spectra_1A.npz"); col = {int(s): k for k, s in enumerate(z["ids"])}
    from desi_lvm_rsp.preprocess import vac_to_air
    w, F = vac_to_air(np.arange(3700, 7000, 1.0)), z["F"].astype(float)          # saved on a vacuum grid

    def cont(y, h=100):                                      # running 80th percentile, as in reports/31
        k = np.arange(0, y.size, 40)
        return y / np.interp(np.arange(y.size), k, [np.nanpercentile(y[max(0, i - h):i + h], 80) for i in k])
    m["sid"] = c.STAR_ID; m["He"] = c.He; m = m.sort_values("FINAL_TEFF")
    q = m[(m.He == "clear") & (m.SN_B > 100) | (m.FINAL_TEFF < 13000) & (m.SN_B > 100)]
    pick = q.iloc[np.linspace(0, len(q) - 1, 7).astype(int)]
    fig, ax = plt.subplots(figsize=(W2, 11)); s = (w > 4000) & (w < 5030)
    for k, (_, r) in enumerate(pick.iterrows()):
        f = cont(F[col[int(r.sid)]])[s]; ax.plot(w[s], f + 0.55 * k, color=fs.INK, lw=1.3)
        ax.text(5036, 1 + 0.55 * k, f"{r.FINAL_TEFF:.0f} K", va="center", fontsize=FS)
    for l, nm in ((4026.2, "He I"), (4101.7, r"H$\delta$"), (4340.5, r"H$\gamma$"), (4387.9, "He I"), (4471.5, "He I"), (4685.7, "He II"), (4861.3, r"H$\beta$"), (4921.9, "He I")):
        ax.axvline(l, color=fs.BLUE if nm.startswith("He") else fs.GREY, ls=":", lw=1.6, zorder=0)
        ax.text(l, 1.01, nm, transform=ax.get_xaxis_transform(), ha="left", va="bottom", rotation=60, fontsize=TS)
    ax.set(xlim=(4000, 5030), xlabel="rest-frame wavelength in air (Å)", ylabel="flux / continuum + constant")
    fig.tight_layout(pad=0.4); fig.savefig(out / "hot_stars.pdf", dpi=300); plt.close(fig)


def cool_giants(out):
    """D-60: sequence of the added cool giants, with the model of the pipeline that gives their parameters."""
    import pandas as pd
    from scipy.ndimage import gaussian_filter1d
    from desi_lvm_rsp import preprocess as pp
    S = Path(os.environ.get("DESI_RSP_STORAGE", ".") + "/data/interim/bins_d60_spectra")
    m = pd.read_parquet(ROOT / "data/interim/desi_dr1_bins_d60.parquet"); m = m[(m.HOT_FLAG & 512) > 0].sort_values("FINAL_TEFF"); m = m[m.SN_B > 25]
    pick = m.iloc[[int(np.argmin(np.abs(m.FINAL_TEFF.to_numpy() - x))) for x in (3100, 3450, 3550, 3650, 3800, 3950)]]
    fig, ax = plt.subplots(figsize=(W2, 11))
    for k, (_, r) in enumerate(pick.iterrows()):
        sp = r.TEFF_SOURCE == "SP"; o = pp.process_star(dict(np.load(S / f"star_{int(r.STAR_ID):06d}.npz")), "SPMOD" if sp else "RVMOD", float(r.SP_RV_ADOP if sp else r.RVS_VRAD), ivar_floor=1e-3, sp_linear=True)
        w, b = o["wave"], o["valid"] & (o["wave"] > 4500) & (o["wave"] < 9000); q = b & (w > 7450) & (w < 7550)
        for y, col, lw, l in ((o["flux"], fs.OBS, 1.8, "observed"), (o["model"], fs.MOD, 1.1, "model")):
            ax.plot(w[b], gaussian_filter1d(y[b], 3) / np.median(y[q]) + 1.0 * k, color=col, lw=lw, label=l if k == 0 else None)
        ax.text(9030, 1.0 * k + 1.0, f"{r.FINAL_TEFF:.0f} K", va="center", fontsize=FS)
    ax.set(xlim=(4500, 9000), xlabel="rest-frame wavelength in air (Å)", ylabel="flux / flux at 7500 Å + constant"); ax.legend(loc="upper left", frameon=False)
    fig.tight_layout(pad=0.4); fig.savefig(out / "cool_giants.pdf", dpi=300); plt.close(fig)


def emission_cleaning(out):
    """D-56, D-57: H-alpha and H-beta of the cleaned stars before and after the subtraction of the DAP gas model."""
    import json
    import pandas as pd
    from desi_lvm_rsp import preprocess as pp
    S = Path(os.environ.get("DESI_RSP_STORAGE", ".") + "/data/interim")
    ids = [int(k) for k in json.loads((ROOT / "reports/31_desi_hot_stars/emission/clean_d56.json").read_text())["cleaned"]] + [810217]
    m = pd.read_parquet(ROOT / "data/interim/desi_dr1_hot_d56_members.parquet").set_index("STAR_ID", drop=False)
    m = pd.concat([m, pd.read_parquet(ROOT / "data/interim/desi_dr1_hot_d57.parquet").set_index("STAR_ID", drop=False).loc[[810217]]])
    alt = pd.read_parquet(ROOT / "data/interim/desi_dr1_hot_d55.parquet").set_index("MWSALL_ROW").STAR_ID
    fig, ax = plt.subplots(2, len(ids), figsize=(W2, 8), squeeze=False)
    for j, i in enumerate(sorted(ids, key=lambda x: m.loc[x].FINAL_TEFF)):
        r = m.loc[i]; sp = r.REGIME == "hot_sp"
        raw = S / f"bins_d57_raw_spectra/star_{i:06d}.npz"; raw = raw if raw.exists() else S / f"hot_d55_spectra/star_{alt[r.MWSALL_ROW]:06d}.npz"
        for f, c, l in ((raw, fs.VERMILLION, "observed"), (S / f"bins_d57_spectra/star_{i:06d}.npz", fs.BLUE, "emission removed")):
            o = pp.process_star(dict(np.load(f)), "SPMOD" if sp else "RVMOD", float(r.SP_RV_ADOP if sp else r.RVS_VRAD), ivar_floor=1e-3, sp_linear=True)
            for a, l0 in zip(ax[:, j], (6562.8, 4861.33)):
                q = np.abs(o["wave"] - l0) < 60
                b = q & (np.abs(o["wave"] - l0) > 45)
                a.plot(o["wave"][q], o["flux"][q] / np.nanmedian(o["flux"][b]), color=c, lw=1.8, label=l)
                a.set_xticks([round(l0 - 40, -1), round(l0 + 40, -1)])
        ax[0, j].set_title(f"{r.FINAL_TEFF:.0f} K", fontsize=FS)
    ax[0, 0].set_ylabel(r"H$\alpha$: flux / cont."); ax[1, 0].set_ylabel(r"H$\beta$: flux / cont.")
    fig.supxlabel("rest-frame wavelength in air (Å)", fontsize=FS)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(pad=0.4, rect=(0, 0.01, 1, 0.93)); fig.savefig(out / "emission_cleaning.pdf"); plt.close(fig)


RECOVERED = "reports/42_referee/recovery_d57/recovered.csv"      # D-62; version 56: reports/33_recovery_d56/recovered.csv


def recovery(out):
    """D-50: recovered against injected parameters of the simulated spectra (D-62: version 57)."""
    import pandas as pd
    r = pd.read_csv(ROOT / RECOVERED); r = r[r.fitted]
    P = [("lteff", AX["TEFF"]), ("logg", AX["LOGG"]), ("feh", AX["MET"]), ("afe", AX["ALPHAM"]), ("av", r"$A_V$ (mag)"), ("v", r"velocity (km s$^{-1}$)")]
    S = [(r.kind == "star", "#C3C7CC", "single stars, S/N = 50"), *(((r.kind == "mix") & (r.sn == s), c, f"mixtures, S/N = {s}") for s, c in ((5, fs.ORANGE), (20, fs.VERMILLION), (100, fs.BLUE)))]
    fig, ax = plt.subplots(2, 3, figsize=(W2, 9.6))
    for a, (k, l) in zip(ax.flat, P):
        lo, hi = np.percentile(np.concatenate([r[k], r["r_" + k]]), [0.5, 99.5]); d = 0.05 * (hi - lo); lo, hi = lo - d, hi + d
        for q, c, n in S:
            a.scatter(r[k][q], r["r_" + k][q], s=34, color=c, alpha=0.8, lw=0, label=n, rasterized=True)
        a.plot([lo, hi], [lo, hi], color=fs.INK, lw=1.8); a.set(xlim=(lo, hi), ylim=(lo, hi)); a.locator_params(nbins=4)
        a.text(0.05, 0.95, l, transform=a.transAxes, va="top", path_effects=HALO)
    fig.supxlabel("injected", fontsize=FS); fig.supylabel("recovered", fontsize=FS)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, markerscale=2)
    fig.tight_layout(pad=0.4, w_pad=1, rect=(0.01, 0.01, 1, 0.89)); fig.savefig(out / "recovery.pdf", dpi=300); plt.close(fig)


FIGS = dict(recovery=recovery, cool_giants=cool_giants, hot_stars=hot_stars, emission_cleaning=emission_cleaning, extinction_slope=extinction_slope, workflow=workflow, corner=corner, extinction=extinction, coverage=coverage, spectra=spectra, pdfs=pdfs,
            resolution=resolution, cap=cap, residuals=residuals)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True); ap.add_argument("--only", nargs="+", choices=FIGS, default=list(FIGS))
    ap.add_argument("--lib-dir", default=str(LIB)); ap.add_argument("--label", default=LABEL); ap.add_argument("--spectra-n", type=int, default=SPN); ap.add_argument("--candidates", default=str(CAND))
    a = ap.parse_args(); SPN = a.spectra_n; LIB, LABEL, CAND = Path(a.lib_dir), a.label, Path(a.candidates); o = Path(a.out); o.mkdir(parents=True, exist_ok=True); style()
    for f in a.only:
        FIGS[f](o); print("wrote", f)
