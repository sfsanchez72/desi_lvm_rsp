#!/usr/bin/env python3
"""RSP-library figures in the style of the LVM-DAP paper (references/mastar_paper/article/main.tex).

Re-implements, for any RSP library with the MaStar layout (SPECTRA, PARAMETERS, ORG_PARAM with a
`cluster` column, PDF_* cubes), the template figures of the paper:

  Fig. 2  Te_logG_<N>.pdf, Fe_alpha_<N>.pdf  parent-sample density (grey contours + black points)
          with the library input stars (stars coloured by [Fe/H] / log Teff)
          (MaStar_Cluster_plot.ipynb cells 13, 26, 27; comp_plot_hist + my_utils.my_contourf);
  Fig. 3  <prefix>_cl_<N>.pdf  every d_cl-th cluster, ordered by red flux, member spectra (orange)
          and the RSP (black) (MaStar_Clustering.ipynb cells 43-44);
  Fig. 4  PDF_rsp_few.pdf  library PDF (grey image, black contours) and three selected RSPs
          (Plot_PDF_from_coeffs.ipynb cell 14; PDF_plot_cl, get_den_levels).

The plotting code follows the reference cells (sizes, limits, contour recipe, colours).  Two
reference behaviours are kept on purpose and stated here:
  * my_contourf maps `conts` through np.interp(conts, cut_levels, enclosed_fraction), i.e. the
    values act as density cut levels, not enclosed fractions;
  * cell 27 masks with `tab['FNORM']>0 & mask_SN`, which Python evaluates as
    `FNORM > (0 & mask_SN)`, i.e. every star with FNORM > 0 (no S/N mask) in the Fe_alpha figure.
Deviations needed for DESI are listed in each function (wavelength windows instead of pixel
indices, NaN-aware means for masked pixels).

Usage (Python run with -I; inputs are read only):
    python -I scripts/rsp_figures.py mastar --out reports/10_rsp_figures/mastar_cl108
    python -I scripts/rsp_figures.py desi   --out reports/10_rsp_figures/desi_ext1000_cl100
    python -I scripts/rsp_figures.py desi   --rsp data/processed/pilot/desi-pilot-obs-cl-10.fits --out ...
Interactive use: notebooks/RSP_figures.ipynb.
"""
import os
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl                     # noqa: E402
import matplotlib.pyplot as plt              # noqa: E402
from astropy.io import fits                  # noqa: E402
from scipy import ndimage, stats             # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

MASTAR_DIR = Path(os.environ.get("MASTAR_DIR", "mastar"))
MASTAR_PARENT = MASTAR_DIR / "templates/stellar-basis-spectra-14473.fits.gz"
MASTAR_INPUT = MASTAR_DIR / "ver_231113/mstar-stlib-n1235-SN5.fits.gz"
MASTAR_RSP = MASTAR_DIR / "ver_231113/mstar-stlib-cl-108.fits.gz"
DESI_PARENT = ROOT / "data/interim/desi_dr1_quality_selected.parquet"
DESI_RSP = ROOT / "data/processed/ext1000/desi-ext1000-obs-cl-100.fits"
SPECTRA_BY_ID = {"EXT_ID": (ROOT / "data/interim/ext1000_spectra", "ext", 4),
                 "PILOT_ID": (ROOT / "data/interim/pilot_spectra", "pilot", 3)}

# ------------------------------------------------------------------ style (reference rc blocks)
RC_CLUSTER = {"font.size": 20, "font.weight": 900, "path.simplify": True, "xtick.labelsize": 20,
              "ytick.labelsize": 20, "axes.linewidth": 2.0, "xtick.major.size": 6, "ytick.major.size": 6,
              "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "xtick.major.width": 1,
              "ytick.major.width": 1, "lines.markeredgewidth": 1, "legend.numpoints": 1,
              "xtick.minor.width": 0.5, "ytick.minor.width": 0.5, "legend.frameon": False,
              "legend.handletextpad": 0.3, "font.family": "serif", "mathtext.fontset": "stix",
              "axes.facecolor": "w"}
RC_PDF = {**RC_CLUSTER, "font.size": 19, "xtick.labelsize": 19, "ytick.labelsize": 19,
          "xtick.minor.size": 3, "ytick.minor.size": 3, "xtick.minor.width": 1, "ytick.minor.width": 1}


def use_style(rc):
    plt.rcdefaults()
    mpl.rcParams.update(rc)
    mpl.rcParams["text.usetex"] = shutil.which("latex") is not None


def hash_label(n):
    return rf"\#{n}" if mpl.rcParams["text.usetex"] else f"#{n}"


# ------------------------------------------------------------------ Fig. 2 (comp_plot_hist)
def my_contourf(ax, x, y, x_min, x_max, y_min, y_max, c_color="red", nbins=30, zorder=1,
                linewidths=2, alpha=0.75, conts=(0.95, 0.65, 0.40), cmap="jet"):
    """my_utils.my_contourf (MWM-ana copy), colors=None branch; `normed` -> `density`."""
    m = (x > x_min) & (x < x_max) & (y > y_min) & (y < y_max)
    counts, xb, yb = np.histogram2d(x[m], y[m], bins=nbins, density=True,
                                    range=[[x_min, x_max], [y_min, y_max]])
    counts = ndimage.gaussian_filter(counts, sigma=1, order=0)
    counts /= counts.max()
    tot = counts.sum()
    levels = np.arange(0.0, 1.0, 0.01)
    vals = np.array([counts[counts > c].sum() / tot for c in levels])
    lev = np.interp(np.array(conts), levels, vals)
    for i in range(len(lev) - 1):
        if lev[i] == lev[i + 1]:
            lev[i] = lev[i] / (1 + 0.1 * i)
    z = np.fliplr(np.rot90(counts, 3))
    z /= z.max()
    xb = xb + 0.5 * (x_max - x_min) / nbins
    yb = yb + 0.5 * (y_max - y_min) / nbins
    ax.contourf(xb[:nbins], yb[:nbins], z, lev, alpha=alpha, zorder=zorder, cmap=cmap)
    ax.contour(xb[:nbins], yb[:nbins], z, lev, colors=c_color, alpha=alpha, linewidths=linewidths,
               zorder=zorder)


def comp_plot_hist(x_par, y_par, x_min, x_max, y_min, y_max, x_label, y_label, conts, fsize=(4.5, 3.5),
                   alpha=0.8, size_scatter=2, cmap="binary", x_r=0, y_r=0):
    """MaStar_Cluster_plot.ipynb comp_plot_hist with equal=1, one=1, scatter=1."""
    fig = plt.figure(figsize=fsize)
    left, width, bottom, height = 0.17, 0.75, 0.24, 0.7
    ax = fig.add_axes([left, bottom, width, height])
    axx = fig.add_axes([left, bottom + height, width, 1 - (bottom + height)], sharex=ax)
    axy = fig.add_axes([left + width, bottom, 1 - (left + width), height], sharey=ax)
    ax.scatter(x_par, y_par, s=size_scatter * 3, alpha=alpha * 0.5, color="black", edgecolor="None",
               rasterized=True)
    my_contourf(ax, x_par, y_par, x_min, x_max, y_min, y_max, c_color="black", nbins=50, linewidths=3,
                alpha=alpha, conts=conts, cmap=cmap)
    xx = np.linspace(x_min, x_max, 1000)
    k = stats.gaussian_kde(x_par)
    k.set_bandwidth(bw_method=k.factor / 2.0)
    yy = k(xx) / np.max(k(xx))
    axx.fill_between(xx, 0 * yy, yy, color="grey", alpha=alpha)
    axx.plot(xx, yy, color="black", linewidth=1.5, alpha=alpha)
    yy2 = np.linspace(y_min, y_max, 1000)
    k = stats.gaussian_kde(y_par)
    k.set_bandwidth(bw_method=k.factor / 2.0)
    xx2 = k(yy2) / np.max(k(yy2))
    axy.fill_betweenx(yy2, 0 * xx2, xx2, color="grey", alpha=alpha)
    axy.plot(xx2, yy2, color="black", linewidth=1.5, alpha=alpha)
    ax.set_xlabel(x_label, fontsize=23)
    ax.set_ylabel(y_label, fontsize=23)
    ax.set_xlim([x_max, x_min] if x_r else [x_min, x_max])
    ax.set_ylim([y_max, y_min] if y_r else [y_min, y_max])
    for a in (axx, axy):
        for s in a.spines.values():
            s.set_visible(False)
        a.get_xaxis().set_visible(False)
        a.get_yaxis().set_visible(False)
    return fig, ax


def fig_params(parent, inp, out_dir, n_label, lims=None, cbar_nbins=None):
    """Fig. 2 pair.  parent: dict TEFF(log)/LOGG/MET/ALPHAM (+ 'mask_te_lg', 'mask_fe_al');
    inp: dict of the library input stars (TEFF log, LOGG, MET, ALPHAM)."""
    use_style(RC_CLUSTER)
    L = {"te": (3.2, 4.2), "lg": (-0.5, 5.5), "te_view": (4.2, 3.35), "fe": (-4.0, 1.0), "al": (-0.5, 1.2),
         "al_view": (-0.49, 1.2)}
    L.update(lims or {})
    out = {}
    m = parent["mask_te_lg"]
    fig, ax = comp_plot_hist(parent["TEFF"][m], parent["LOGG"][m], *L["te"], *L["lg"],
                             r"log(T$_{eff}$)", r"log($g$)", conts=[0.99999, 0.65, 0.25, 0.0], x_r=1, y_r=1)
    sca = ax.scatter(inp["TEFF"], inp["LOGG"], c=inp["MET"], alpha=0.7, s=20, rasterized=True, cmap="plasma",
                     marker="*")
    cb = plt.colorbar(sca, orientation="horizontal", cax=fig.add_axes([0.2, 0.88, 0.25, 0.03]))
    if cbar_nbins:
        cb.ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(cbar_nbins))
    # reference: data position (3.85, -0.35) on the (4.2, 3.35) x (5.5, -0.5) view = axes (0.41, 0.975)
    ax.text(0.41, 0.975, "[Fe/H]", ha="left", va="top", transform=ax.transAxes)
    ax.set_xlim(*L["te_view"])
    f = out_dir / f"Te_logG_{n_label}.pdf"
    fig.savefig(f, facecolor="white", edgecolor="white", bbox_inches="tight")
    fig.savefig(f.with_suffix(".png"), dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    out["Te_logG"] = {"file": str(f), "n_parent": int(m.sum()), "n_points": int(np.size(inp["TEFF"])),
                      "n_points_outside_view": int(np.sum(~((inp["TEFF"] <= max(L["te_view"])) & (inp["TEFF"] >= min(L["te_view"]))
                                                             & (inp["LOGG"] >= L["lg"][0]) & (inp["LOGG"] <= L["lg"][1]))))}
    m = parent["mask_fe_al"]
    fig, ax = comp_plot_hist(parent["MET"][m], parent["ALPHAM"][m], *L["fe"], *L["al"], r"[Fe/H]",
                             r"[$\alpha$/Fe]", conts=[0.999999, 0.65, 0.25, 0.0])
    sca = ax.scatter(inp["MET"], inp["ALPHAM"], c=inp["TEFF"], alpha=0.7, s=20, rasterized=True, cmap="plasma",
                     marker="*")
    cb = plt.colorbar(sca, orientation="horizontal", cax=fig.add_axes([0.22, 0.88, 0.25, 0.03]))
    if cbar_nbins:
        cb.ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(cbar_nbins))
    # reference: data position (-1.8, 1.15) on the (-4, 1) x (-0.49, 1.2) view = axes (0.44, 0.97)
    ax.text(0.44, 0.97, r"log(T$_{eff}$)", ha="left", va="top", transform=ax.transAxes)
    ax.set_ylim(*L["al_view"])
    f = out_dir / f"Fe_alpha_{n_label}.pdf"
    fig.savefig(f, facecolor="white", edgecolor="white", bbox_inches="tight")
    fig.savefig(f.with_suffix(".png"), dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    ok = np.isfinite(inp["MET"]) & np.isfinite(inp["ALPHAM"])
    out["Fe_alpha"] = {"file": str(f), "n_parent": int(m.sum()), "n_points": int(ok.sum()),
                       "n_points_outside_view": int(np.sum(ok & ~((inp["MET"] >= L["fe"][0]) & (inp["MET"] <= L["fe"][1])
                                                                  & (inp["ALPHAM"] >= L["al_view"][0]) & (inp["ALPHAM"] <= L["al_view"][1]))))}
    return out


# ------------------------------------------------------------------ Fig. 3 (cluster spectra)
def fig_cluster_spectra(wave, members, cluster, rsp, out_dir, figname, sort_window=None, d_cl=4, n_p=3,
                        xlim=(3500, 10499), label_x=9500):
    """MaStar_Clustering.ipynb cells 43-44 (plus the article's x-axis label).  members: (n_star, n_wave) normalised spectra (NaN =
    invalid pixel); rsp: (n_cluster, n_wave) library spectra (black).  The reference sorts by the
    member mean in pixels 5500:6000 of its 1 A grid starting at 3651 A, i.e. 9151-9650 A; here
    the same wavelength window is used.  NaN-aware means/maxima (DESI members have masked pixels);
    the black line is the stored RSP, which for MaStar equals the member mean.  Member lines are
    rasterized in the PDF (the DESI figure is ~15 MB as vectors); the RSP lines stay vector."""
    use_style(RC_CLUSTER)
    sort_window = sort_window or (9151.0, 9651.0)
    w = (wave >= sort_window[0]) & (wave < sort_window[1])
    n_clusters = rsp.shape[0]
    vals, vmax = {}, {}
    for c in range(n_clusters):
        s = members[cluster == c]
        vals[c] = float(np.nanmean(s[:, w]))
        vmax[c] = float(np.nanmax(s))
    i_sort = np.array(sorted(vals, key=vals.get))
    n_max_p = (n_clusters / d_cl) / n_p
    fig = plt.figure(figsize=(14, 9))
    width, xstart = 0.32, 0.02
    ax = [fig.add_axes([x, 0.1, width, 0.85]) for x in (xstart, xstart + width, xstart + 2 * width)]
    I, i_ax, i_max_p, shown = 0.0, 0, 0, []
    for c in i_sort[::d_cl]:
        a = ax[i_ax]
        for s in members[cluster == c]:
            a.plot(wave, s + I, alpha=0.3, linewidth=3, color="orange", rasterized=True)   # file size
        a.plot(wave, rsp[c] + I, color="k", alpha=1, linewidth=1)
        a.set_yticks([])
        a.set_xlim(*xlim)
        a.set_xlabel(r"wavelength [\AA]" if mpl.rcParams["text.usetex"] else "wavelength [Å]")
        a.text(label_x, I + 1.2 * vals[c], hash_label(int(c)))
        shown.append(int(c))
        i_max_p += 1
        I += vmax[c] * 0.8
        if i_max_p >= n_max_p:
            i_max_p, i_ax, I = 0, i_ax + 1, 0.0
    f = out_dir / f"{figname}.pdf"
    fig.savefig(f, facecolor="white", edgecolor="white")
    fig.savefig(f.with_suffix(".png"), dpi=110, facecolor="white")
    plt.close(fig)
    return {"file": str(f), "clusters_shown_in_order": shown, "sort_window_A": list(sort_window)}


# ------------------------------------------------------------------ Fig. 4 (PDF_rsp_few)
def get_den_levels(den_map, conts):
    p = den_map / np.max(den_map)
    levels = np.arange(0.0, 1.0, 0.01)
    vals = np.array([p[p > c].sum() / p.sum() for c in levels])
    return np.interp(np.array(conts), levels, vals), p


def pdf_plot_cl(ax, hdu, n_fibs, conts, cmap="plasma", c_cut=0.85, xlabel="", ylabel=""):
    nz, ny, nx = hdu.data.shape
    h = hdu.header
    extent = (h["CRVAL1"], h["CRVAL1"] + nx * h["CDELT1"], h["CRVAL2"], h["CRVAL2"] + ny * h["CDELT2"])
    den = np.average(hdu.data, axis=0)
    ax.imshow(den, extent=extent, cmap="Greys", origin="lower", aspect="auto")
    lev, p = get_den_levels(den, conts)
    ax.contour(p, lev, colors="k", origin="lower", extent=extent)
    colors = mpl.colormaps[cmap](np.linspace(0, c_cut, len(n_fibs)))
    for I, n in enumerate(n_fibs):
        lev, p = get_den_levels(hdu.data[n], conts)
        ax.contour(p, lev, colors=[colors[I]], origin="lower", extent=extent)
        ax.contourf(p, lev, colors=mpl.colors.to_hex(colors[I], keep_alpha=True), origin="lower",
                    extent=extent, alpha=0.3)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return colors


def fig_pdf_few(rsp_hdul, n_fibs, out_dir, figname="PDF_rsp_few", cmap="plasma", c_cut=0.85, lims=None):
    """Plot_PDF_from_coeffs.ipynb cell 14 (conts = [0.85, 0.40, 0.0], as passed to get_den_levels)."""
    use_style(RC_PDF)
    L = {"te": (4.19, 3.31), "al": (-0.49, 0.9), "fe": (-3.99, 0.99), "lg": (5.4, -0.25)}
    L.update(lims or {})
    conts = [0.85, 0.40, 0.0]
    fig = plt.figure(figsize=(7.5, 5.5))
    axs = [fig.add_axes([x + 0.03, y + 0.05, 0.4, 0.4]) for x in (0.1, 0.5) for y in (0.1, 0.5)]
    axs[1].set_xticklabels([]); axs[2].set_yticklabels([])
    axs[3].set_xticklabels([]); axs[3].set_yticklabels([])
    kw = dict(n_fibs=n_fibs, conts=conts, cmap=cmap, c_cut=c_cut)
    pdf_plot_cl(axs[1], rsp_hdul["PDF_TEFF_LOGG"], ylabel=r"log(g)", **kw)
    pdf_plot_cl(axs[0], rsp_hdul["PDF_TEFF_ALPHAM"], xlabel=r"log(T$_{\rm eff}$)", ylabel=r"[$\alpha$/Fe]", **kw)
    pdf_plot_cl(axs[2], rsp_hdul["PDF_MET_ALPHAM"], xlabel=r"[Fe/H]", **kw)
    colors = pdf_plot_cl(axs[3], rsp_hdul["PDF_MET_LOGG"], **kw)
    axs[0].set_xlim(*L["te"]); axs[1].set_xlim(*L["te"])
    axs[0].set_ylim(*L["al"]); axs[3].set_ylim(*L["al"])     # as in the reference (overridden below)
    axs[2].set_xlim(*L["fe"]); axs[3].set_xlim(*L["fe"])
    axs[1].set_ylim(*L["lg"]); axs[3].set_ylim(*L["lg"])
    for I, n in enumerate(n_fibs):
        axs[1].text(L["te"][0] - 0.04, L["lg"][1] + 0.65 + 0.6 * I, hash_label(int(n)), color=colors[I])
    f = out_dir / f"{figname}.pdf"
    fig.savefig(f, facecolor="white", edgecolor="white")
    fig.savefig(f.with_suffix(".png"), dpi=150, facecolor="white")
    plt.close(fig)
    return {"file": str(f), "rsp_shown": [int(n) for n in n_fibs]}


# ------------------------------------------------------------------ data loaders
def load_mastar(parent=MASTAR_PARENT, inp=MASTAR_INPUT, rsp=MASTAR_RSP):
    """Parent sample with the cell-13 masks; input stars (n1235); RSP library (cl-108)."""
    with fits.open(parent) as h:
        d = h[0].data.astype(np.float32)
        t = h[1].data
        sec = d[:, 330:440]
        with np.errstate(divide="ignore", invalid="ignore"):
            sn = np.median(sec, axis=1) / np.std(sec, axis=1)
        el = (d[:, 320] < 0.5 * (d[:, 310] + d[:, 330]))
        el &= d[:, 2913] < 0.5 * (d[:, 2890] + d[:, 2933])
        el &= d[:, 2913] < 0.5 * (d[:, 2908] + d[:, 2919])
        mask_sn = (sn > 1) & el
        fn = np.asarray(t["FNORM"])
        par = {k: np.asarray(t[k], float) for k in ("TEFF", "LOGG", "MET", "ALPHAM")}
        par["mask_te_lg"] = (fn > 0) & mask_sn                 # cell 26
        par["mask_fe_al"] = fn > (0 & mask_sn)                 # cell 27, as evaluated
    with fits.open(inp) as h:
        ti = h[1].data
        m = (np.asarray(ti["FNORM"]) > 0) & (np.asarray(ti["N_ST"]) > 0)
        stars = {k: np.asarray(ti[k], float)[m] for k in ("TEFF", "LOGG", "MET", "ALPHAM")}
        spec = h[0].data.astype(float)
        wave = h[0].header["CRVAL1"] + h[0].header["CDELT1"] * np.arange(spec.shape[1])
    hl = fits.open(rsp)
    cluster = np.asarray(hl["ORG_PARAM"].data["cluster"])
    return {"parent": par, "stars": stars, "members": spec, "wave": wave, "cluster": cluster,
            "rsp_spec": hl[0].data.astype(float), "rsp": hl, "n_input": int(spec.shape[0])}


def load_desi(parent=DESI_PARENT, rsp=DESI_RSP):
    """Parent: approved candidate sample (FINAL_* columns); input stars: library ORG_PARAM;
    member spectra recomputed with preprocess.process_star exactly as in the library build."""
    sys.path.insert(0, str(ROOT / "src"))
    from desi_lvm_rsp import catalog as cat
    from desi_lvm_rsp import preprocess as pp
    man, _ = cat.read_manifest(parent)
    par = {"TEFF": np.asarray(man["FINAL_LOG10_TEFF"], float), "LOGG": np.asarray(man["FINAL_LOGG"], float),
           "MET": np.asarray(man["FINAL_FEH"], float), "ALPHAM": np.asarray(man["FINAL_ALPHAFE"], float)}
    fin = lambda *ks: np.all([np.isfinite(par[k]) for k in ks], axis=0)   # noqa: E731
    par["mask_te_lg"] = fin("TEFF", "LOGG")
    par["mask_fe_al"] = fin("MET", "ALPHAM")
    hl = fits.open(rsp)
    org = hl["ORG_PARAM"].data
    stars = {k: np.asarray(org[k], float) for k in ("TEFF", "LOGG", "MET", "ALPHAM")}
    mem = hl["MEMBERS"].data
    h0 = hl[0].header
    wave = h0["CRVAL1"] + h0["CDELT1"] * np.arange(h0["NAXIS1"])
    wout, _ = pp.output_grid()
    i0 = int(round((wave[0] - wout[0]) / pp.OUT_STEP))
    sl = slice(i0, i0 + wave.size)
    spec = np.full((len(mem), wave.size), np.nan)
    idcol = mem.columns.names[0]                     # EXT_ID (extension) or PILOT_ID (pilot)
    sdir, pre, wd = SPECTRA_BY_ID[idcol]
    for k, (e, src, v) in enumerate(zip(mem[idcol], mem["MODEL_SOURCE"], mem["VEL_KMS"])):
        s = dict(np.load(sdir / f"{pre}_{int(e):0{wd}d}.npz"))
        r = pp.process_star(s, str(src), float(v))
        spec[k] = np.where(r["valid"][sl], r["flux"][sl], np.nan)
    return {"parent": par, "stars": stars, "members": spec, "wave": wave,
            "cluster": np.asarray(mem["cluster"]), "rsp_spec": hl[0].data.astype(float), "rsp": hl,
            "n_input": int(len(mem))}


def default_pdf_clusters(rsp_hdul, n=3):
    """Non-reference choice for a new library: the clusters at the 15/50/85th percentile of log Teff
    among clusters with log g < 6 (the paper's #18, #34, #47 were picked by hand for cl-108)."""
    p = rsp_hdul["PARAMETERS"].data
    ok = np.where(np.asarray(p["LOGG"]) < 6)[0]
    te = np.asarray(p["TEFF"])[ok]
    return [int(ok[np.argmin(np.abs(te - q))]) for q in np.percentile(te, np.linspace(15, 85, n))]


def run(kind, out_dir, pdf_clusters=None, rsp=None, extended=None):
    """Make all figures for one library.  rsp: library FITS (default: MASTAR_RSP / DESI_RSP);
    extended: also make wide-range Teff/log g views (default: True for DESI)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if kind == "mastar":
        D = load_mastar(rsp=rsp or MASTAR_RSP)
    else:
        D = load_desi(rsp=rsp or DESI_RSP)
    extended = (kind == "desi") if extended is None else extended
    rep = {"kind": kind, "rsp": str(rsp or (MASTAR_RSP if kind == "mastar" else DESI_RSP)),
           "usetex": shutil.which("latex") is not None}
    n_in = D["n_input"]
    n_cl = D["rsp_spec"].shape[0]
    nb = None if kind == "mastar" else 2      # DESI colour ranges are wider (hot stars): fewer ticks
    rep["fig2"] = fig_params(D["parent"], D["stars"], out_dir, n_in, cbar_nbins=nb)
    prefix = "mstar" if kind == "mastar" else "desi"
    rep["fig3"] = fig_cluster_spectra(D["wave"], D["members"], D["cluster"], D["rsp_spec"], out_dir,
                                      f"{prefix}_cl_{n_cl}")
    if pdf_clusters is None:
        pdf_clusters = [18, 34, 47] if kind == "mastar" else default_pdf_clusters(D["rsp"])
    rep["fig4"] = fig_pdf_few(D["rsp"], pdf_clusters, out_dir)
    if extended:                                # extended views: hot stars and white dwarfs
        rep["fig2_extended"] = fig_params(D["parent"], D["stars"], out_dir, f"{n_in}_extended",
                                          lims={"te": (3.2, 4.8), "te_view": (4.6, 3.35), "lg": (-0.5, 9.0)},
                                          cbar_nbins=nb)
        rep["fig4_extended"] = fig_pdf_few(D["rsp"], pdf_clusters, out_dir, figname="PDF_rsp_few_extended",
                                           lims={"te": (4.6, 3.31), "lg": (9.0, -0.25)})
    (out_dir / "figures_summary.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=("mastar", "desi"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--rsp", default=None, help="library FITS (default: the cl-108 MaStar / ext1000 DESI file)")
    ap.add_argument("--pdf-clusters", type=int, nargs="+", default=None,
                    help="RSP ids for PDF_rsp_few (default: 18 34 47 for MaStar, Teff percentiles for DESI)")
    a = ap.parse_args(argv)
    run(a.kind, a.out, a.pdf_clusters, rsp=a.rsp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
