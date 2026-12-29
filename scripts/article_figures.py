#!/usr/bin/env python
"""Print-size redraws of three article figures originally drawn by the manuscript scripts
(manuscript/plot_d48_progress.py: workflow; plot_extinction_summary.py: extinction summary;
plot_construction_summary.py: cap sampling).  Same recorded inputs and the same content;
presentation only (page-width layout, >= 7 pt text, colour-blind-safe high-contrast colours).

  python -I scripts/article_figures.py --out <dir>
writes workflow.pdf, extinction_summary.pdf and cap_sampling.pdf.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from desi_lvm_rsp import figstyle as fs          # noqa: E402

M = ROOT / "manuscript"
WORKFLOW = [  # text as in manuscript/plot_d48_progress.py (D-48 workflow)
    "6,372,607 catalogue rows  →  1,143,933 after S/N  →  707,696 eligible candidates",
    "Top ten by blue S/N per populated physical bin + all sparse-bin stars\n"
    "21,908 retrieved members  →  baseline D-41: 4,721 inputs",
    "Remove 664 Hα candidates (T2 or EW ≤ −1 Å at S/N ≥ 5); no refill\n"
    "21,244 surviving stars; original parameter-bin assignment retained",
    "19,080 stars → 2,425 surviving bin means   +   2,164 sparse-star inputs\n"
    "4,589 inputs → 4 / 12 / 36 / 108 / 342 templates, each an observed/model pair"]


def workflow(plt, out):
    fig, ax = plt.subplots(figsize=(fs.PAGE_W, 2.75))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.axis("off"); ax.set(xlim=(0, 1), ylim=(-0.06, 1.0))
    ys = (0.92, 0.66, 0.36, 0.07)
    fills = ("#FFFFFF", "#FFFFFF", "#FBE3D3", "#D9ECF7")       # screening step and products highlighted
    edges = (fs.GREY, fs.GREY, fs.VERMILLION, fs.BLUE)
    for y, s, fc, ec in zip(ys, WORKFLOW, fills, edges):
        ax.text(0.5, y, s, ha="center", va="center", fontsize=8, color=fs.INK, linespacing=1.35,
                bbox=dict(boxstyle="round,pad=0.45", fc=fc, ec=ec, lw=1.1))
    for ya, yb in ((0.865, 0.745), (0.565, 0.455), (0.265, 0.155)):
        ax.annotate("", xy=(0.5, yb), xytext=(0.5, ya),
                    arrowprops=dict(arrowstyle="-|>", color=fs.INK, lw=1.0, mutation_scale=9))
    fig.savefig(out / "workflow.pdf", bbox_inches=None); plt.close(fig)


def extinction(plt, out):
    with (M / "figure_data/extinction_summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig, ax = plt.subplots(1, 2, figsize=(fs.PAGE_W, 2.45), gridspec_kw={"width_ratios": (1.35, 1)})
    a = [r for r in rows if r["series"] == "high_latitude_within_200pc"]
    ax[0].plot([float(r["teff_mid_k"]) for r in a], [float(r["a0_mag"]) for r in a], "o-", color=fs.BLUE,
               ms=4.5, lw=1.3)
    ax[0].set(xlabel=r"adopted $T_{\rm eff}$ bin centre (K)", ylabel=r"median GSP-Phot $A_0$ (mag)", ylim=(0, 0.85))
    fs.label_box(ax[0], 0.97, 0.95, r"$|b| > 50^\circ$, distance < 200 pc", ha="right", fontsize=7.5)
    b = [r for r in rows if r["series"].startswith("supported_cool_manifest")]
    v = [float(r["a0_mag"]) for r in b]
    ax[1].bar([0, 1], v, color=[fs.VERMILLION, fs.BLUE], width=0.55)
    ax[1].set_xticks([0, 1], ["GSP-Phot", "neighbour median"])
    ax[1].set(ylabel=r"median adopted $A_0$ (mag)", ylim=(0, 0.5), xlim=(-0.6, 1.6))
    for i, r in enumerate(b):
        ax[1].text(i, float(r["a0_mag"]) + 0.012, r["a0_mag"], ha="center", va="bottom", fontsize=7.5)
    fs.label_box(ax[1], 0.97, 0.95, f"same {int(b[0]['n']):,} supported\ncool targets", ha="right", fontsize=7.5)
    for x in ax:
        x.tick_params(top=False, right=False)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    fig.savefig(out / "extinction_summary.pdf"); plt.close(fig)


def cap_sampling(plt, out):
    occ, sel = [], []
    with (M / "figure_data/capped_bin_counts_2026_11_17.csv").open() as f:
        for r in csv.DictReader(f):
            occ.append(int(r["candidate_stars"])); sel.append(int(r["retained_stars"]))
    occ, sel = np.array(occ), np.array(sel)
    if len(occ) != 2444 or sel.sum() != 19631 or not np.array_equal(sel, np.minimum(occ, 10)):
        raise SystemExit("capped_bin_counts does not reproduce the recorded cap (2444 bins, 19,631 stars)")
    fig, axs = plt.subplots(1, 2, figsize=(fs.PAGE_W, 2.5))
    edges = np.geomspace(2.5, occ.max() * 1.05, 30)
    axs[0].hist(occ, bins=edges, histtype="step", lw=1.5, color=fs.BLUE, label="candidates before cap")
    axs[0].hist(sel, bins=edges, histtype="step", lw=1.5, color=fs.VERMILLION, label="retained (≤ 10)")
    axs[0].set(xscale="log", xlabel="stars per populated bin", ylabel="number of bins")
    axs[0].axvline(10, color=fs.GREY, ls=":", lw=1)
    axs[0].legend(loc="upper right")
    axs[1].scatter(occ, sel / occ, s=5, color=fs.BLUE, alpha=0.5, lw=0, rasterized=True)
    axs[1].set(xscale="log", yscale="log", xlabel="candidate occupancy of bin", ylabel="retained fraction")
    axs[1].axvline(10, color=fs.GREY, ls=":", lw=1)
    fs.label_box(axs[1], 0.97, 0.95, f"{len(occ):,} populated bins\nsparse stars not shown", ha="right", fontsize=7.5)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    fig.savefig(out / "cap_sampling.pdf"); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fs.apply()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    workflow(plt, out); extinction(plt, out); cap_sampling(plt, out)
    print("wrote", sorted(p.name for p in out.glob("*.pdf")))


if __name__ == "__main__":
    sys.exit(main())
