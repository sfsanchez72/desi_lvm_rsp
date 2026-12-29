#!/usr/bin/env python
"""Print-size redraw of the D-41 selection-coverage corner plot (reports/15_selection_d41/
02_coverage_quality_selected.png) for the article.  Same content as cov.plot_coverage: diagonal =
1-D histograms of the four successive selection stages; upper triangle = 2-D log counts of the D-01
S/N-selected sample; lower triangle = the final D-41 candidates.  Reads the existing manifests and
per-row pass flags only (no selection is rerun).  Presentation only.

The stage labels are taken from the recorded flag descriptions; the consistency stage is the D-41
adaptive local-offset test (k_sigma = 2), not the D-27 fixed 3-sigma test that the earlier label
printed.

  python -I scripts/plot_selection_coverage.py --out reports/15_selection_d41/15_coverage_print.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from desi_lvm_rsp import catalog as cat               # noqa: E402
from desi_lvm_rsp import coverage as cov              # noqa: E402
from desi_lvm_rsp import figstyle as fs               # noqa: E402
from desi_lvm_rsp import quality_selection as qs      # noqa: E402

SN = ROOT / "data/interim/desi_dr1_sn_selected.parquet"
FLAGS = ROOT / "data/interim/desi_dr1_quality_selection_flags_d41.parquet"
LAB = {"LOG10_TEFF": r"log $T_{\rm eff}$ (K)", "LOGG": r"log $g$", "FEH": "[Fe/H]", "ALPHAFE": r"[$\alpha$/Fe]"}
STAGE_COL = (fs.LIGHT, fs.SKY, fs.BLUE, fs.VERMILLION)


def stages_from_flags(flags, prov):
    import ast
    fc = prov["flag_columns"]
    fc = ast.literal_eval(fc) if isinstance(fc, str) else fc
    n = len(flags["SELECTED"])
    flag_stage, gaia_stage = np.ones(n, bool), np.ones(n, bool)
    for col, desc in fc.items():
        if desc.startswith(("RVS_WARN", "RR_SPECTYPE", "PRIMARY")):
            flag_stage &= np.asarray(flags[col], bool)
        elif desc.startswith(("DISTANCE_GSPPHOT", "AG_GSPPHOT")):
            gaia_stage &= np.asarray(flags[col], bool)
    gaia_stage &= flag_stage
    return [("S/N-selected (D-01)", np.ones(n, bool)),
            ("+ RVS_WARN = 0 (hot-SP: SP_SUCCESS), STAR, PRIMARY", flag_stage),
            ("+ Gaia GSP-Phot distance > 0, $A_G$ ≥ 0 (cool)", gaia_stage),
            ("+ SP–RVS local-offset test (2σ, cool), hot-regime and edge rules = final",
             np.asarray(flags["SELECTED"], bool))]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(ROOT / "config/project.yaml"))
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    fs.apply()
    qc = qs.QualityConfig.from_config(yaml.safe_load(open(a.config))["selection"])
    sn, _ = cat.read_manifest(SN)
    flags, fprov = cat.read_manifest(FLAGS)
    if not np.array_equal(np.asarray(sn["MWSALL_ROW"]), np.asarray(flags["MWSALL_ROW"])):
        raise SystemExit("flags are not row-aligned with the S/N-selected manifest")
    X = cov.dims_array(qs.final_parameters(sn, np.asarray(flags["REGIME"]).astype(str), qc), "FINAL")
    stages = [(lab, X[m]) for lab, m in stages_from_flags(flags, fprov)]
    edges = cov._edges(stages[0][1])
    nd = len(cov.DIMS)
    fig, ax = plt.subplots(nd, nd, figsize=(fs.PAGE_W, fs.PAGE_W * 0.92))
    first, last = stages[0], stages[-1]
    for i in range(nd):
        for j in range(nd):
            a_ = ax[i, j]
            if i == j:
                for (lab, x), c in zip(stages, STAGE_COL):
                    v = x[:, i][np.isfinite(x[:, i])]
                    a_.hist(v, bins=edges[i], histtype="step", log=True, color=c, lw=1.2,
                            label=f"{lab} ({v.size:,})")
                a_.set_yticks([1e1, 1e3, 1e5])
                a_.tick_params(labelleft=False, labelright=True)
            else:
                lab, x = (last if i > j else first)
                ok = np.isfinite(x[:, j]) & np.isfinite(x[:, i])
                H, _, _ = np.histogram2d(x[ok, j], x[ok, i], bins=[edges[j], edges[i]])
                if H.max() > 0:
                    a_.pcolormesh(edges[j], edges[i], np.ma.masked_equal(H.T, 0), norm=LogNorm(vmin=1, vmax=H.max()),
                                  cmap=fs.white_magma(), rasterized=True)
                a_.set_xlim(edges[j][0], edges[j][-1]); a_.set_ylim(edges[i][0], edges[i][-1])
                if j > 0:
                    a_.tick_params(labelleft=False)
            if i < nd - 1:
                a_.tick_params(labelbottom=False)
            else:
                a_.set_xlabel(LAB[cov.DIMS[j]])
            if j == 0 and i > 0:
                a_.set_ylabel(LAB[cov.DIMS[i]])
            a_.tick_params(labelsize=6.5)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.0),
               handlelength=1.6, columnspacing=1.2)
    fig.text(0.5, 0.905, "diagonal: stars per bin at each stage (log)   ·   upper triangle: S/N-selected sample   ·   "
             "lower triangle: final D-41 candidates", ha="center", va="center", fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.89), pad=0.3, w_pad=0.3, h_pad=0.3)
    fig.savefig(a.out, dpi=300)
    print(a.out, [(lab, int(x.shape[0])) for lab, x in stages])


if __name__ == "__main__":
    sys.exit(main())
