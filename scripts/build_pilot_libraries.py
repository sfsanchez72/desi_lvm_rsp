#!/usr/bin/env python
"""Build the paired 100-star pilot RSP libraries (observed = Library A, model = Library B).

Run with ``python -I`` (reads retrieved data).  All settings are the user's pilot decisions of
2026-11-14 (docs/DECISIONS.md); the module docstrings of preprocess.py and library.py list them.
Pilot-only operational settings recorded here: n_clusters = 10 (user), random_state = 42.

Clustering features: the normalised observed spectra on the output pixels where every star has
a valid paired pixel (no value is fabricated for the clustering input).  The model library uses
the observed library's labels unchanged (identical membership).

Stops (exit 2) without writing libraries if: a star has no valid pixel in the normalisation
window; the supported interval has interior zero-contributor pixels; any written value is
non-finite; the LVM-DAP reader contract fails.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from desi_lvm_rsp import catalog as cat          # noqa: E402
from desi_lvm_rsp import library as lib          # noqa: E402
from desi_lvm_rsp import preprocess as pp        # noqa: E402

N_CLUSTERS = 10
SEED = 42
REF = ROOT / "references" / "mstar-stlib-cl-12.fits.gz"
# review LIB-R1: LSF_SIGMA is a weighted arithmetic mean of native coadd sigma (arm weights, then
# cluster mean); it omits mixture (RMS) and resampling/interpolation broadening.
LSF_LABEL = {"LSFDEF": "approx: weighted mean of native coadd sigma",
             "LSFEFF": (False, "not the effective template LSF"),
             "LSFNOTE": "omits mixture RMS and resampling broadening"}


def git_head():
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:                                  # noqa: BLE001
        return "unknown"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(ROOT / "data/interim/desi_dr1_pilot_proposed.parquet"))
    ap.add_argument("--spectra", default=str(ROOT / "data/interim/pilot_spectra"))
    ap.add_argument("--out-dir", default=str(ROOT / "data/processed/pilot"))
    ap.add_argument("--report-dir", default=str(ROOT / "reports/05_pilot_libraries"))
    ap.add_argument("--no-plots", action="store_true")
    # ~1000-star extension (user instruction 2026-11-14): same recipe, other manifest and label
    ap.add_argument("--id-column", default="PILOT_ID")
    ap.add_argument("--prefix", default="pilot")
    ap.add_argument("--width", type=int, default=3)
    ap.add_argument("--n-clusters", type=int, default=N_CLUSTERS)
    ap.add_argument("--label", default="pilot")
    ap.add_argument("--report-prefix", default="05")
    a = ap.parse_args(argv)
    ncl = a.n_clusters
    od, rd = Path(a.out_dir), Path(a.report_dir)
    od.mkdir(parents=True, exist_ok=True); rd.mkdir(parents=True, exist_ok=True)
    man, prov = cat.read_manifest(a.manifest)
    dig = cat.manifest_digest(man)
    reg = np.asarray(man["REGIME"]).astype(str)
    n = reg.size
    t0 = time.time()
    rep = {"manifest_content_digest": dig, "n_stars": n, "problems": []}

    # ------------------------------------------------------------ per-star preprocessing
    src = np.where(reg == "hot_sp", "SPMOD", "RVMOD")
    vel = np.where(src == "SPMOD", np.asarray(man["SP_RV_ADOP"], float), np.asarray(man["RVS_VRAD"], float))
    vsrc = np.where(src == "SPMOD", "SP_RV_ADOP", "RVS_VRAD")
    res = []
    for i, pid in enumerate(man[a.id_column]):
        s = dict(np.load(Path(a.spectra) / f"{a.prefix}_{int(pid):0{a.width}d}.npz"))
        r = pp.process_star(s, src[i], vel[i])
        if not (r["n_norm_pix"] > 0 and np.isfinite(r["fnorm_obs"]) and r["fnorm_obs"] > 0
                and np.isfinite(r["fnorm_mod"]) and r["fnorm_mod"] > 0):
            rep["problems"].append(f"P{int(pid)}: normalisation undefined (n_pix {r['n_norm_pix']}, "
                                   f"FNORM obs {r['fnorm_obs']}, mod {r['fnorm_mod']})")
        res.append(r)
    t_pre = time.time() - t0
    wave = res[0]["wave"]
    flux = np.array([r["flux"] for r in res]); err = np.array([r["err"] for r in res])
    model = np.array([r["model"] for r in res]); sig = np.array([r["sigma"] for r in res])
    valid = np.array([r["valid"] for r in res])
    rep["per_star"] = {"n_valid_output_px_p0_50_100": np.percentile(valid.sum(1), [0, 50, 100]).tolist(),
                       "n_norm_pix_min": int(min(r["n_norm_pix"] for r in res)),
                       "fnorm_obs_over_mod_p5_50_95": np.percentile([r["fnorm_obs"] / r["fnorm_mod"] for r in res],
                                                                    [5, 50, 95]).tolist()}
    if rep["problems"]:
        return finish(rep, rd, 2, a.report_prefix)

    # ------------------------------------------------------------ clustering (observed library)
    feat = valid.all(0)
    X = flux[:, feat]
    ncomp, comp_lab = lib.knn_graph_components(X)
    t1 = time.time()
    cluster = lib.cluster_spectra(X, ncl, SEED).astype(np.int32)
    t_cl = time.time() - t1
    rep["clustering"] = {"n_clusters": ncl, "random_state": SEED, "n_features_px": int(feat.sum()),
                         "feature_range_A": [float(wave[feat][0]), float(wave[feat][-1])],
                         "knn3_graph_components": ncomp,
                         "component_sizes": np.bincount(comp_lab).tolist(),
                         "cluster_sizes": np.bincount(cluster, minlength=ncl).tolist(),
                         "wall_s": round(t_cl, 2)}
    import sklearn
    rep["versions"] = {"sklearn": sklearn.__version__, "numpy": np.__version__}
    # determinism check: same labels on a second run
    cl2 = lib.cluster_spectra(X, ncl, SEED)
    rep["clustering"]["rerun_identical"] = bool(np.array_equal(cl2, cluster))

    # ------------------------------------------------------------ aggregation and trimming
    mA, sA, cnt = lib.aggregate(flux, valid, cluster)
    mB, sB, cntB = lib.aggregate(model, valid, cluster)
    lsf, _, _ = lib.aggregate(sig, valid, cluster)
    assert np.array_equal(cnt, cntB)
    i0, i1, interior = lib.supported_interval(cnt)
    rep["support"] = {"first_A": float(wave[i0]) if i0 is not None else None,
                      "last_A": float(wave[i1]) if i1 is not None else None,
                      "n_px": int(i1 - i0 + 1) if i0 is not None else 0,
                      "interior_zero_contributor_px": interior,
                      "min_contributors_per_cluster": cnt[:, i0:i1 + 1].min(1).tolist() if i0 is not None else None,
                      "reference_px_not_written": int(wave.size - (i1 - i0 + 1)) if i0 is not None else wave.size}
    if i0 is None or interior:
        rep["problems"].append(f"supported interval has {interior} interior zero-contributor pixels: stop for decision")
        return finish(rep, rd, 2, a.report_prefix)
    sl = slice(i0, i1 + 1)
    w = wave[sl]

    # ------------------------------------------------------------ parameters, PDFs, members
    ln10 = np.log(10.0)
    teff = np.asarray(man["FINAL_TEFF"], float)
    base = {"N_ST": np.ones(n, np.int64),
            "TEFF": np.float32(np.log10(teff)), "LOGG": np.float32(man["FINAL_LOGG"]),
            "MET": np.float32(man["FINAL_FEH"]), "ALPHAM": np.float32(man["FINAL_ALPHAFE"])}
    errs = {"e_TEFF": np.float32(np.asarray(man["FINAL_TEFF_ERR"], float) / (teff * ln10)),
            "e_LOGG": np.float32(man["FINAL_LOGG_ERR"]), "e_MET": np.float32(man["FINAL_FEH_ERR"]),
            "e_ALPHAM": np.float32(man["FINAL_ALPHAFE_ERR"])}
    fn = {"A": np.float32([r["fnorm_obs"] for r in res]), "B": np.float32([r["fnorm_mod"] for r in res])}
    orgs = {k: {**base, "FNORM": fn[k], **errs, "cluster": cluster} for k in "AB"}
    fallback = []
    pdfs = lib.pdf_cubes(orgs["A"], cluster, limits=lib.DESI_PDF_LIMITS, zero_width_fallback=True,
                         stats=fallback)
    rep["pdf_zero_width_fallbacks"] = fallback
    for idx, cube in pdfs.items():
        if not np.all(np.isfinite(cube)):
            rep["problems"].append(f"PDF HDU {idx} has non-finite values")
    out_of_pdf = {c: int(((base[c] < lib.DESI_PDF_LIMITS[c][0]) | (base[c] > lib.DESI_PDF_LIMITS[c][1])).sum())
                  for c in ("TEFF", "LOGG", "MET", "ALPHAM")}
    rep["members_outside_PDF_limits"] = out_of_pdf
    members = {a.id_column: np.asarray(man[a.id_column], np.int64), "TARGETID": np.asarray(man["TARGETID"], np.int64),
               "cluster": cluster, "REGIME": reg, "MODEL_SOURCE": src, "VEL_SOURCE": vsrc,
               "VEL_KMS": vel, "FINAL_TEFF_K": teff, "FNORM_OBS": fn["A"], "FNORM_MOD": fn["B"],
               "N_VALID_PX": valid[:, sl].sum(1).astype(np.int32)}
    common = {"LIBVER": f"{a.label}-1", "NCLUST": ncl, "CLSEED": SEED, "CLFEATPX": int(feat.sum()),
              "AIRORVAC": "air", "VACAIR": "Morton2000", "RESTFRM": "stellar rest, model-source velocity",
              "DOPPLER": "relativistic", "NORMWIN": "5450-5550 median", "FNORMUNI": "erg/s/cm2/A",
              "ERRMODE": "MaStar: member std ddof0", "GITHEAD": git_head()[:40], "MANIFDIG": dig[:64],
              "SKLEARN": sklearn.__version__, "PDFLGLIM": "-0.5 9.0 (MaStar: -0.5 5.5)",
              "PDFZWFB": len(fallback)}
    params = {}
    paths = {}
    for k, mean, std, label, lsfx in (
            ("A", mA, sA, "OBSERVED", {"LSFSRC": "coadd RESOLUTION 2nd moment, rest-frame air",
                                       **LSF_LABEL}),
            ("B", mB, sB, "MODEL", {"LSFSRC": "paired OBSERVED LSF (model LSF not verified)", **LSF_LABEL,
                                    "MODLSF": "unverified"})):
        params[k] = lib.mastar_parameters(orgs[k], cluster)
        for arr, nm in ((mean[:, sl], "SPECTRA"), (std[:, sl], "ERROR"), (lsf[:, sl], "LSF_SIGMA")):
            if not np.all(np.isfinite(arr)):
                rep["problems"].append(f"library {k} {nm} has non-finite values")
        hl = lib.build_hdulist(REF, w, mean[:, sl], std[:, sl], params[k], orgs[k], pdfs, lsf[:, sl],
                               cnt[:, sl], members, {**common, "LIBTYPE": label}, lsfx,
                               limits=lib.DESI_PDF_LIMITS)
        p = od / f"desi-{a.label}-{'obs' if k == 'A' else 'mod'}-cl-{ncl}.fits"
        if not rep["problems"]:
            hl.writeto(p, overwrite=True)
            paths[k] = str(p)
    if rep["problems"]:
        return finish(rep, rd, 2, a.report_prefix)

    # ------------------------------------------------------------ checks on written files
    from inspect_inputs import check_lvmdap_contract, lvmdap_contract_warnings
    rep["files"] = {}
    for k, p in paths.items():
        rep["files"][k] = {"path": p, "sha256": cat.sha256_file(p), "lvmdap_contract": check_lvmdap_contract(p),
                           "lvmdap_warnings": lvmdap_contract_warnings(p)}
        if rep["files"][k]["lvmdap_contract"]:
            rep["problems"].append(f"library {k} fails the LVM-DAP reader contract")
    rep["parameters_A"] = {kk: np.asarray(v).tolist() for kk, v in params["A"].items()}
    rep["timing_s"] = {"preprocess_100": round(t_pre, 1), "clustering": round(t_cl, 2),
                       "total": round(time.time() - t0, 1)}
    # paired comparison: per-cluster obs vs model mean spectra
    with np.errstate(invalid="ignore"):
        d = (mA[:, sl] - mB[:, sl])
    rep["obs_minus_model_cluster_mean"] = {"median_abs": float(np.median(np.abs(d))),
                                           "p99_abs": float(np.percentile(np.abs(d), 99))}
    if not a.no_plots:
        plots(w, mA[:, sl], mB[:, sl], lsf[:, sl], cnt[:, sl], cluster, members, rd, a.report_prefix)
    return finish(rep, rd, 1 if rep["problems"] else 0, a.report_prefix)


def finish(rep, rd, rc, pre="05"):
    rep["exit_code"] = rc
    (Path(rd) / f"{pre}_build_summary.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: v for k, v in rep.items() if k != "parameters_A"}, indent=1, default=str))
    return rc


def plots(w, mA, mB, lsf, cnt, cluster, members, rd, pre="05"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = mA.shape[0]
    show = np.unique(np.linspace(0, k - 1, min(k, 12)).astype(int))    # at most 12 panels
    fig, ax = plt.subplots(show.size, 1, figsize=(12, 1.6 * show.size), sharex=True)
    for j, i in enumerate(show):
        ax[j].plot(w, mA[i], color="0.3", lw=0.6, label="observed (A)")
        ax[j].plot(w, mB[i], color="C3", lw=0.6, alpha=0.8, label="model (B)")
        m = cluster == i
        regs = ", ".join(f"{r}:{int((members['REGIME'][m] == r).sum())}" for r in ("cool", "hot_rvs", "hot_sp")
                         if (members["REGIME"][m] == r).any())
        ax[j].text(0.01, 0.75, f"cluster {i}  N={int(m.sum())}  [{regs}]", transform=ax[j].transAxes, fontsize=7)
    ax[0].legend(fontsize=7, loc="upper right"); ax[-1].set_xlabel("rest-frame air wavelength [A]")
    fig.tight_layout(); fig.savefig(Path(rd) / f"{pre}_cluster_spectra_obs_vs_model.png", dpi=100); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
    for i in range(k):
        ax[0].plot(w, lsf[i], lw=0.7); ax[1].plot(w, cnt[i], lw=0.7)
    ax[0].set(xlabel="wavelength [A]", ylabel="native sigma summary [A]", title="LSF_SIGMA (approx. native-width summary)")
    ax[1].set(xlabel="wavelength [A]", ylabel="contributors", title="NCONTRIB extension")
    fig.tight_layout(); fig.savefig(Path(rd) / f"{pre}_lsf_and_contributors.png", dpi=100); plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
