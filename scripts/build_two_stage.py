#!/usr/bin/env python
"""Two-stage DESI RSP libraries (MaStar recipe) on the D-41 sample: stage-1 bin means, then
stage-2 spectral clustering at n_clusters = 4, 12, 36, 108, 342 (D-43), paired observed/model.

Run with ``python -I`` (reads retrieved data).  Decisions used (docs/DECISIONS.md):
  D-39  stage-1 bins (binning.bin_stars; widths 0.03/0.3/0.2/0.15, (min, max], kept if n >= 3);
        top-10 members per kept bin by SN_B (manifest desi_dr1_bins_d41_top10_SN_B); stars of bins
        with 1-2 members are kept as single-star stage-1 inputs (user: "preserve sparse-bin stars
        separately"); --no-sparse drops them (reference behaviour).
  D-44  every star dereddened with Fitzpatrick (1999), R_V = 3.1, before normalisation.
  D-45  (provisional) A0: neighbour estimate (dust.d45_a0) for cool stars with Teff < 4500 K and hot
        stars without GSP-Phot A0, where supported; GSP-Phot AZERO otherwise; stars without an A0
        are kept, not dereddened, flagged (MEMBERS A0_SOURCE/A0_STATUS, DEREDDENED = False).
  stage 1  unweighted mean over valid members per pixel (library.aggregate); parameters by
        binning.stage1_parameters (MaStar_Library.ipynb cell 43).
  stage 2  library.cluster_spectra (SpectralClustering, n_neighbors 3, seed 42, D-19) on the stage-1
        means at the pixels valid in every input (D-36); SPECTRA/ERROR = mean/std (ddof 0) of the
        stage-1 means (MaStar cell 50: bins weighted equally); PARAMETERS by library.mastar_parameters.
  D-46  library range = first..last pixel supported by every template; interior zero-contributor runs
        (<= 4 px) of a template are linearly interpolated (SPECTRA, ERROR, LSF_SIGMA; obs and model
        alike), NCONTRIB stays 0 there; header NGAPPX/NGAPTPL.
  D-42  PDFs: per-star mixtures (RVS, SP, Gaia log g) weighted so that every stage-1 input carries
        equal weight in its template (pdf_mixture.hierarchical_weights).
  D-48  (option 2, user 2026-11-18) H-alpha emission-line stars removed from the manifest by
        scripts/apply_emission_cut.py (--manifest data/interim/desi_dr1_bins_d41_top10_SN_B_d48.parquet);
        the bin assignment is unchanged and a kept bin is averaged over its remaining members.
The model library uses the observed library's labels unchanged.  Stage-1 arrays are cached
(--cache) so stage 2 can be rerun without preprocessing.
"""
import os
import argparse
import json
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from desi_lvm_rsp import binning as bn           # noqa: E402
from desi_lvm_rsp import catalog as cat          # noqa: E402
from desi_lvm_rsp import dust                   # noqa: E402
from desi_lvm_rsp import library as lib          # noqa: E402
from desi_lvm_rsp import pdf_mixture as pm       # noqa: E402
from desi_lvm_rsp import preprocess as pp        # noqa: E402

SEED = 42
N_CLUSTERS = (4, 12, 36, 108, 342)
REF = ROOT / "references" / "mstar-stlib-cl-12.fits.gz"
STORAGE = Path(os.environ.get("DESI_RSP_STORAGE", "."))
MANIFEST = ROOT / "data/interim/desi_dr1_bins_d41_top10_SN_B.parquet"
# approved manifests (content digest -> D-48 emission-line cut recorded in the headers)
APPROVED = {"65212d9677daf78f2c6ddfc7f5728a05273c0f75848492d99aeeaa56cb8a5718": "none (D-39.4)",
            # D-48 option 2 (user 2026-11-18): scripts/apply_emission_cut.py, 664 H-alpha emitters removed
            "e04c85945998431c950c9e65e2a7fb38e5de75ee04e591273131993df6c28b73": "D-48 opt2 Ha: T2 or EW<=-1 SN>=5",
            # D-51 (user 2026-12-29): scripts/apply_wd_cut.py, D-48 without log g > 6
            "31889dc450689675b48a655047cf90544241beeb2233cd13685d3aee42391fd9": "D-48 cut; D-51 no log g > 6",
            # D-53 (user 2026-12-29): scripts/apply_refill.py, D-48 plus 226 stars; then D-51
            "ad3e631cf1d18e208ebe7b146cb667ba5194ba43184ade35d23e2f7123cbdbad": "D-48 cut; D-53 refill",
            "1f2f25e3c5560c4889e7b143886bae96aac3f1cd89a64833884b7c10fc6d8997": "D-48 cut; D-53 refill; D-51 no log g > 6",
            # D-56 (user 2026-12-29): select_d56.py + clean_emission.py, D-53 plus the flagged luminous hot stars; then D-51
            "103476cf1c639431cad5c04258600ab14f4e3f1ebf9b4bc58f1ddf1c48713c10": "D-48 cut; D-53 refill; D-56 hot stars",
            "e916cd28f67b8b91253a57158049f0d92aafac20d16d0a31966e045fbb691316": "D-48; D-53 refill; D-56 hot stars; D-51 no log g > 6",
            # D-57 (user 2026-12-29): select_d57.py + clean_d57.py, D-56 plus hot stars with four parameters; then D-51
            "58851042ade2ea9503e9ba62f9c8fb2d102bff331948e2268a9f4a3b5abbc517": "D-48 cut; D-53; D-56, D-57 hot stars",
            "b34ee1562e7946c360df5e5852fe565885c54042076bbe5061249e86b09f7397": "D-48; D-53; D-56, D-57 hot; D-51 no log g > 6",
            # D-60 (user 2026-12-30): select_d60.py, D-57 plus the cool giants; then D-51
            "3d05a33ba908947d37d4e75529021762489aac4a3509a27daf22c1fc78f92592": "D-48 cut; D-53; D-56, D-57 hot; D-60 cool giants",
            "7b49d98c96e9261d3376194df758c61d678c9d8523930e16737cb6286b12f99e": "D-48; D-53; D-56, D-57, D-60; D-51 no log g > 6"}
CANDIDATES = ROOT / "data/interim/desi_dr1_quality_selected_d41.parquet"
FIXES = {"ivar_floor": 1e-3, "sp_linear": True}      # D-52, D-47 (option --fixes; off reproduces D-48)
CATALOG = Path(os.environ.get("DESI_MWSALL", "data/raw/mwsall-pix-iron.fits"))
EXT_MANIFEST = ROOT / "data/interim/desi_dr1_ext1000_proposed.parquet"
EXT_SPECTRA = ROOT / "data/interim/ext1000_spectra"
GAIA_COLS = ("PARALLAX", "PARALLAX_ERROR", "PHOT_G_MEAN_MAG", "AZERO_GSPPHOT", "AZERO_GSPPHOT_LOWER",
             "AZERO_GSPPHOT_UPPER")
SP_COLS = [f"SP_{p}{e}" for p in ("TEFF", "LOGG", "FEH", "ALPHAFE") for e in ("", "_ERR")] + \
          ["GAIA_AG_GSPPHOT", "GAIA_AG_GSPPHOT_LOWER", "GAIA_AG_GSPPHOT_UPPER"]
LSF_LABEL = {"LSFDEF": "approx: mean of mean native coadd sigma",
             "LSFEFF": (False, "not the effective template LSF"),
             "LSFNOTE": "omits mixture RMS and resampling broadening"}


def git_head():
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:                                  # noqa: BLE001
        return "unknown"


# ------------------------------------------------------------------ stage 1 (one input per task)
_G = {}
STAGE1_CODE = ("src/desi_lvm_rsp/preprocess.py", "src/desi_lvm_rsp/dust.py", "src/desi_lvm_rsp/library.py",
               "src/desi_lvm_rsp/binning.py", "scripts/build_two_stage.py")


def star_path(g, i):
    p = Path(g["spectra"]) / f"star_{int(g['STAR_ID'][i]):06d}.npz"
    if not p.exists() and g["IN_PILOT"][i]:
        p = EXT_SPECTRA / f"ext_{g['ext_by_tid'][int(g['TARGETID'][i])]:04d}.npz"
    return p


def stage1_fingerprint(man, dig, a, g):
    """review TS-R3: everything stage 1 depends on: manifest digest and options, the A0 actually
    associated with each star, model source and velocity, the spectra inventory (resolved file,
    size, mtime) and the source of the stage-1 code.  Returns (sha256 hex, components)."""
    import hashlib
    parts = {"manifest": dig, "no_sparse": bool(a.no_sparse), "rv": 3.1}
    if g.get("fixes"):
        parts["fixes"] = g["fixes"]
    h = hashlib.sha256(json.dumps(parts, sort_keys=True).encode())
    for k in ("A0", "SRC", "VEL"):
        h.update(k.encode()); h.update(np.ascontiguousarray(np.asarray(g[k])).tobytes())
    hi = hashlib.sha256()
    for i in range(len(g["STAR_ID"])):
        p = star_path(g, i)
        st = p.stat()
        hi.update(f"{p}|{st.st_size}|{st.st_mtime_ns}\n".encode())
    hc = hashlib.sha256()
    for f in STAGE1_CODE:
        hc.update((ROOT / f).read_bytes())
    parts["spectra_inventory_sha256"] = hi.hexdigest()
    parts["code_sha256"] = hc.hexdigest()
    h.update(parts["spectra_inventory_sha256"].encode()); h.update(parts["code_sha256"].encode())
    return h.hexdigest(), parts


def _init(g):
    _G.update(g)


def _stage1_input(rows):
    """Preprocess the member stars of one stage-1 input and average them (valid members per pixel)."""
    g = _G
    res = []
    for i in rows:
        tid = int(g["TARGETID"][i])
        p = star_path(g, i)
        s = dict(np.load(p))
        if int(s["TARGETID"]) != tid:
            raise RuntimeError(f"TARGETID mismatch in {p}")
        a0 = g["A0"][i]
        r = pp.process_star(s, g["SRC"][i], g["VEL"][i], a0=a0 if np.isfinite(a0) else None, **g.get("fixes", {}))
        res.append(r)
    flux = np.array([r["flux"] for r in res]); model = np.array([r["model"] for r in res])
    sig = np.array([r["sigma"] for r in res]); valid = np.array([r["valid"] for r in res])
    z = np.zeros(len(rows), int)
    mA, _, cnt = lib.aggregate(flux, valid, z)
    mB, _, _ = lib.aggregate(model, valid, z)
    ls, _, _ = lib.aggregate(sig, valid, z)
    per = [{"fnorm_obs": r["fnorm_obs"], "fnorm_mod": r["fnorm_mod"], "n_norm_pix": r["n_norm_pix"],
            "n_valid": int(r["valid"].sum()), "a0": r["a0_dereddened"]} for r in res]
    return mA[0].astype(np.float32), mB[0].astype(np.float32), ls[0].astype(np.float32), cnt[0].astype(np.int16), per


def worker_inputs(man, a):
    reg = np.asarray(man["REGIME"]).astype(str)
    # D-60: a cool star with SP parameters also takes the SP model
    src = np.where((reg == "hot_sp") | ((reg == "cool") & (np.asarray(man["TEFF_SOURCE"]).astype(str) == "SP")), "SPMOD", "RVMOD")
    vel = np.where(src == "SPMOD", np.asarray(man["SP_RV_ADOP"], float), np.asarray(man["RVS_VRAD"], float))
    ext, _ = cat.read_manifest(EXT_MANIFEST)
    ext_by_tid = {int(t): int(e) for t, e in zip(ext["TARGETID"], ext["EXT_ID"])}
    return {"spectra": a.spectra, "TARGETID": np.asarray(man["TARGETID"], np.int64),
            "STAR_ID": np.asarray(man["STAR_ID"], np.int64), "IN_PILOT": np.asarray(man["IN_PILOT"], bool),
            "fixes": FIXES if getattr(a, "fixes", False) else {}, "ext_by_tid": ext_by_tid, "A0": np.asarray(man["A0"], float), "SRC": src, "VEL": vel}


def stage1(man, a, rep, g):
    n = len(man["STAR_ID"])
    reg = np.asarray(man["REGIME"]).astype(str)
    kept = np.asarray(man["BIN_KEPT"], bool)
    use = kept | (not a.no_sparse)
    # stage-1 inputs: one per kept bin (manifest order of first appearance); one per sparse star
    key = np.where(kept, np.asarray(man["BIN_ID"], np.int64), -1 - np.arange(n))
    order, inp = {}, np.full(n, -1, np.int64)
    for i in np.flatnonzero(use):
        inp[i] = order.setdefault(int(key[i]), len(order))
    groups = [np.flatnonzero(inp == j) for j in range(len(order))]
    src, vel = g["SRC"], g["VEL"]
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(g,)) as pool:
        out = pool.map(_stage1_input, groups, chunksize=4)
    rep["stage1"] = {"n_inputs": len(groups), "n_bin_inputs": int(sum(kept[gr[0]] for gr in groups)),
                     "n_single_star_inputs": int(sum(not kept[gr[0]] for gr in groups)),
                     "n_stars_used": int(use.sum()), "wall_s": round(time.time() - t0, 1), "workers": a.workers}
    per = [None] * n
    for gr, o in zip(groups, out):
        for i, d in zip(gr, o[4]):
            per[i] = d
    S = {"mA": np.array([o[0] for o in out]), "mB": np.array([o[1] for o in out]),
         "lsf": np.array([o[2] for o in out]), "cnt": np.array([o[3] for o in out]),
         "inp": inp, "src": src, "vel": vel,
         "fnorm_obs": np.array([np.nan if d is None else d["fnorm_obs"] for d in per]),
         "fnorm_mod": np.array([np.nan if d is None else d["fnorm_mod"] for d in per]),
         "n_norm_pix": np.array([-1 if d is None else d["n_norm_pix"] for d in per]),
         "n_valid": np.array([-1 if d is None else d["n_valid"] for d in per]),
         "a0_used": np.array([np.nan if (d is None or d["a0"] is None) else d["a0"] for d in per]),
         "wave": pp.output_grid()[0]}
    return S


def load_inputs(a, rep):
    man, prov = cat.read_manifest(a.manifest)
    dig = cat.manifest_digest(man)
    if dig not in APPROVED:
        raise SystemExit(f"manifest digest {dig} is not an approved manifest")
    rep["emission_cut"] = APPROVED[dig]
    rows = np.asarray(man["MWSALL_ROW"], np.int64)
    import pyarrow.parquet as pq
    t = pq.read_table(a.candidates, columns=["MWSALL_ROW"] + SP_COLS).to_pydict()
    pos = {int(r): k for k, r in enumerate(t["MWSALL_ROW"])}
    k = np.array([pos[int(r)] for r in rows])
    for c in SP_COLS:
        man[c] = np.asarray(t[c], float)[k]
    from astropy.io import fits
    with fits.open(CATALOG, memmap=True) as h:
        for c in GAIA_COLS:
            man["G_" + c] = np.asarray(h["GAIA"].data[c])[rows].astype(float)
        # D-45 reference stars: the whole D-41 candidate set (cool, 5000-7000 K, A0, parallax/error > 5)
        r = pq.read_table(a.candidates, columns=["MWSALL_ROW", "REGIME", "FINAL_TEFF", "TARGET_RA",
                                               "TARGET_DEC"]).to_pydict()
        rr = np.asarray(r["MWSALL_ROW"], np.int64)
        gd = {c: np.asarray(h["GAIA"].data[c])[rr].astype(float) for c in ("AZERO_GSPPHOT", "PARALLAX", "PARALLAX_ERROR")}
    ref = dust.d45_reference(r["REGIME"], np.asarray(r["FINAL_TEFF"], float), gd["AZERO_GSPPHOT"], gd["PARALLAX"],
                             gd["PARALLAX_ERROR"], np.asarray(r["TARGET_RA"], float), np.asarray(r["TARGET_DEC"], float))
    d45 = dust.d45_a0(man["REGIME"], man["FINAL_TEFF"], man["G_AZERO_GSPPHOT"], man["G_PARALLAX"],
                      man["G_PARALLAX_ERROR"], man["TARGET_RA"], man["TARGET_DEC"], ref)
    man["A0"] = d45["A0"]
    for k in ("SOURCE", "STATUS", "NNB", "RADIUS", "SCATTER"):
        man["A0_" + k] = d45[k]
    rep["d45_reference_stars"] = int(ref[0].size)
    rep["manifest_content_digest"] = dig
    rep["n_stars"] = int(rows.size)
    return man, dig


def components_for(man):
    teff = np.asarray(man["FINAL_TEFF"], float)
    gl, gle = pm.gaia_logg(teff, np.asarray(man["FINAL_TEFF_ERR"], float), man["G_PHOT_G_MEAN_MAG"],
                           man["G_PARALLAX"], man["G_PARALLAX_ERROR"], man["GAIA_AG_GSPPHOT"],
                           man["GAIA_AG_GSPPHOT_LOWER"], man["GAIA_AG_GSPPHOT_UPPER"])
    star = {k: man[k] for k in man if k.startswith(("FINAL_", "SP_"))}
    star["REGIME"] = man["REGIME"]
    star["GAIA_LOGG"], star["GAIA_LOGG_ERR"] = gl, gle
    return pm.components(star), gl, gle


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--candidates", default=str(CANDIDATES), help="candidate table (SP columns, D-45 reference stars)")
    ap.add_argument("--spectra", default=str(STORAGE / "data/interim/bins_d41_top10_spectra"))
    ap.add_argument("--cache", default=str(STORAGE / "data/interim/two_stage_d41_stage1.npz"))
    ap.add_argument("--out-dir", default=str(ROOT / "data/processed/two_stage_d41"))
    ap.add_argument("--report-dir", default=str(ROOT / "reports/17_two_stage_d41"))
    ap.add_argument("--n-clusters", type=int, nargs="+", default=list(N_CLUSTERS))
    ap.add_argument("--label", default="d41ts")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--no-sparse", action="store_true")
    ap.add_argument("--fixes", action="store_true", help="D-47 (SPMOD mapping) and D-52 (negligible-weight pixels)")
    ap.add_argument("--smoke", action="store_true",
                    help="pipeline test only: restrict to the manifest stars already in ext1000 (not a library)")
    a = ap.parse_args(argv)
    if a.smoke:
        # review TS-R4: a smoke run never writes to production destinations or labels
        prod = {"cache": ap.get_default("cache"), "out_dir": ap.get_default("out_dir"),
                "report_dir": ap.get_default("report_dir")}
        clash = [k for k, v in prod.items() if Path(getattr(a, k)).resolve() == Path(v).resolve()]
        if clash:
            raise SystemExit(f"--smoke refuses production destinations ({', '.join(clash)}); give scratch paths")
        if not a.label.endswith("-smoke"):
            a.label += "-smoke"
    od, rd = Path(a.out_dir), Path(a.report_dir)
    od.mkdir(parents=True, exist_ok=True); rd.mkdir(parents=True, exist_ok=True)
    rep = {"problems": [], "git_head": git_head(), "no_sparse": a.no_sparse, "smoke_test": bool(a.smoke)}
    man, dig = load_inputs(a, rep)
    if a.smoke:
        sel = np.asarray(man["IN_PILOT"], bool)
        man = {k: np.asarray(v)[sel] for k, v in man.items()}
        dig = dig + "-smoke"
        rep["n_stars"] = int(sel.sum())
    n = rep["n_stars"]
    reg = np.asarray(man["REGIME"]).astype(str)

    g = worker_inputs(man, a)
    fp, fp_parts = stage1_fingerprint(man, dig, a, g)
    rep["stage1_fingerprint"] = {"sha256": fp, **fp_parts}
    cache = Path(a.cache)
    if cache.exists():
        S = dict(np.load(cache, allow_pickle=False))
        if "fingerprint" not in S or str(S["fingerprint"]) != fp:
            raise SystemExit(f"{cache} does not match the current stage-1 inputs/code (fingerprint); "
                             "remove it to rebuild")
        rep["stage1"] = json.loads(str(S["stage1_report"]))
        rep["stage1"]["from_cache"] = str(cache)
    else:
        S = stage1(man, a, rep, g)
        rep["stage1"]["git_head"] = rep["git_head"]
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, digest=dig, no_sparse=a.no_sparse, fingerprint=fp, stage1_report=json.dumps(rep["stage1"]),
                 **{k: v for k, v in S.items()})
        rep["stage1"]["cache"] = str(cache)
    wave, inp = S["wave"], S["inp"]
    used = inp >= 0
    n_in = S["mA"].shape[0]
    bad = used & ~((S["n_norm_pix"] > 0) & np.isfinite(S["fnorm_obs"]) & (S["fnorm_obs"] > 0)
                   & np.isfinite(S["fnorm_mod"]) & (S["fnorm_mod"] > 0))
    if bad.any():
        rep["problems"].append(f"{int(bad.sum())} stars with undefined normalisation: STAR_ID "
                               f"{np.asarray(man['STAR_ID'])[bad][:20].tolist()}")
        return finish(rep, rd, 2)
    dered = np.isfinite(S["a0_used"])
    src_, st_ = np.asarray(man["A0_SOURCE"]).astype(str), np.asarray(man["A0_STATUS"]).astype(str)
    if np.any((np.isfinite(S["a0_used"]) != np.isfinite(np.asarray(man["A0"], float)))[used]):
        rep["problems"].append("stage-1 dereddening does not match the D-45 A0 policy")
        return finish(rep, rd, 2)
    rep["dereddening"] = {"law": "Fitzpatrick 1999, R_V 3.1; A0 per D-45 (provisional)",
                          "policy": "EMPIRICAL neighbour A0 for cool Teff < 4500 K and hot stars without GSP-Phot "
                                    "A0, where supported; GSPPHOT otherwise; NONE (not dereddened, flagged) "
                                    "where unavailable; A0 uncertainty not propagated",
                          "n_reference_stars": rep.get("d45_reference_stars"),
                          "by_regime_source_status": dict(zip(*[x.tolist() for x in np.unique(
                              np.char.add(np.char.add(reg[used], "/"), np.char.add(np.char.add(src_[used], "/"), st_[used])),
                              return_counts=True)])),
                          "n_dereddened": int((used & dered).sum()),
                          "n_not_dereddened_by_regime": {r: int((used & ~dered & (reg == r)).sum())
                                                         for r in ("cool", "hot_rvs", "hot_sp")},
                          "a0_p50_p90_p99": np.percentile(S["a0_used"][used & dered], [50, 90, 99]).tolist()}

    # ------------------------------------------------------------ stage-1 parameter table (ORG_PARAM)
    ln10 = np.log(10.0)
    teff = np.asarray(man["FINAL_TEFF"], float)
    star_org = {"TEFF": np.log10(teff), "LOGG": np.asarray(man["FINAL_LOGG"], float),
                "MET": np.asarray(man["FINAL_FEH"], float), "ALPHAM": np.asarray(man["FINAL_ALPHAFE"], float)}
    orgs = {}
    for k, fn in (("A", S["fnorm_obs"]), ("B", S["fnorm_mod"])):
        p = bn.stage1_parameters({**{c: v[used] for c, v in star_org.items()}, "FNORM": fn[used]}, inp[used])
        orgs[k] = {c: np.asarray(p[c], np.int64 if c == "N_ST" else np.float32) for c in lib.ORG_COLUMNS}
    bin_id_of_input = np.full(n_in, -1, np.int64)
    bin_id_of_input[inp[used]] = np.where(np.asarray(man["BIN_KEPT"], bool), np.asarray(man["BIN_ID"], np.int64), -1)[used]
    bin_n_of_input = np.zeros(n_in, np.int64)
    bin_n_of_input[inp[used]] = np.asarray(man["BIN_N"], np.int64)[used]

    # ------------------------------------------------------------ D-42 components
    comp, gl, gle = components_for(man)
    keep_c = used[comp["STAR"]]
    comp = {k: v[keep_c] for k, v in comp.items()}
    rep["pdf_components_stars"] = {c: int(np.unique(comp["STAR"][comp["COMPONENT"] == c]).size) for c in ("RVS", "SP", "GAIA")}

    # ------------------------------------------------------------ stage 2: features
    valid_in = S["cnt"] > 0
    feat = valid_in.all(0)
    X = S["mA"][:, feat].astype(np.float64)
    ncomp, comp_lab = lib.knn_graph_components(X)
    import sklearn
    rep["stage2_features"] = {"n_inputs": n_in, "n_features_px": int(feat.sum()),
                              "feature_range_A": [float(wave[feat][0]), float(wave[feat][-1])] if feat.any() else None,
                              "knn3_graph_components": ncomp,
                              "largest_component_frac": float(np.bincount(comp_lab).max() / n_in)}
    rep["versions"] = {"sklearn": sklearn.__version__, "numpy": np.__version__}
    from inspect_inputs import check_lvmdap_contract, lvmdap_contract_warnings
    rep["libraries"] = {}
    for ncl in a.n_clusters:
        t1 = time.time()
        cl_in = lib.cluster_spectra(X, ncl, SEED).astype(np.int32)
        e = {"cluster_sizes_inputs": np.bincount(cl_in, minlength=ncl).tolist(), "wall_s": round(time.time() - t1, 1)}
        e["cluster_sizes_stars"] = np.bincount(cl_in[inp[used]], minlength=ncl).tolist()
        mA, sA, cnt = lib.aggregate(S["mA"].astype(float), valid_in, cl_in)
        mB, sB, cntB = lib.aggregate(S["mB"].astype(float), valid_in, cl_in)
        lsf, _, _ = lib.aggregate(S["lsf"].astype(float), valid_in, cl_in)
        assert np.array_equal(cnt, cntB)
        try:   # D-46: range first..last fully supported pixel; interior runs <= 4 px filled, NCONTRIB 0
            i0, i1, runs = lib.d46_range_and_gaps(cnt)
        except ValueError as err:
            rep["problems"].append(f"n={ncl}: {err}")
            rep["libraries"][ncl] = e
            continue
        n_gap = int(sum(r[2] - r[1] for r in runs))
        e["support"] = {"first_A": float(wave[i0]) if i0 is not None else None,
                        "last_A": float(wave[i1]) if i1 is not None else None,
                        "interior_zero_contributor_px": n_gap,
                        "d46_filled_runs": [{"template": int(t), "first_A": float(wave[s]), "last_A": float(wave[en - 1]),
                                             "n_px": int(en - s)} for t, s, en in runs]}
        if i0 is None:
            rep["problems"].append(f"n={ncl}: no pixel is supported by every template")
            rep["libraries"][ncl] = e
            continue
        if runs:
            mA, sA, mB, sB, lsf = (lib.fill_gaps(x, runs) for x in (mA, sA, mB, sB, lsf))
        sl = slice(i0, i1 + 1)
        w = wave[sl]
        # PDFs: component weight = W (1/n_comp per star) * 1/(stars in input * inputs in template)
        tmpl, hw = pm.hierarchical_weights(comp["STAR"], inp, {j: int(cl_in[j]) for j in range(n_in)})
        corg = {c: comp[c] for c in ("TEFF", "e_TEFF", "LOGG", "e_LOGG", "MET", "e_MET", "ALPHAM", "e_ALPHAM")}
        fb = []
        pdfs = lib.pdf_cubes(corg, tmpl, limits=lib.DESI_PDF_LIMITS, zero_width_fallback=True, stats=fb,
                             weights=pm.projection_weights(comp, hw))
        e["pdf_zero_width_fallbacks"] = len(fb)
        for idx, cube in pdfs.items():
            if not np.all(np.isfinite(cube)):
                rep["problems"].append(f"n={ncl}: PDF HDU {idx} non-finite")
        members = {"STAR_ID": np.asarray(man["STAR_ID"], np.int64)[used],
                   "TARGETID": np.asarray(man["TARGETID"], np.int64)[used],
                   "INPUT": inp[used].astype(np.int32), "cluster": cl_in[inp[used]],
                   "BIN_ID": np.asarray(man["BIN_ID"], np.int64)[used],
                   "BIN_KEPT": np.asarray(man["BIN_KEPT"], bool)[used],
                   "BIN_N": np.asarray(man["BIN_N"], np.int64)[used],
                   "REGIME": reg[used], "MODEL_SOURCE": S["src"][used], "VEL_KMS": S["vel"][used],
                   "FINAL_TEFF_K": teff[used], "FINAL_LOGG": star_org["LOGG"][used],
                   "FINAL_FEH": star_org["MET"][used], "FINAL_ALPHAFE": star_org["ALPHAM"][used],
                   "GAIA_LOGG": gl[used], "GAIA_LOGG_ERR": gle[used],
                   "N_PDF_COMP": np.bincount(comp["STAR"][comp["W_NOGRAV"] > 0], minlength=n)[used].astype(np.int16) +
                                 np.bincount(comp["STAR"][comp["COMPONENT"] == "GAIA"], minlength=n).clip(0, 1)[used].astype(np.int16),
                   "A0_DERED": S["a0_used"][used], "DEREDDENED": dered[used],
                   "A0_SOURCE": src_[used], "A0_STATUS": st_[used],
                   "A0_NNB": np.asarray(man["A0_NNB"], np.int32)[used],
                   "A0_RADIUS": np.asarray(man["A0_RADIUS"], np.float32)[used],
                   "A0_NBSCAT": np.asarray(man["A0_SCATTER"], np.float32)[used],
                   "FNORM_OBS": S["fnorm_obs"][used].astype(np.float32),
                   "FNORM_MOD": S["fnorm_mod"][used].astype(np.float32),
                   "N_VALID_PX": S["n_valid"][used].astype(np.int32)}
        common = {"LIBVER": f"{a.label}-1", "NCLUST": ncl, "CLSEED": SEED, "CLFEATPX": int(feat.sum()),
                  "TWOSTAGE": (True, "stage-1 bin means (D-39), then clustering"),
                  "NINPUTS": n_in, "NSTARS": int(used.sum()), "SPARSE": (not a.no_sparse, "sparse-bin stars as inputs"),
                  "DERED": "F99 RV3.1; A0 GSPPHOT/EMPIRICAL (D-44, D-45)", "PDFMIX": "RVS+SP+GAIA logg (D-42)",
                  "AIRORVAC": "air", "VACAIR": "Morton2000", "RESTFRM": "stellar rest, model-source velocity",
                  "DOPPLER": "relativistic", "NORMWIN": "5450-5550 median", "FNORMUNI": "erg/s/cm2/A",
                  "ERRMODE": "MaStar: std of stage-1 means ddof0", "GITHEAD": git_head()[:40],
                  "S1GITHD": str(rep["stage1"].get("git_head", "unknown"))[:40], "S1FPRINT": fp[:64],
                  "SMOKE": (bool(a.smoke), "pipeline test only, not a library"),
                  "MANIFDIG": dig[:64], "MANIFSFX": dig[64:] or "none", "SKLEARN": sklearn.__version__, "PDFLGLIM": "-0.5 9.0 (MaStar: -0.5 5.5)",
                  "PDFZWFB": len(fb), "EMLCUT": (rep["emission_cut"], "emission-line star cut"),
                  **({"FIXES": ("D-47 D-52", "SPMOD mapping; ivar < 1e-3 local median")} if a.fixes else {}),
                  "NGAPPX": (n_gap, "D-46 interpolated zero-contributor px (NCONTRIB 0)"),
                  "NGAPTPL": (len({r[0] for r in runs}), "D-46 templates with interpolated px")}
        e["files"] = {}
        for k, mean, std, label, lsfx in (
                ("A", mA, sA, "OBSERVED", {"LSFSRC": "coadd RESOLUTION 2nd moment, rest-frame air", **LSF_LABEL}),
                ("B", mB, sB, "MODEL", {"LSFSRC": "paired OBSERVED LSF (model LSF not verified)", **LSF_LABEL,
                                        "MODLSF": "unverified"})):
            org = {**orgs[k], "cluster": cl_in}
            params = lib.mastar_parameters(org, cl_in)
            if not all(np.all(np.isfinite(x)) for x in (mean[:, sl], std[:, sl], lsf[:, sl])):
                rep["problems"].append(f"n={ncl} library {k}: non-finite values")
                continue
            hl = lib.build_hdulist(REF, w, mean[:, sl], std[:, sl], params, org, pdfs, lsf[:, sl], cnt[:, sl],
                                   members, {**common, "LIBTYPE": label}, lsfx, limits=lib.DESI_PDF_LIMITS)
            p = od / f"desi-{a.label}-{'obs' if k == 'A' else 'mod'}-cl-{ncl}.fits"
            hl.writeto(p, overwrite=True)
            e["files"][k] = {"path": str(p), "sha256": cat.sha256_file(p),
                             "lvmdap_contract": check_lvmdap_contract(p), "lvmdap_warnings": lvmdap_contract_warnings(p)}
            if e["files"][k]["lvmdap_contract"]:
                rep["problems"].append(f"n={ncl} library {k} fails the LVM-DAP reader contract")
            if k == "A":
                e["parameters_A"] = {kk: np.asarray(v).tolist() for kk, v in params.items()}
        with np.errstate(invalid="ignore"):
            d = mA[:, sl] - mB[:, sl]
        e["obs_minus_model_median_abs"] = float(np.nanmedian(np.abs(d)))
        rep["libraries"][ncl] = e
        print(f"n={ncl}: inputs/cluster min {min(e['cluster_sizes_inputs'])} max {max(e['cluster_sizes_inputs'])}; "
              f"{e['wall_s']} s", flush=True)
    return finish(rep, rd, 1 if rep["problems"] else 0)


def finish(rep, rd, rc):
    rep["exit_code"] = rc
    (Path(rd) / "17_build_summary.json").write_text(json.dumps(rep, indent=1, default=str))
    short = {k: v for k, v in rep.items() if k != "libraries"}
    short["libraries"] = {k: {kk: vv for kk, vv in v.items() if kk not in ("parameters_A", "cluster_sizes_stars",
                                                                         "cluster_sizes_inputs")}
                          for k, v in rep.get("libraries", {}).items()}
    print(json.dumps(short, indent=1, default=str))
    return rc


if __name__ == "__main__":
    sys.exit(main())
