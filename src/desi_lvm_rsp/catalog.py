"""Milestone 2: chunked scan of the DESI DR1 MWS VAC into an S/N candidate manifest.

What this module does (and only this):

* reads ``mwsall-pix-iron.fits`` (RVTAB, SPTAB, FIBERMAP, SCORES, GAIA) in row chunks
  through a memory map, after verifying equal row counts in all five extensions and
  row-by-row TARGETID equality of SPTAB/FIBERMAP/SCORES with RVTAB.  GAIA has no TARGETID
  column: it is joined by row position (the catalogue's own row association), which is not
  independently verified here;
* keeps every row whose S/N exceeds the configured threshold in **at least one** of the
  candidate S/N definitions (``SN_DEFINITIONS``).  This superset is used because the S/N
  definition itself is undecided (D-01); each definition's pass/fail is stored per row;
* carries both parameter sources (RVS = RVSpecFit/RVTAB, SP = FERRE/SPTAB; D-04 open) with
  their uncertainties, all identifiers needed to retrieve coadds, RVMOD and SPMOD, and
  quality information **as recorded flags, never applied as cuts** (D-02, D-03, D-05 open);
* writes the manifest as Parquet in catalogue row order (deterministic; no randomness).

No coverage-driven subsampling is implemented: its method, scales, weights and budget are
unapproved (D-18 / "coverage optimization scales/weighting" in docs/DECISIONS.md).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field

import numpy as np

# ----------------------------------------------------------------------------- constants
EXTENSIONS = ("RVTAB", "SPTAB", "FIBERMAP", "SCORES", "GAIA")
PARAMS = ("TEFF", "LOGG", "FEH", "ALPHAFE")
# SPTAB.PARAM / COVAR axis order (verified: PARAM[:,3] == SPTAB.TEFF exactly, linear K).
SP_PARAM_ORDER = ("FEH", "ALPHAFE", "LOG10MICRO", "TEFF", "LOGG")
SN_DEFINITIONS = ("SN_B", "SN_R", "SN_Z", "SN_MIN_BRZ")
COMPARISONS = {">": np.greater, ">=": np.greater_equal}
DR1 = "https://data.desi.lbl.gov/public/dr1"

# Bits of RVS_PARAM_FLAGS / SP_PARAM_FLAGS.  Diagnostic only: nothing is removed by them.
#   bit i      (i = 0..3, order PARAMS): value non-finite
#   bit 4 + i  error non-finite or <= 0  (SP: COVAR diagonal non-finite or <= 0)
# Grid-edge proximity is deliberately NOT a flag: the edge definition and tolerance are open
# (D-05; catalogue extremes differ from the nominal grid edges, e.g. RVS FEH min -4.002 while
# 26 104 SN_R>20 rows sit at -4.0).  ``edge_proximity`` reports counts at several tolerances.
FLAG_NONFINITE, FLAG_BADERR = 0, 4
VALUE_ERROR_FLAGS_MASK = (1 << 8) - 1   # bits 0-7: raw value non-finite or error invalid
# NB: bits 0-7 clear means "finite raw inputs", NOT "usable 4-D coordinate": a finite TEFF <= 0
# leaves log10 Teff undefined; see coverage.usable_4d (M2-R2).


@dataclass
class ScanConfig:
    catalog_path: str
    sn_threshold: float = 20.0
    sn_comparison: str = ">"
    chunk_rows: int = 500_000
    max_rows: int | None = None          # pilot: first N rows only
    out_manifest: str | None = None
    verify_sha256: str | None = None     # expected sha256; computed and checked if given
    extra: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- helpers
def _fits():
    from astropy.io import fits
    return fits


def _strip(a):
    a = np.asarray(a)
    if a.dtype.kind == "S":
        a = np.char.decode(a, "ascii")
    return np.char.strip(a.astype(str))


def sha256_file(path, bufsize=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bufsize), b""):
            h.update(b)
    return h.hexdigest()


def sn_pass(sn_b, sn_r, sn_z, threshold, comparison=">"):
    """Pass/fail of each candidate S/N definition.  Non-finite S/N never passes."""
    if comparison not in COMPARISONS:
        raise ValueError(f"sn_comparison must be one of {list(COMPARISONS)}")
    op = COMPARISONS[comparison]
    sn = {"SN_B": np.asarray(sn_b, float), "SN_R": np.asarray(sn_r, float),
          "SN_Z": np.asarray(sn_z, float)}
    with np.errstate(invalid="ignore"):
        sn["SN_MIN_BRZ"] = np.where(np.isfinite(sn["SN_B"]) & np.isfinite(sn["SN_R"])
                                    & np.isfinite(sn["SN_Z"]),
                                    np.fmin(np.fmin(sn["SN_B"], sn["SN_R"]), sn["SN_Z"]), np.nan)
        return {k: np.isfinite(v) & op(v, threshold) for k, v in sn.items()}


def param_flags(values, errors):
    """Bitmask of parameter-validity diagnostics (see FLAG_* above).

    ``values``/``errors``: dict PARAM -> array.  Values are never modified.
    """
    n = len(next(iter(values.values())))
    flags = np.zeros(n, np.int32)
    for i, p in enumerate(PARAMS):
        v = np.asarray(values[p], float)
        e = np.asarray(errors[p], float)
        flags |= (~np.isfinite(v)).astype(np.int32) << (FLAG_NONFINITE + i)
        with np.errstate(invalid="ignore"):
            flags |= (~(np.isfinite(e) & (e > 0))).astype(np.int32) << (FLAG_BADERR + i)
    return flags


def edge_proximity(v, tolerances):
    """Counts of finite ``v`` within each tolerance of min(v) and max(v) (diagnostic, D-05)."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not v.size:
        return {"n": 0}
    lo, hi = float(v.min()), float(v.max())
    return {"n": int(v.size), "min": lo, "max": hi,
            "near_min": {f"{t:g}": int((np.abs(v - lo) <= t).sum()) for t in tolerances},
            "near_max": {f"{t:g}": int((np.abs(v - hi) <= t).sum()) for t in tolerances}}


def spectra_relpaths(survey, program, healpix):
    """Relative URLs (under ``DR1``) of the coadd, RVMOD and SPMOD file of each row.

    Layout verified in Milestone 1 (``reports/evidence/01_remote_manifest.md``).  The star is
    located inside each file by TARGETID (FIBERMAP), not by row number.
    """
    out = {"coadd": [], "rvmod": [], "spmod": []}
    for s, p, x in zip(_strip(survey), _strip(program), np.asarray(healpix, np.int64)):
        hp = f"healpix/{s}/{p}/{x // 100}/{x}"
        stem = f"coadd-{s}-{p}-{x}.fits"
        out["coadd"].append(f"spectro/redux/iron/{hp}/{stem}")
        out["rvmod"].append(f"vac/dr1/mws/iron/v1.0/rv_output/240520/{hp}/rvmod_{stem}")
        out["spmod"].append(f"vac/dr1/mws/iron/v1.0/sp_output/230211/{hp}/spmod_{stem}")
    return out


# ----------------------------------------------------------------------------- reading
def open_catalog(path):
    fits = _fits()
    h = fits.open(path, memmap=True)
    names = [x.name for x in h[1:]]
    missing = [e for e in EXTENSIONS if e not in names]
    if missing:
        h.close()
        raise KeyError(f"catalogue lacks extensions {missing}")
    n = {e: h[e].header["NAXIS2"] for e in EXTENSIONS}
    if len(set(n.values())) != 1:
        h.close()
        raise ValueError(f"extensions have different row counts: {n}")
    return h, n["RVTAB"]


def _chunks(nrows, chunk_rows):
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be > 0")
    for a in range(0, nrows, chunk_rows):
        yield a, min(a + chunk_rows, nrows)


def check_alignment(h, nrows, chunk_rows):
    """Raise if SPTAB/FIBERMAP/SCORES TARGETID differs row-by-row from RVTAB.TARGETID.

    GAIA has no TARGETID column and is not checked: it is used by row position only.
    """
    for a, b in _chunks(nrows, chunk_rows):
        t = np.asarray(h["RVTAB"].data[a:b]["TARGETID"])
        for e in ("SPTAB", "FIBERMAP", "SCORES"):
            if not np.array_equal(np.asarray(h[e].data[a:b]["TARGETID"]), t):
                raise ValueError(f"{e} not TARGETID row-aligned with RVTAB in rows {a}:{b}")


def first_pass(h, nrows, chunk_rows):
    """Catalogue-wide quantities needed per row: multiplicities and column extremes."""
    tnull = h["GAIA"].header.get(f"TNULL{h['GAIA'].columns.names.index('SOURCE_ID') + 1}")
    tid = np.empty(nrows, np.int64)
    prim = np.empty(nrows, bool)
    src = np.empty(nrows, np.int64)
    allc = {src: np.full((nrows, 4), np.nan, np.float32) for src in ("RVS", "SP")}
    ext = {f"RVS_{p}": [np.inf, -np.inf] for p in PARAMS}
    ext.update({f"SP_{p}": [np.inf, -np.inf] for p in PARAMS})
    for a, b in _chunks(nrows, chunk_rows):
        rv = h["RVTAB"].data[a:b]
        sp = h["SPTAB"].data[a:b]
        tid[a:b] = rv["TARGETID"]
        prim[a:b] = rv["PRIMARY"]
        src[a:b] = h["GAIA"].data[a:b]["SOURCE_ID"]
        for source, t in (("RVS", rv), ("SP", sp)):
            for j, p in enumerate(PARAMS):
                v = np.asarray(t[p], float)
                if p == "TEFF":
                    with np.errstate(invalid="ignore", divide="ignore"):
                        v = np.where(v > 0, np.log10(np.where(v > 0, v, 1)), np.nan)
                allc[source][a:b, j] = v
        for p in PARAMS:
            for key, x in ((f"RVS_{p}", rv[p]), (f"SP_{p}", sp[p])):
                x = np.asarray(x, float)
                x = x[np.isfinite(x)]
                if x.size:
                    ext[key][0] = min(ext[key][0], x.min())
                    ext[key][1] = max(ext[key][1], x.max())
    _, inv, cnt = np.unique(tid, return_inverse=True, return_counts=True)
    tid_n = cnt[inv].astype(np.int32)
    valid_src = np.ones(nrows, bool) if tnull is None else src != int(tnull)
    src_np = np.zeros(nrows, np.int32)
    m = prim & valid_src
    _, inv2, cnt2 = np.unique(src[m], return_inverse=True, return_counts=True)
    src_np[m] = cnt2[inv2]
    return {"targetid_nrows": tid_n, "source_id_valid": valid_src,
            "source_id_n_primary": src_np, "extremes": {k: tuple(v) for k, v in ext.items()},
            "source_id_tnull": None if tnull is None else int(tnull),
            # full-catalogue coverage coordinates (log10 Teff, logg, [Fe/H], [a/Fe]) for the
            # "before S/N" diagnostics; float32, not written to the manifest
            "all_coords": allc}


def _sp_errors(covar):
    c = np.asarray(covar, float).reshape(len(covar), 5, 5)
    var = np.einsum("ijj->ij", c)
    with np.errstate(invalid="ignore"):
        sd = np.where(np.isfinite(var) & (var > 0), np.sqrt(np.where(var > 0, var, 0)), np.nan)
    return {p: sd[:, SP_PARAM_ORDER.index(p)] for p in PARAMS}


def scan_chunk(h, a, b, fp, threshold, comparison):
    """Return a dict of manifest columns for rows a:b that pass any S/N definition."""
    rv = h["RVTAB"].data[a:b]
    passes = sn_pass(rv["SN_B"], rv["SN_R"], rv["SN_Z"], threshold, comparison)
    keep = np.zeros(b - a, bool)
    for v in passes.values():
        keep |= v
    idx = np.nonzero(keep)[0]
    rv = rv[idx]
    sp = h["SPTAB"].data[a:b][idx]
    fm = h["FIBERMAP"].data[a:b][idx]
    sc = h["SCORES"].data[a:b][idx]
    ga = h["GAIA"].data[a:b][idx]
    rows = a + idx
    out = {"MWSALL_ROW": rows.astype(np.int64),
           "TARGETID": np.asarray(rv["TARGETID"], np.int64),
           "SURVEY": _strip(rv["SURVEY"]), "PROGRAM": _strip(rv["PROGRAM"]),
           "HEALPIX": np.asarray(rv["HEALPIX"], np.int64),
           "TARGET_RA": np.asarray(rv["TARGET_RA"], float), "TARGET_DEC": np.asarray(rv["TARGET_DEC"], float),
           "REF_ID": np.asarray(rv["REF_ID"], np.int64), "REF_CAT": _strip(rv["REF_CAT"]),
           "GAIA_SOURCE_ID": np.asarray(ga["SOURCE_ID"], np.int64),
           "GAIA_SOURCE_ID_VALID": fp["source_id_valid"][rows],
           "PRIMARY": np.asarray(rv["PRIMARY"], bool),
           "TARGETID_NROWS": fp["targetid_nrows"][rows],
           "SOURCE_ID_N_PRIMARY": fp["source_id_n_primary"][rows],
           "SN_B": np.asarray(rv["SN_B"], np.float32), "SN_R": np.asarray(rv["SN_R"], np.float32),
           "SN_Z": np.asarray(rv["SN_Z"], np.float32),
           "SP_SNR_MED": np.asarray(sp["SNR_MED"], float),
           "SCORES_MEDIAN_SNR_B": np.asarray(sc["MEDIAN_COADD_SNR_B"], np.float32),
           "SCORES_MEDIAN_SNR_R": np.asarray(sc["MEDIAN_COADD_SNR_R"], np.float32),
           "SCORES_MEDIAN_SNR_Z": np.asarray(sc["MEDIAN_COADD_SNR_Z"], np.float32),
           "COADD_FIBERSTATUS": np.asarray(fm["COADD_FIBERSTATUS"], np.int64),
           "RVS_SUCCESS": np.asarray(rv["SUCCESS"], bool),
           "RVS_WARN": np.asarray(rv["RVS_WARN"], np.int64),
           "RR_SPECTYPE": _strip(rv["RR_SPECTYPE"]),
           "RVS_VRAD": np.asarray(rv["VRAD"], float), "RVS_VRAD_ERR": np.asarray(rv["VRAD_ERR"], float),
           "RVS_VSINI": np.asarray(rv["VSINI"], float),
           "SP_SUCCESS": np.asarray(sp["SUCCESS"], np.int64), "SP_BESTGRID": _strip(sp["BESTGRID"]),
           "SP_LOG10MICRO": np.asarray(sp["LOG10MICRO"], float),
           "SP_RV_ADOP": np.asarray(sp["RV_ADOP"], float), "SP_RV_ERR": np.asarray(sp["RV_ERR"], float)}
    for k, v in passes.items():
        out[f"PASS_{k}"] = v[idx]
    rvv = {p: np.asarray(rv[p], float) for p in PARAMS}
    rve = {p: np.asarray(rv[p + "_ERR"], float) for p in PARAMS}
    spv = {p: np.asarray(sp[p], float) for p in PARAMS}
    spe = _sp_errors(sp["COVAR"])
    for p in PARAMS:
        out[f"RVS_{p}"], out[f"RVS_{p}_ERR"] = rvv[p], rve[p]
        out[f"SP_{p}"], out[f"SP_{p}_ERR"] = spv[p], spe[p]
    for src, v, e in (("RVS", rvv, rve), ("SP", spv, spe)):
        with np.errstate(invalid="ignore", divide="ignore"):
            t = v["TEFF"]
            ok = np.isfinite(t) & (t > 0)
            out[f"{src}_LOG10_TEFF"] = np.where(ok, np.log10(np.where(ok, t, 1)), np.nan)
            out[f"{src}_LOG10_TEFF_ERR"] = np.where(ok, e["TEFF"] / (np.where(ok, t, 1) * np.log(10)), np.nan)
        out[f"{src}_PARAM_FLAGS"] = param_flags(v, e)
    # Recorded, NOT applied: the DR1-tutorial example flags (not an approved policy, D-02).
    out["TUTORIAL_EXAMPLE_FLAGS"] = out["PRIMARY"] & (out["RVS_WARN"] == 0) & (out["RR_SPECTYPE"] == "STAR")
    return out


def scan(cfg: ScanConfig, log=print):
    """Run the scan; return (manifest dict of numpy arrays, provenance dict)."""
    t0 = time.time()
    path = cfg.catalog_path
    st = os.stat(path)
    prov = {"catalog_path": os.path.abspath(path), "catalog_bytes": st.st_size,
            "catalog_mtime": st.st_mtime, "sn_threshold": cfg.sn_threshold,
            "sn_comparison": cfg.sn_comparison, "sn_definitions": list(SN_DEFINITIONS),
            "chunk_rows": cfg.chunk_rows, "max_rows": cfg.max_rows,
            "superset_rule": "row kept if any SN definition passes; per-definition PASS_* columns"}
    if cfg.verify_sha256:
        got = sha256_file(path)
        if got != cfg.verify_sha256:
            raise ValueError(f"catalogue sha256 {got} != expected {cfg.verify_sha256}")
        prov["catalog_sha256_verified"] = got
    h, nrows = open_catalog(path)
    try:
        if cfg.max_rows is not None:
            nrows = min(nrows, int(cfg.max_rows))
        prov["rows_scanned"] = nrows
        check_alignment(h, nrows, cfg.chunk_rows)
        fp = first_pass(h, nrows, cfg.chunk_rows)
        prov["extremes"] = fp["extremes"]
        prov["gaia_source_id_tnull"] = fp["source_id_tnull"]
        parts = [scan_chunk(h, a, b, fp, cfg.sn_threshold, cfg.sn_comparison)
                 for a, b in _chunks(nrows, cfg.chunk_rows)]
    finally:
        h.close()
    man = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    prov["n_manifest_rows"] = int(len(man["TARGETID"]))
    prov["elapsed_s"] = round(time.time() - t0, 2)
    log(f"scanned {nrows} rows -> {prov['n_manifest_rows']} S/N-superset rows in {prov['elapsed_s']} s")
    return man, prov, fp


def write_manifest(man, prov, path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tab = pa.table({k: pa.array(v) for k, v in man.items()})
    tab = tab.replace_schema_metadata({b"desi_lvm_rsp_provenance": json.dumps(prov, default=float).encode()})
    pq.write_table(tab, path, compression="zstd")
    return path


def read_manifest(path):
    import pyarrow.parquet as pq
    t = pq.read_table(path)
    prov = json.loads(t.schema.metadata[b"desi_lvm_rsp_provenance"])
    return {c: t[c].to_numpy(zero_copy_only=False) for c in t.column_names}, prov


def manifest_digest(man):
    """Order-sensitive content hash of a manifest (for reproducibility tests)."""
    h = hashlib.sha256()
    for k in sorted(man):
        a = np.asarray(man[k])
        h.update(k.encode())
        if a.dtype.kind in "OUS":          # strings: independent of fixed-width/object dtype
            h.update("\x1f".join(map(str, a.tolist())).encode())
        else:
            h.update(str(a.dtype).encode())
            h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()
