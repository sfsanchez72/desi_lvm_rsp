#!/usr/bin/env python3
"""Read-only inventory of the project's reference inputs (Milestone 1).

Nothing in this module writes to an input file or implements any part of the
science pipeline.  It only *describes* files and *checks* documented facts:

* ``describe_fits``             HDU-by-HDU structure (names, shapes, dtypes, WCS).
* ``check_lvmdap_contract``     What the LVM-DAP reader (``lvmdap.modelling.ingredients.
                                StellarModels``) actually reads from an RSP file.
* ``check_reference_semantics`` Internal consistency of a MaStar-style 10-HDU RSP file
                                (PARAMETERS vs ORG_PARAM, PDF normalisation, labels).
* ``check_mastar_input``        Reproduces SPECTRA/ERROR of the reference from the
                                MaStar clustering input library + ORG_PARAM labels.
* ``notebook_inventory``        Locates the scientifically relevant notebook cells.
* ``catalog_schema``            Header-only schema of a DESI MWS table (no data read).
* ``catalog_diagnostics``       Descriptive counts on the DESI MWS VAC (no selection
                                is applied or saved; numbers are for the inventory).

Run ``python scripts/inspect_inputs.py --help``.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

REFERENCE_HDU_ORDER = [
    "SPECTRA", "PARAMETERS", "ERROR", "ORG_PARAM",
    "PDF_TEFF_LOGG", "PDF_TEFF_MET", "PDF_TEFF_ALPHAM",
    "PDF_MET_ALPHAM", "PDF_MET_LOGG", "PDF_LOGG_MET",
]
PARAM_COLUMNS = ["N_ST", "TEFF", "LOGG", "MET", "ALPHAM", "FNORM",
                 "e_TEFF", "e_LOGG", "e_MET", "e_ALPHAM"]
WCS_KEYS = ["CRVAL1", "CDELT1", "CRPIX1", "CTYPE1", "CUNIT1",
            "CRVAL2", "CDELT2", "CRPIX2", "X", "Y", "WAVENORM"]
# Patterns of notebook cells that carry the scientific procedure.
NOTEBOOK_PATTERNS = {
    "spectral_clustering": r"SpectralClustering\(",
    "fit_predict": r"fit_predict\(",
    "map_den_definition": r"def map_den\(",
    "pdf_cubes": r"PDF_Te_lg\[I",
    "cluster_aggregation": r"spec_std\s*=\s*np\.std\(",
    "fits_writeto": r"\.writeto\(",
    "fits_open": r"fits\.open\(",
    "desi_selection_example": r"RVS_WARN",
    "rvmod_access": r"RVM\[|get_rvspec_models\(",
    "dap_results_read": r"read_DAP_file\(",
}


def _fits():
    from astropy.io import fits
    return fits


# --------------------------------------------------------------------------- FITS structure
def describe_fits(path):
    """Return a JSON-serialisable description of every HDU (headers + shapes only)."""
    fits = _fits()
    out = []
    with fits.open(path, memmap=True) as hdul:
        for n, hdu in enumerate(hdul):
            hdr = hdu.header
            entry = {"index": n, "name": hdu.name, "type": type(hdu).__name__,
                     "wcs": {k: hdr[k] for k in WCS_KEYS if k in hdr}}
            if isinstance(hdu, fits.BinTableHDU):
                entry["nrows"] = int(hdr["NAXIS2"])
                entry["columns"] = [(c.name, c.format) for c in hdu.columns]
            else:
                naxis = int(hdr.get("NAXIS", 0))
                # FITS order is NAXIS1 fastest; numpy shape is reversed.
                entry["shape"] = [int(hdr[f"NAXIS{i}"]) for i in range(naxis, 0, -1)]
                entry["bitpix"] = int(hdr["BITPIX"])
            out.append(entry)
    return out


# --------------------------------------------------------------------------- LVM-DAP contract
def check_lvmdap_contract(path):
    """Check the fields that ``StellarModels.__init__`` reads (lvmdap 2.0.0).

    Source: ``lvmdap/modelling/ingredients.py`` lines 8-25 and
    ``lvmdap/modelling/synthesis.py`` line 482 (``teff = 10**l_teff``).
    Returns a list of problem strings; empty means the contract is satisfied.
    """
    fits = _fits()
    problems = []
    with fits.open(path, memmap=True) as hdul:
        h0 = hdul[0].header
        if int(h0.get("NAXIS", 0)) != 2:
            problems.append("primary HDU must be a 2-D image (n_models, n_wave)")
            return problems
        for key in ("NAXIS1", "NAXIS2", "CRVAL1", "CDELT1", "CRPIX1", "WAVENORM"):
            if key not in h0:
                problems.append(f"primary header lacks required key {key}")
        if len(hdul) < 2 or not isinstance(hdul[1], fits.BinTableHDU):
            problems.append("HDU 1 must be the parameter binary table")
            return problems
        names = hdul[1].columns.names
        for col in ("TEFF", "LOGG", "MET", "ALPHAM"):
            if col not in names:
                problems.append(f"HDU 1 lacks column {col}")
        if "FNORM" not in names and "NORM" not in names:
            problems.append("HDU 1 lacks FNORM (or legacy NORM)")
        if problems:
            return problems
        tab = hdul[1].data
        if len(tab) != int(h0["NAXIS2"]):
            problems.append(f"HDU 1 rows ({len(tab)}) != primary NAXIS2 ({h0['NAXIS2']})")
        spec = hdul[0].data
        if not np.all(np.isfinite(spec)):
            problems.append("primary spectra contain non-finite values "
                            "(StellarModels/shift_convolve do not mask them)")
        for col in ("TEFF", "LOGG", "MET", "ALPHAM"):
            bad = int(np.count_nonzero(~np.isfinite(np.asarray(tab[col], float))))
            if bad:
                problems.append(f"{col} has {bad} non-finite value(s) (used in coefficient-"
                                "weighted moments, ingredients.py:60-63; not imputed/filtered)")
        fn = np.asarray(tab["FNORM" if "FNORM" in names else "NORM"], float)
        if np.any(~np.isfinite(fn)) or np.any(fn <= 0):
            problems.append("FNORM must be finite and > 0 (mass_to_light = 1/FNORM)")
    return problems


# Heuristic only (not a reader requirement, not a scientific cut): log10(Teff) of stars
# is expected to lie roughly in this interval; values outside suggest linear Kelvin.
TEFF_LOG10_HEURISTIC = (3.0, 5.0)


def lvmdap_contract_warnings(path):
    """Inventory warnings that are *not* LVM-DAP reader requirements.

    LVM-DAP converts ``teff = 10**TEFF`` (synthesis.py:482), i.e. it expects log10(Teff),
    but imposes no numeric bounds.  A range test cannot prove the convention, so values
    outside ``TEFF_LOG10_HEURISTIC`` are reported as a warning only.
    """
    fits = _fits()
    lo, hi = TEFF_LOG10_HEURISTIC
    with fits.open(path, memmap=True) as hdul:
        if len(hdul) < 2 or "TEFF" not in getattr(hdul[1], "columns", fits.ColDefs([])).names:
            return []
        t = np.asarray(hdul[1].data["TEFF"], float)
    t = t[np.isfinite(t)]
    if t.size and (t.min() < lo or t.max() > hi):
        return [f"TEFF range [{t.min():g}, {t.max():g}] outside heuristic log10 interval "
                f"[{lo:g}, {hi:g}]: check whether values are linear K (LVM-DAP applies 10**TEFF)"]
    return []


# --------------------------------------------------------------------------- reference semantics
def _pdf_pairs():
    """Axis content of each PDF cube, as written by MaStar_Clustering.ipynb cell 36.

    NOTE: 'PDF_LOGG_MET' contains LOGG (x) vs ALPHAM (y); its header says X=MET,Y=LOGG.
    """
    return {"PDF_TEFF_LOGG": ("TEFF", "LOGG"), "PDF_TEFF_MET": ("TEFF", "MET"),
            "PDF_TEFF_ALPHAM": ("TEFF", "ALPHAM"), "PDF_MET_ALPHAM": ("MET", "ALPHAM"),
            "PDF_MET_LOGG": ("MET", "LOGG"), "PDF_LOGG_MET": ("LOGG", "ALPHAM")}


def check_reference_semantics(path, rtol=1e-6):
    """Report the actual (not intended) semantics of a MaStar-style RSP file."""
    fits = _fits()
    res = {}
    with fits.open(path, memmap=True) as hdul:
        res["hdu_order"] = [h.name for h in hdul]
        res["hdu_order_matches_reference"] = res["hdu_order"] == REFERENCE_HDU_ORDER
        spec, err = hdul["SPECTRA"].data, hdul["ERROR"].data
        par, org = hdul["PARAMETERS"].data, hdul["ORG_PARAM"].data
        n = spec.shape[0]
        lab = np.asarray(org["cluster"])
        res["n_clusters"] = int(n)
        res["n_input_spectra"] = int(len(org))
        res["labels_contiguous_0_to_n_minus_1"] = bool(
            np.array_equal(np.unique(lab), np.arange(n)))
        res["members_per_cluster"] = np.bincount(lab, minlength=n).tolist()
        res["error_shape_equals_spectra"] = err.shape == spec.shape
        res["error_has_zero"] = bool(np.any(err == 0))
        mean_ok = {}
        for col in PARAM_COLUMNS:
            m = np.array([np.mean(org[col][lab == k]) for k in range(n)], dtype=float)
            mean_ok[col] = bool(np.allclose(np.asarray(par[col], float), m, rtol=rtol, atol=0))
        res["parameters_equal_member_mean"] = mean_ok
        res["N_ST_equals_member_count"] = bool(np.allclose(
            np.asarray(par["N_ST"], float), res["members_per_cluster"]))
        pdfs = {}
        for name, (px, py) in _pdf_pairs().items():
            hdu = hdul[name]
            cube = hdu.data
            pdfs[name] = {"shape": list(cube.shape),
                          "content_x": px, "content_y": py,
                          "header_X": hdu.header.get("X"), "header_Y": hdu.header.get("Y"),
                          "header_matches_content": (hdu.header.get("X"), hdu.header.get("Y")) == (px, py),
                          "max_abs_sum_minus_1": float(np.max(np.abs(cube.sum(axis=(1, 2)) - 1))),
                          "negative_values": bool(np.any(cube < 0))}
        res["pdf"] = pdfs
        w = hdul[0].header
        res["wavelength_first_last"] = [float(w["CRVAL1"]),
                                        float(w["CRVAL1"] + (w["NAXIS1"] - w["CRPIX1"]) * w["CDELT1"])]
    return res


def check_mastar_input(reference_path, input_path):
    """Recompute SPECTRA (member mean) and ERROR (np.std, ddof=0) from the clustering input."""
    fits = _fits()
    with fits.open(reference_path) as ref, fits.open(input_path) as inp:
        lab = np.asarray(ref["ORG_PARAM"].data["cluster"])
        s = inp[0].data
        n = ref[0].data.shape[0]
        mean = np.array([s[lab == k].mean(axis=0) for k in range(n)])
        std = np.array([s[lab == k].std(axis=0) for k in range(n)])
        cols_equal = {c: bool(np.array_equal(np.asarray(inp[1].data[c]),
                                             np.asarray(ref["ORG_PARAM"].data[c])))
                      for c in inp[1].columns.names}
        return {"input_shape": list(s.shape),
                "input_header_WAVENORM": inp[0].header.get("WAVENORM"),
                "org_param_columns_equal_input_table": cols_equal,
                "spectra_max_abs_diff": float(np.max(np.abs(mean - ref[0].data))),
                "error_max_abs_diff": float(np.max(np.abs(std - ref["ERROR"].data)))}


# --------------------------------------------------------------------------- notebooks
def notebook_inventory(path, patterns=None):
    """Return {pattern_name: [(cell_index, execution_count, cell_type), ...]}."""
    patterns = NOTEBOOK_PATTERNS if patterns is None else patterns
    with Path(path).open() as f:
        nb = json.load(f)
    found = {k: [] for k in patterns}
    for i, cell in enumerate(nb["cells"]):
        src = "".join(cell.get("source", []))
        for key, pat in patterns.items():
            if re.search(pat, src):
                found[key].append((i, cell.get("execution_count"), cell["cell_type"]))
    return {"n_cells": len(nb["cells"]),
            "n_code_cells": sum(c["cell_type"] == "code" for c in nb["cells"]),
            "matches": {k: v for k, v in found.items() if v}}


# --------------------------------------------------------------------------- DESI catalogue
def catalog_schema(path):
    """Header-only schema (extension names, row counts, column name/format/unit)."""
    fits = _fits()
    out = []
    with fits.open(path, memmap=True, lazy_load_hdus=True) as hdul:
        for hdu in hdul:
            if isinstance(hdu, fits.BinTableHDU):
                out.append({"name": hdu.name, "nrows": int(hdu.header["NAXIS2"]),
                            "columns": [(c.name, c.format, c.unit) for c in hdu.columns]})
    return out


def catalog_diagnostics(path, sn_threshold=20.0):
    """Descriptive counts on mwsall-pix-iron.fits.  Diagnostic only; selects nothing.

    The tutorial combination PRIMARY & RVS_WARN==0 & RR_SPECTYPE=='STAR' is
    reported as an *example*, not as an approved policy (docs/DECISIONS.md).
    """
    fits = _fits()
    d = {}
    with fits.open(path, memmap=True) as h:
        rv = h["RVTAB"].data

        def col(c):
            return np.asarray(rv[c])
        tid = col("TARGETID")
        d["n_rows"] = int(tid.size)
        d["n_unique_targetid"] = int(np.unique(tid).size)
        for ext in ("SPTAB", "FIBERMAP", "SCORES"):
            d[f"targetid_row_aligned_{ext}"] = bool(np.array_equal(tid, np.asarray(h[ext].data["TARGETID"])))
        prim = col("PRIMARY")
        warn = col("RVS_WARN")
        star = np.char.strip(col("RR_SPECTYPE").astype(str)) == "STAR"
        d["n_primary"] = int(prim.sum())
        d["n_unique_targetid_primary"] = int(np.unique(tid[prim]).size)
        d["n_rvs_warn_0"] = int((warn == 0).sum())
        d["n_rr_star"] = int(star.sum())
        tut = prim & (warn == 0) & star
        d["n_tutorial_example_flags"] = int(tut.sum())
        for arm in "BRZ":
            sn = col(f"SN_{arm}")
            d[f"n_SN_{arm}_gt_threshold"] = int((sn > sn_threshold).sum())
            d[f"n_SN_{arm}_eq_threshold"] = int((sn == sn_threshold).sum())
            d[f"n_tutorial_and_SN_{arm}_gt_threshold"] = int((tut & (sn > sn_threshold)).sum())
        sel = tut & (col("SN_R") > sn_threshold)
        sv = np.char.strip(col("SURVEY").astype(str))
        pg = np.char.strip(col("PROGRAM").astype(str))
        hp = col("HEALPIX")
        d["survey_program_counts_tutorial_SN_R"] = {f"{a}/{b}": int(n) for (a, b), n in
                                                    Counter(zip(sv[sel], pg[sel])).most_common()}
        d["n_distinct_coadd_files_tutorial_SN_R"] = len(set(zip(sv[sel], pg[sel], hp[sel])))
        ranges = {}
        for c in ("TEFF", "LOGG", "FEH", "ALPHAFE"):
            v = col(c)[sel]
            ranges[c] = {"n_nonfinite": int((~np.isfinite(v)).sum()),
                         "min": float(np.nanmin(v)), "max": float(np.nanmax(v)),
                         "p0.5_p50_p99.5": np.nanpercentile(v, [0.5, 50, 99.5]).round(4).tolist()}
        d["rv_parameter_ranges_tutorial_SN_R"] = ranges
    return d


# --------------------------------------------------------------------------- CLI
def _print_fits(desc):
    for e in desc:
        shape = e.get("shape", f"{e.get('nrows')} rows")
        print(f"HDU {e['index']}: {e['name']} [{e['type']}] shape={shape}")
        if "columns" in e:
            print("  columns:", e["columns"])
        if e["wcs"]:
            print("  keys:", e["wcs"])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--notebooks", nargs="*", type=Path,
                   default=sorted(Path("references").glob("*.ipynb")))
    p.add_argument("--mastar-input", type=Path, default=None,
                   help="MaStar clustering input library (e.g. mstar-stlib-n1235-SN5.fits.gz)")
    p.add_argument("--catalog", type=Path, default=None, help="mwsall-pix-iron.fits (header-only schema)")
    p.add_argument("--catalog-stats", action="store_true",
                   help="also compute descriptive counts (reads ~10 columns of 6.4M rows)")
    p.add_argument("--sn-threshold", type=float, default=20.0)
    p.add_argument("--json", type=Path, default=None, help="write all results to this JSON file")
    a = p.parse_args(argv)

    results = {"reference": str(a.reference)}
    desc = describe_fits(a.reference)
    _print_fits(desc)
    results["reference_structure"] = desc
    results["lvmdap_contract_problems"] = check_lvmdap_contract(a.reference)
    print("LVM-DAP reader contract problems:", results["lvmdap_contract_problems"] or "none")
    results["lvmdap_contract_warnings"] = lvmdap_contract_warnings(a.reference)
    print("Inventory warnings (heuristic, not reader requirements):",
          results["lvmdap_contract_warnings"] or "none")
    results["reference_semantics"] = check_reference_semantics(a.reference)
    print("Reference semantics:", json.dumps(results["reference_semantics"], indent=1, default=str))
    if a.mastar_input:
        results["mastar_input_check"] = check_mastar_input(a.reference, a.mastar_input)
        print("MaStar input reproduction:", results["mastar_input_check"])
    results["notebooks"] = {}
    for nbp in a.notebooks:
        inv = notebook_inventory(nbp)
        results["notebooks"][str(nbp)] = inv
        print(f"{nbp}: {inv['n_cells']} cells ({inv['n_code_cells']} code); matches={inv['matches']}")
    if a.catalog:
        results["catalog_schema"] = catalog_schema(a.catalog)
        for e in results["catalog_schema"]:
            print(f"{e['name']}: {e['nrows']} rows, {len(e['columns'])} columns")
        if a.catalog_stats:
            results["catalog_diagnostics"] = catalog_diagnostics(a.catalog, a.sn_threshold)
            print("Catalogue diagnostics:", json.dumps(results["catalog_diagnostics"], indent=1))
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(results, indent=1, default=str))
    return results


if __name__ == "__main__":
    main()
