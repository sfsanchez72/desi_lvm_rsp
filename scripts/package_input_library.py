#!/usr/bin/env python
"""D-56: package the selected input library (every star that enters the templates) for a public archive.

  <name>_stars.fits            one row per star: identifiers, adopted parameters and sources, A0, flags, bin, file, row
  <name>_rest_NNN.fits         processed spectra used in the averages: rest frame, air, 0.5 A, normalised at 5450-5550 A,
                               dereddened with A0_DERED where finite (FLUX, ERR, MODEL, LSF_SIGMA, VALID)
  <name>_desi_NNN.fits         DESI DR1 camera coadds as released: observed frame, vacuum (B/R/Z FLUX, IVAR, MASK, RESOLUTION)
Rows of files NNN follow the FILE and ROW columns of the star table.
"""
import argparse
import hashlib
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import build_two_stage as bt                         # noqa: E402
from desi_lvm_rsp import preprocess as pp            # noqa: E402

COLS = ["STAR_ID", "TARGETID", "MWSALL_ROW", "SURVEY", "PROGRAM", "HEALPIX", "TARGET_RA", "TARGET_DEC", "GAIA_SOURCE_ID", "SN_B", "SN_R", "SN_Z",
        "REGIME", "FINAL_TEFF", "FINAL_TEFF_ERR", "TEFF_SOURCE", "FINAL_LOGG", "FINAL_LOGG_ERR", "LOGG_SOURCE", "FINAL_FEH", "FINAL_FEH_ERR",
        "FEH_SOURCE", "FINAL_ALPHAFE", "FINAL_ALPHAFE_ERR", "ALPHAFE_SOURCE", "RVS_VRAD", "SP_RV_ADOP", "BIN_ID", "BIN_N", "BIN_KEPT", "HOT_FLAG"]
G = {}


def paths(i):
    used = bt.star_path(G["g"], i)
    raw = Path(G["raw"]) / used.name
    if not raw.exists() and G["cleaned"][i]:
        raise SystemExit(f"no original spectrum for the cleaned star {used.name}")
    return used, raw if raw.exists() else used


def write_chunk(c):
    g, idx, base = G["g"], G["chunks"][c], G["base"]
    n = len(idx); w = pp.output_grid()[0]
    R = {k: np.zeros((n, w.size), np.float32) for k in ("FLUX", "ERR", "MODEL", "LSF_SIGMA")}; V = np.zeros((n, w.size), np.uint8)
    D, wav = {}, {}
    for k, i in enumerate(idx):
        used, raw = paths(i)
        s = dict(np.load(used)); r = s if raw == used else dict(np.load(raw))
        if int(s["TARGETID"]) != g["TARGETID"][i] or int(r["TARGETID"]) != g["TARGETID"][i]:
            raise RuntimeError(f"TARGETID mismatch {used}")
        a0 = g["A0"][i]
        o = pp.process_star(s, g["SRC"][i], g["VEL"][i], a0=a0 if np.isfinite(a0) else None, **g["fixes"])
        for a, b in (("FLUX", "flux"), ("ERR", "err"), ("MODEL", "model"), ("LSF_SIGMA", "sigma")):
            R[a][k] = o[b]
        V[k] = o["valid"]
        for arm in pp.ARMS:
            wav.setdefault(arm, r[f"coadd_{arm}_WAVELENGTH"])
            if not np.array_equal(wav[arm], r[f"coadd_{arm}_WAVELENGTH"]):
                raise RuntimeError(f"wavelengths differ {raw}")
            for q in ("FLUX", "IVAR", "MASK", "RESOLUTION"):
                x = r[f"coadd_{arm}_{q}"]
                D.setdefault((arm, q), np.zeros((n, *x.shape), np.int32 if q == "MASK" else np.float32))[k] = x
    ids = fits.BinTableHDU(Table({"STAR_ID": g["STAR_ID"][idx], "TARGETID": g["TARGETID"][idx]}), name="STARS")
    ph = fits.Header([("ORIGIN", "DESI DR1 (CC BY 4.0), processed as described in README.txt"), ("FILENUM", c)])
    f1, f2 = base / f"{G['name']}_rest_{c:03d}.fits", base / f"{G['name']}_desi_{c:03d}.fits"
    hw = fits.Header([("CRVAL1", w[0]), ("CDELT1", w[1] - w[0]), ("CRPIX1", 1), ("CUNIT1", "Angstrom"), ("CTYPE1", "AWAV")])
    U = {"FLUX": "", "ERR": "", "MODEL": "", "LSF_SIGMA": "Angstrom"}      # normalised flux: dimensionless
    fits.HDUList([fits.PrimaryHDU(header=ph)] + [fits.ImageHDU(R[k], fits.Header([*hw.cards, ("BUNIT", U[k])]), k) for k in R]
                 + [fits.ImageHDU(V, hw, "VALID"), ids]).writeto(f1, overwrite=True)
    hd = [fits.PrimaryHDU(header=ph)]
    unit = {"FLUX": "10**-17 erg/(s cm2 Angstrom)", "IVAR": "10**34 s2 cm4 Angstrom2 erg-2", "MASK": "", "RESOLUTION": ""}
    for arm in pp.ARMS:
        hd.append(fits.ImageHDU(wav[arm], fits.Header([("BUNIT", "Angstrom")]), f"{arm}_WAVELENGTH"))
        hd += [fits.ImageHDU(D[arm, q], fits.Header([("BUNIT", unit[q])]), f"{arm}_{q}") for q in ("FLUX", "IVAR", "MASK", "RESOLUTION")]
    fits.HDUList(hd + [ids.copy()]).writeto(f2, overwrite=True)
    return [(f.name, f.stat().st_size, hashlib.md5(f.read_bytes()).hexdigest()) for f in (f1, f2)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True); ap.add_argument("--candidates", required=True); ap.add_argument("--spectra", required=True)
    ap.add_argument("--raw-spectra", required=True, help="same names; spectra before the emission was removed")
    ap.add_argument("--template", help="any template file of the build; its MEMBERS give FNORM_OBS and FNORM_MOD")
    ap.add_argument("--out", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--chunk", type=int, default=2000); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--limit", type=int)
    a = ap.parse_args(); a.fixes = True
    man, dig = bt.load_inputs(a, {}); g = bt.worker_inputs(man, a)
    n = len(man["STAR_ID"]) if a.limit is None else a.limit
    base = Path(a.out); base.mkdir(parents=True, exist_ok=True)
    G.update(g=g, cleaned=(np.asarray(man["HOT_FLAG"]) & 32) > 0 if "HOT_FLAG" in man else np.zeros(n, bool), raw=a.raw_spectra, base=base, name=a.name, chunks=[np.arange(k, min(k + a.chunk, n)) for k in range(0, n, a.chunk)])
    fixed = lambda x: x.astype(str) if x.dtype.kind == "O" else x
    t = Table({k: fixed(np.asarray(man[k]))[:n] for k in COLS if k in man})
    if missing := [k for k in COLS if k not in man]:
        print("columns not in the manifest:", missing)
    t["MODEL_SOURCE"], t["VEL_KMS"], t["A0_DERED"], t["A0_SOURCE"] = g["SRC"][:n], g["VEL"][:n], g["A0"][:n], np.asarray(man["A0_SOURCE"]).astype(str)[:n]
    if a.template:
        M = fits.getdata(a.template, "MEMBERS"); q = dict(zip(M["STAR_ID"].tolist(), range(len(M)))); q = [q[int(s)] for s in t["STAR_ID"]]
        t["FNORM_OBS"], t["FNORM_MOD"] = M["FNORM_OBS"][q], M["FNORM_MOD"][q]
    t["FILE"], t["ROW"] = np.arange(n) // a.chunk, np.arange(n) % a.chunk
    t.meta["MANIFEST"] = dig[:32]; t.write(base / f"{a.name}_stars.fits", overwrite=True)
    with Pool(a.workers) as p:
        L = [x for y in p.imap(write_chunk, range(len(G["chunks"]))) for x in y]
    f = base / f"{a.name}_stars.fits"; L.append((f.name, f.stat().st_size, hashlib.md5(f.read_bytes()).hexdigest()))
    (base / "MD5SUMS").write_text("".join(f"{m}  {x}\n" for x, _, m in L))
    print(json.dumps({"stars": n, "files": len(L), "GB": round(sum(x[1] for x in L) / 1e9, 2), "digest": dig}))


if __name__ == "__main__":
    main()
