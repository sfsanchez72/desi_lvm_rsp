#!/usr/bin/env python
"""D-55: retrieval manifest of luminous hot-star candidates in the DESI DR1 stellar catalogue (catalogue only).

STAR_ID = 800001 + index (outside the range of the D-41 candidates).  FINAL_* columns hold the unverified SP values.
"""
import os
import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from desi_lvm_rsp import catalog as cat          # noqa: E402

CATALOG = Path(os.environ.get("DESI_MWSALL", "data/raw/mwsall-pix-iron.fits"))
I = ROOT / "data/interim"


def classes(ts, gs, tr, bprp, gmag, plx, eplx, sn, primary, star):
    """Boolean masks A, B, C, D of D-55."""
    with np.errstate(all="ignore"):
        good = plx / eplx > 5
        mg = gmag + 5 + 5 * np.log10(np.where(plx > 0, plx, np.nan) / 1000)
        mgmin = gmag + 5 + 5 * np.log10(np.clip(plx + 2 * eplx, 1e-3, None) / 1000)
        hot = primary & ((ts >= 12000) | (tr >= 14500) | (bprp < -0.05))
        hi, lo = sn > 50, (sn > 20) & (sn <= 50)
        far = star & ~good & (mgmin < 2.5)
        return {"A": hot & hi & good & (mg < 2.5), "B": hot & hi & far,
                "C": primary & lo & far & (ts >= 15000) & (gs < 5), "D": hot & lo & good & (mg < 2.5)}


def main():
    f = lambda d, k: np.asarray(d[k]).astype(float)
    with fits.open(CATALOG, memmap=True) as h:
        R, S, G = h["RVTAB"].data, h["SPTAB"].data, h["GAIA"].data
        sn = np.nanmax([f(R, k) for k in ("SN_B", "SN_R", "SN_Z")], 0)
        gm = f(G, "PHOT_G_MEAN_MAG")
        c = classes(f(S, "TEFF"), f(S, "LOGG"), f(R, "TEFF"), f(G, "PHOT_BP_MEAN_MAG") - f(G, "PHOT_RP_MEAN_MAG"), gm,
                    f(G, "PARALLAX"), f(G, "PARALLAX_ERROR"), sn, np.asarray(R["PRIMARY"], bool), np.asarray(R["RR_SPECTYPE"]).astype(str) == "STAR")
        i = np.flatnonzero(np.logical_or.reduce(list(c.values())))
        old, _ = cat.read_manifest(I / "desi_dr1_bins_d41_top10_SN_B.parquet")
        n = i.size
        st = lambda d, k: np.char.strip(np.asarray(d[k][i]).astype(str))
        v = {"STAR_ID": 800001 + np.arange(n), "MWSALL_ROW": i, "TARGETID": np.asarray(R["TARGETID"][i]), "SURVEY": st(R, "SURVEY"),
             "PROGRAM": st(R, "PROGRAM"), "HEALPIX": np.asarray(R["HEALPIX"][i]), "TARGET_RA": R["TARGET_RA"][i], "TARGET_DEC": R["TARGET_DEC"][i],
             "GAIA_SOURCE_ID": np.asarray(G["SOURCE_ID"][i]), "SN_B": R["SN_B"][i], "SN_R": R["SN_R"][i], "SN_Z": R["SN_Z"][i],
             "RVS_VRAD": R["VRAD"][i], "RVS_VRAD_ERR": R["VRAD_ERR"][i], "SP_RV_ADOP": S["RV_ADOP"][i], "SP_SUCCESS": S["SUCCESS"][i],
             "SP_BESTGRID": st(S, "BESTGRID"), "RVS_TEFF": R["TEFF"][i], "RVS_LOGG": R["LOGG"][i], "SP_TEFF": S["TEFF"][i], "SP_LOGG": S["LOGG"][i],
             "FINAL_TEFF": S["TEFF"][i], "FINAL_LOGG": S["LOGG"][i], "FINAL_FEH": S["FEH"][i], "FINAL_ALPHAFE": S["ALPHAFE"][i],
             "BIN_KEPT": np.zeros(n, bool), "IN_PILOT": np.zeros(n, bool), "IN_EXT1000": np.zeros(n, bool)}
    rel = cat.spectra_relpaths(v["SURVEY"], v["PROGRAM"], v["HEALPIX"])
    v.update({k.upper() + "_RELPATH": np.array(rel[k]) for k in ("coadd", "rvmod", "spmod")})
    out = {}
    for k in old:
        t = np.asarray(old[k]).dtype
        x = v.get(k)
        out[k] = np.asarray(x) if x is not None else (np.full(n, np.nan) if t.kind == "f" else np.full(n, -1) if t.kind in "iu" else np.zeros(n, bool) if t.kind == "b" else np.array(["UNVERIFIED"] * n))
        out[k] = out[k].astype(t) if t.kind in "iufb" else out[k]
    dig = cat.manifest_digest(out)
    cat.write_manifest(out, {"sample_type": "D-55 hot-star candidates (retrieval manifest, labels unverified)", "manifest_sha256_content": dig},
                       I / "desi_dr1_hot_d55.parquet")
    print(json.dumps({"n": n, **{k: int(x.sum()) for k, x in c.items()}, "in_d41": int(np.isin(i, old["MWSALL_ROW"]).sum()), "digest": dig}))


if __name__ == "__main__":
    main()
