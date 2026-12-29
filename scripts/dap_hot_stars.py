#!/usr/bin/env python
"""D-56: LVM-DAP run (frozen 2.1.6 code, D-48 observed templates) on the hot stars, one star per fibre of a frame.

prepare: rest-frame spectra (process_star, not dereddened) on the LVM grid, scaled to 1e-13, in the SFrame layout.
run: lvm-dap-conf with the production settings; no Gaia velocities or foreground (positions are not one pointing).
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
S = Path(os.environ.get("DESI_RSP_STORAGE", "."))
D, MT = S / "hot_dap", S / "mastar_test"
ENV = os.environ.get("LVMDAP_ENV", "lvmdap_env")
TEMPLATE = os.environ.get("LVM_REDUX", "lvm_redux") + "/0011XX/11111/60222/lvmSFrame-bin-00006109.fits"
SCALE = 1e-13


def prepare(m=None, path=None, D=D):
    """Default: the D-56 members.  Otherwise the stars m, with path(row) giving their spectra, in folder D."""
    import pandas as pd
    import yaml
    from astropy.io import fits
    sys.path.insert(0, str(ROOT / "src"))
    from desi_lvm_rsp import preprocess as pp
    d56 = m is None
    m = pd.read_parquet(ROOT / "data/interim/desi_dr1_hot_d56_members.parquet") if d56 else m
    alt = pd.read_parquet(ROOT / "data/interim/desi_dr1_hot_d55.parquet").set_index("MWSALL_ROW").STAR_ID
    n, nw = len(m), 12401
    F, V, M, L = np.zeros((n, nw), np.float32), np.zeros((n, nw), np.float32), np.ones((n, nw), np.uint8), np.ones((n, nw), np.float32)
    for k, r in enumerate(m.itertuples()):
        p = S / f"data/interim/bins_d56_raw_spectra/star_{r.STAR_ID:06d}.npz" if d56 else path(r)
        if d56 and not p.exists():                                       # stars retrieved earlier: same spectrum under the D-55 number
            p = S / f"data/interim/hot_d55_spectra/star_{alt[r.MWSALL_ROW]:06d}.npz"
        s = dict(np.load(p))
        sp = r.REGIME == "hot_sp"
        o = pp.process_star(s, "SPMOD" if sp else "RVMOD", float(r.SP_RV_ADOP if sp else r.RVS_VRAD), ivar_floor=1e-3, sp_linear=True)
        v = o["valid"][:nw] & np.isfinite(o["flux"][:nw]) & np.isfinite(o["err"][:nw]) & (o["err"][:nw] > 0)
        F[k, v] = o["flux"][:nw][v] * SCALE; V[k, v] = 1 / (o["err"][:nw][v] * SCALE) ** 2; M[k, v] = 0
        L[k] = np.where(np.isfinite(o["sigma"][:nw]) & (o["sigma"][:nw] > 0), np.hypot(o["sigma"][:nw], 0.27) * 2.354, 1.7)
    with fits.open(TEMPLATE) as h:
        t = h["SLITMAP"].data; q = np.resize(np.flatnonzero((t["targettype"] == "science") & (t["fibstatus"] == 0)), n); t = t[q].copy()
        t["fiberid"] = np.arange(1, n + 1); t["ra"], t["dec"] = 100 + 0.01 * (np.arange(n) % 11), 0.01 * (np.arange(n) // 11)
        hd = lambda k: h[k].header
        hh = fits.Header([("EXPOSURE", 1), ("POSCIRA", 100.05), ("POSCIDE", 0.05), ("POSCIPA", 0.0), ("OBJECT", "DESI hot stars"), ("COMMENT", "one DESI star per row; not an LVM exposure")])
        out = fits.HDUList([fits.PrimaryHDU(header=hh), fits.ImageHDU(F, hd("FLUX"), "FLUX"), fits.ImageHDU(V, hd("IVAR"), "IVAR"), fits.ImageHDU(M, hd("MASK"), "MASK"),
                            fits.ImageHDU(3600 + 0.5 * np.arange(nw, dtype=np.float32), hd("WAVE"), "WAVE"), fits.ImageHDU(L, hd("LSF"), "LSF"),
                            fits.ImageHDU(np.zeros_like(F), hd("SKY"), "SKY"), fits.BinTableHDU(t, name="SLITMAP")])
        out.writeto(D / "hot_stars_frame.fits", overwrite=True)
    m[["STAR_ID", "TARGETID", "MWSALL_ROW"]].to_csv(D / "rows.csv", index=False)
    c = yaml.safe_load((MT / "yaml/obs_00006109.yaml").read_text())
    for k in ("gaia_prior_source", "gas_prior_source", "gas_prior_sigma_gaia_kms", "gas_prior_redshift", "gas_map_velocity_half_range_kms"):
        c.pop(k, None)
    c.update({"output_path": str(D / "out") + "/", "redshift": [0.0, 0.0001, -0.0006, 0.0006], "auto-redshift": False, "use_gaia_vel": False, "gaia_foreground": False,
              "gaia_star_cleaning": False, "gas_map_enabled": False, "gas_map_halpha_weighted_seed": False, "gas_map_halpha_only_fallback": False, "gas_map_spatial_peak_seed": False, "do_plots": 0})
    (D / "yaml/hot.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    print(n, "stars; median valid fraction", round(float(1 - M.mean()), 3))


def run(workers="6", D=D):
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONPATH=str(MT / "code"), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    with open(D / "logs/hot.log", "w") as f:
        r = subprocess.run(["nice", "-n", "5", f"{ENV}/bin/python", f"{ENV}/bin/lvm-dap-conf", str(D / "hot_stars_frame.fits"), "hot-d48", str(D / "yaml/hot.yaml"),
                            "--output-profile", "compact", "--fiber-workers", workers], cwd=os.environ.get("LVMDAP_WORKDIR", "."), env=env, stdout=f, stderr=subprocess.STDOUT)
    print("exit", r.returncode)
    sys.exit(r.returncode)


if __name__ == "__main__":
    prepare() if sys.argv[1] == "prepare" else run(*sys.argv[2:])
