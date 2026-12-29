#!/usr/bin/env python
"""D-57: remove the emission lines of the new hot stars with the LVM-DAP, with the functions and the test of D-56.

  prepare  frame with the new stars that fail the D-48 emission test (nothing to do if none fails)
  run      LVM-DAP fit of that frame (frozen 2.1.6 code, D-48 observed templates)
  apply    cleaned spectra, links to all other spectra, and a table of the cleaned stars for the repeated test
  finish   after the repeated test: manifest; a star that still fails is left out (limit 1.10; 1.13 was accepted for 800032 only)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import clean_emission as ce                      # noqa: E402
import dap_hot_stars as dap                      # noqa: E402
from desi_lvm_rsp import catalog as cat, preprocess as pp          # noqa: E402

S, I, REP = ce.S, ROOT / "data/interim", ROOT / "reports/34_hot_d57"
DAMAGED = {810312}                               # inspection: hundreds of unmasked spikes, residual 0.205 (next star 0.069)
D, NEW, OUT = S / "hot_dap_d57", S / "data/interim/hot_d57_spectra", S / "data/interim/bins_d57_spectra"


def new_stars():
    m = pd.read_parquet(I / "desi_dr1_hot_d57.parquet").set_index("STAR_ID", drop=False)
    t = pd.read_parquet(REP / "emission/20_emission_lines.parquet").set_index("STAR_ID").reindex(m.STAR_ID)
    untested = t.T2_emis.isna() | ~np.isfinite(t.B_Ha_EW.astype(float))
    return m, t, ce.failing(t), untested


def path(r):
    return NEW / f"star_{int(r.STAR_ID):06d}.npz"


def prepare():
    m, t, bad, untested = new_stars(); print("new stars", len(m), "failing", int(bad.sum()), "without a complete test", int(untested.sum()))
    print(t[bad][["T2_emis", "T2_ratio", "B_Ha_EW", "B_Ha_eEW"]].assign(TEFF=m.FINAL_TEFF[bad]).round(3).to_string())
    for x in ("yaml", "logs", "out"):
        (D / x).mkdir(parents=True, exist_ok=True)
    if bad.any():
        dap.prepare(m[bad].reset_index(drop=True), path, D)


def apply():
    m, t, bad, _ = new_stars(); m = m[bad]; OUT.mkdir(exist_ok=True); rep = {}
    for src in (S / "data/interim/bins_d56_spectra", NEW):
        for f in src.glob("star_*.npz"):
            if not os.path.lexists(OUT / f.name):
                os.symlink(os.path.realpath(f), OUT / f.name)
    if bad.any():
        if not np.array_equal(pd.read_csv(D / "rows.csv").STAR_ID, m.STAR_ID):
            raise SystemExit("the DAP rows do not match the stars")
        with fits.open(D / "out/hot-d48.model.fits.gz") as h:
            H = h[0].header; names = [H[f"NAME{k}"] for k in range(h[0].data.shape[0])]; P = h[0].data.astype(float) / H.get("FLUXSCAL", 1.0); wg = H["CRVAL1"] + H["CDELT1"] * np.arange(P.shape[-1])
        gas = np.nan_to_num(P[[k for k, n in enumerate(names) if n.startswith("gas_model_best")]]).sum(0)
        for k, r in enumerate(m.itertuples(index=False)):
            ha = np.abs(wg - 6562.8) < 25
            if not gas[k][ha].sum() > 0:
                rep[int(r.STAR_ID)] = "no positive gas model at H-alpha"; continue
            s = dict(np.load(path(r))); v, src = ce.vel_src(r); o = pp.process_star(s, src, v, ivar_floor=1e-3, sp_linear=True)
            g = np.clip(gas[k] / ce.SCALE if np.nanmedian(P[0, k]) < 1e-6 else gas[k], 0, None); p = OUT / f"star_{int(r.STAR_ID):06d}.npz"
            if p.is_symlink():
                p.unlink()                                      # link of this folder, not the original spectrum
            np.savez_compressed(p, **ce.subtract(s, wg, g, v, o["fnorm_obs"])); rep[int(r.STAR_ID)] = {"max_gas": float(g.max())}
    man, _ = cat.read_manifest(I / "desi_dr1_hot_d57.parquet"); k = np.isin(man["STAR_ID"], [i for i, x in rep.items() if isinstance(x, dict)]); c = {a: np.asarray(b)[k] for a, b in man.items()}
    cat.write_manifest(c, {"sample_type": "D-57 cleaned stars", "manifest_sha256_content": cat.manifest_digest(c)}, I / "desi_dr1_hot_d57_cleaned.parquet")
    (REP / "emission/clean_d57.json").write_text(json.dumps(rep, indent=1)); print(json.dumps(rep, indent=1))


def finish():
    m, t, bad, untested = new_stars(); rep = json.loads((REP / "emission/clean_d57.json").read_text()); f = REP / "emission/after/20_emission_lines.parquet"
    a = pd.read_parquet(f).set_index("STAR_ID") if f.exists() else pd.DataFrame(columns=t.columns); passed = set(a.index[~ce.failing(a)]) if len(a) else set()
    out = set(m.STAR_ID[bad]) - passed | set(m.STAR_ID[untested]) | DAMAGED; man, _ = cat.read_manifest(I / "desi_dr1_bins_d57_raw.parquet"); man = {k: np.array(v) for k, v in man.items()}
    man["HOT_FLAG"][np.isin(man["STAR_ID"], list(passed))] |= 32; man = {k: v[~np.isin(man["STAR_ID"], list(out))] for k, v in man.items()}; dig = cat.manifest_digest(man)
    cat.write_manifest(man, {"sample_type": "D-57 sample", "manifest_sha256_content": dig}, I / "desi_dr1_bins_d57.parquet")
    s = {"decision": "D-57", "failed_test": int(bad.sum()), "cleaned_and_pass": len(passed), "left_out_still_failing": sorted(int(x) for x in set(m.STAR_ID[bad]) - passed), "left_out_untested": sorted(int(x) for x in m.STAR_ID[untested]),
         "left_out_damaged": sorted(DAMAGED), "new_stars_kept": int((man["HOT_FLAG"] & 128 > 0).sum()), "n_stars": len(man["STAR_ID"]), "digest": dig}
    (REP / "clean_summary.json").write_text(json.dumps(s, indent=1)); print(json.dumps(s, indent=1))


if __name__ == "__main__":
    {"prepare": prepare, "run": lambda: dap.run(*sys.argv[2:3], D=D), "apply": apply, "finish": finish}[sys.argv[1]]()
