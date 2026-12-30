#!/usr/bin/env python
"""D-59: MaStar templates with the correct wavelength zero point (CRVAL1 3650, not 3651) and their test on LVM spectra.

  make       corrected copies in DIR, checked against the originals, and offsets against the DESI D-57 templates
  fit P N    the 15 exposures of D-49 with the corrected 342 and 36, part P of N (two fits at a time)
  compare    gas and stellar velocities, and DESI minus MaStar with the method of report 29, before and after the correction
"""
import os
import json
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mastar_test as t                      # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SRC, DIR = Path(os.environ.get("LVMDAP_PRODUCTS", "lvmdap") + "/my_templates"), t.ROOT.parent / "mastar_v2"
N, C = (4, 12, 36, 100, 108, 342), 299792.458
E = [e for e in t.EXPO if e != "00006109"]       # one spectrum with S/N >= 10; not in the comparison


def correct(n):
    from astropy.io import fits
    a, b = SRC / f"mstar-stlib-cl-{n}.fits.gz", DIR / f"mstar-stlib-v2-cl-{n}.fits.gz"
    with fits.open(a, memmap=False) as h:
        if (h[0].header["CRVAL1"], h[2].header["CRVAL1"]) != (3651.0, 3650.0):
            raise SystemExit(f"unexpected header in {a}")
        h[0].header["CRVAL1"] = 3650.0
        for x in ("2026-12-29: CRVAL1 corrected from 3651 to 3650 Angstrom (air).", "The spectra and all other extensions are unchanged."):
            h[0].header.add_history(x)
        h.writeto(b, overwrite=True)
    with fits.open(a, memmap=False) as h, fits.open(b, memmap=False) as g:
        same = len(h) == len(g) and all(x.data.tobytes() == y.data.tobytes() for x, y in zip(h, g))
        diff = [k for x, y in zip(h, g) for k in fits.HeaderDiff(x.header, y.header, ignore_keywords=["HISTORY"]).diff_keyword_values]
        ok = same and diff == ["CRVAL1"] and g[0].header["CRVAL1"] == 3650
    return n, bool(ok), offsets(b)


def offsets(f):
    """Shift of the templates against the DESI template of nearest parameters (km/s, positive = redder)."""
    from astropy.io import fits
    from scipy.ndimage import gaussian_filter1d, uniform_filter1d

    def load(p):
        with fits.open(p, memmap=False) as h:
            x, q = h[0].header, h["PARAMETERS"].data
            return x["CRVAL1"] + x["CDELT1"] * np.arange(x["NAXIS1"]), h[0].data.astype(float), np.array([q["TEFF"], q["LOGG"], q["MET"]], float).T
    wd, Fd, Pd = load(REPO / "data/processed/two_stage_d57/desi-d57ts-mod-cl-342.fits"); wm, Fm, Pm = load(f); R = {}
    for a, b in ((3890, 4050), (4100, 4500), (4800, 5500), (6000, 6800), (8400, 8800)):
        lw = np.arange(np.log(a - 60), np.log(b + 60), 10 / C); k = (lw > np.log(a)) & (lw < np.log(b)); s = np.arange(-20, 21); o = []
        for i in range(0, len(Fm), max(1, len(Fm) // 60)):
            j = np.argmin((((Pd - Pm[i]) / [0.02, 0.3, 0.2]) ** 2).sum(1)); x, y = np.interp(lw, np.log(wm), Fm[i]), gaussian_filter1d(np.interp(lw, np.log(wd), Fd[j]), 5)
            x, y = (v / uniform_filter1d(v, 400) - 1 for v in (x, y)); c = np.array([np.corrcoef(x[k], np.roll(y, q)[k])[0, 1] for q in s]); q = c.argmax()
            if 0 < q < 40 and c[q] > 0.8:
                z = np.polyfit(s[q - 1:q + 2], c[q - 1:q + 2], 2); o.append(-z[1] / 2 / z[0] * 10)
        R[f"{a}-{b}"] = [round(float(np.median(o)), 1), len(o)] if o else None
    return R


def make():
    DIR.mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as p:
        R = {n: {"only_CRVAL1_changed": ok, "km_s_against_DESI": o} for n, ok, o in p.map(correct, N)}
    out = REPO / "reports/37_mastar_zeropoint"; out.mkdir(exist_ok=True); (out / "files.json").write_text(json.dumps(R, indent=1))
    for n, r in R.items():
        print(n, r["only_CRVAL1_changed"], r["km_s_against_DESI"])
    if not all(r["only_CRVAL1_changed"] for r in R.values()):
        raise SystemExit("a copy differs from its original")


def prepare():
    import yaml
    j = json.loads((t.ROOT / "jobs.json").read_text())
    for e in E:
        c = yaml.safe_load((t.ROOT / "yaml" / f"mastar_{e}.yaml").read_text()); out = t.ROOT / "out/mastar2" / e; out.mkdir(parents=True, exist_ok=True)
        c.update({"output_path": str(out) + "/", "rsp-file": str(DIR / "mstar-stlib-v2-cl-342.fits.gz"), "rsp-nl-file": str(DIR / "mstar-stlib-v2-cl-36.fits.gz")})
        (t.ROOT / "yaml" / f"mastar2_{e}.yaml").write_text(yaml.safe_dump(c, sort_keys=False)); j[f"mastar2:{e}"] = j[f"mastar:{e}"]
        if not Path(j[f"mastar:{e}"]).exists():
            raise SystemExit("missing frame " + j[f"mastar:{e}"])
    (t.ROOT / "jobs.json").write_text(json.dumps(j, indent=1)); print("prepared", len(E))


def fit(part, n):
    with ThreadPoolExecutor(2) as p:
        list(p.map(t.run, [f"mastar2:{e}" for e in E[int(part)::int(n)]]))
    bad = [e for e in E[int(part)::int(n)] if not list((t.ROOT / "out/mastar2" / e).glob("dap-*.dap.fits*"))]
    sys.exit(f"missing {bad}" if bad else 0)


def velocities(e):
    import gzip
    import io
    from astropy.io import fits
    o = {}
    for a in ("mastar", "mastar2", "obs"):
        with fits.open(io.BytesIO(gzip.open(next((t.ROOT / "out" / a / e).glob("dap-*.dap.fits.gz"))).read())) as h:
            r = h["RSP"].data; o[a] = [np.asarray(r["z"], float) * C, np.asarray(r["e_z"], float), np.asarray(h["BEST_ELINES_R_1_C01"].data["vel_Halpha_6562.85_best_C01"], float), np.asarray(r["med_flux"] / r["e_med_flux"], float), np.asarray(r["id"]).astype(str)]
    if not all(np.array_equal(o[a][4], o["obs"][4]) for a in o):
        raise SystemExit("different spectra in " + e)
    ok = (o["mastar"][3] >= 10) & np.all([np.isfinite(o[a][0] * o[a][1] * o[a][2]) for a in o], 0); g = lambda x: float(np.median(x[ok]))
    return e, {"N": int(ok.sum()), **{f"gas-stars {a}": g(o[a][2] - o[a][0]) for a in o}, "stars DESI-MaStar before": g(o["obs"][0] - o["mastar"][0]), "stars DESI-MaStar after": g(o["obs"][0] - o["mastar2"][0]), "gas after-before": g(o["mastar2"][2] - o["mastar"][2])}


def compare():
    """The analysis of report 29 is run unchanged on a tree of links in which 'mastar' is the corrected arm."""
    sys.path.insert(0, str(REPO / "reports/evidence/probes"))
    import contextlib
    import io
    import mastar_controlled as m
    out = REPO / "reports/37_mastar_zeropoint"; tree = t.ROOT.parent / "mastar_v2_compare"; tree.mkdir(exist_ok=True)
    for a, b in (("mastar", "mastar2"), ("obs", "obs"), ("mod", "mod")):
        if not (tree / a).is_symlink():
            (tree / a).symlink_to(t.ROOT / "out" / b)
    m.ROOT, m.OUT = tree, out
    with contextlib.redirect_stdout(io.StringIO()):
        m.main()
    new, old = json.loads((out / "29_per_exposure.json").read_text()), json.loads((REPO / "reports/29_mastar_controlled/29_per_exposure.json").read_text())
    (out / "29_per_exposure.json").rename(out / "per_exposure.json"); (out / "29_summary.json").rename(out / "summary.json")
    use = [e for e in new if "obs" in new[e] and "obs" in old.get(e, {})]; rng = np.random.default_rng(49); R = {"exposures": use}

    def boot(per):
        f = lambda ix: float(np.nanmedian(np.concatenate([per[i] for i in ix]))); n = len(per)
        return [round(f(range(n)), 4), round(float(np.nanstd([f(rng.integers(0, n, n)) for _ in range(500)])), 4)]
    for lab, D in (("before", old), ("after", new)):
        R[lab] = {"N": sum(D[e]["n_spec"] for e in use)}
        for a in ("obs", "mod"):
            R[lab][a] = {k: boot([np.array(D[e][a][k], float) - np.array(D[e]["mastar"][k], float) for e in use]) for k in ("Teff", "Log_g", "Fe", "alpha", "Av", "disp")}
            R[lab][a]["chi2 ratio"] = boot([np.array(D[e][a]["chi2"]) / np.array(D[e]["mastar"]["chi2"]) for e in use])
            R[lab][a]["chi2 lower"] = int(sum((np.array(D[e][a]["chi2"]) < np.array(D[e]["mastar"]["chi2"])).sum() for e in use))
    with ProcessPoolExecutor(4) as p:
        V = {e: v for e, v in p.map(velocities, use) if v["N"] >= 3}
    R["velocity"] = {k: [round(float(np.median(x)), 1), round(float(np.std([np.median(rng.choice(x, len(x))) for _ in range(1000)])), 1)] for k in next(iter(V.values())) if k != "N" for x in [np.array([v[k] for v in V.values()])]}
    R["velocity_per_exposure"] = V; (out / "comparison.json").write_text(json.dumps(R, indent=1))
    print(len(use), "exposures;", json.dumps({k: R[k] for k in ("before", "after", "velocity")}, indent=0).replace("\n", " "))
    for e, v in V.items():
        print(e, {k: round(x, 1) for k, x in v.items()})


if __name__ == "__main__":
    {"make": make, "prepare": prepare, "fit": fit, "compare": compare}[sys.argv[1]](*sys.argv[2:])
