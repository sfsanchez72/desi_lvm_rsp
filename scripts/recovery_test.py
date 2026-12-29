#!/usr/bin/env python
"""D-50 first stage: recovery of stellar parameters with the D-56 templates from held-out DESI stars.

  pool      held-out stars on disk (no star of the D-56 manifest), stratified in log Teff and log g
  frames    simulated frames (SFrame layout, one spectrum per row) and truth table
  run K ... LVM-DAP fits of frames K
  lowsn     frames 100 and 101 with the S/N = 5 spectra of all frames and SN_CUT = 2: with the standard SN_CUT = 5 the DAP
            does not fit them and writes values interpolated from other fibres, unrelated here; only SN_CUT changes
"""
import subprocess
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from desi_lvm_rsp import catalog as cat, dust, preprocess as pp        # noqa: E402

S = Path(os.environ.get("DESI_RSP_STORAGE", "."))
D, MT, SP = S / "recovery_d56", S / "mastar_test", S / "data/interim"
I = ROOT / "data/interim"
ENV = os.environ.get("LVMDAP_ENV", "lvmdap_env")
TEMPLATE = os.environ.get("LVM_REDUX", "lvm_redux") + "/0011XX/11111/60222/lvmSFrame-bin-00006109.fits"
SCALE, NW, NF = 1e-13, 12401, 110
LIB = ROOT / "data/processed/two_stage_d56"


def pool(n_max=1500):
    used = set(pd.read_parquet(I / "desi_dr1_bins_d56.parquet", columns=["TARGETID"]).TARGETID)
    c = pd.read_parquet(I / "desi_dr1_candidates_d56.parquet").drop_duplicates("TARGETID").set_index("TARGETID", drop=False)
    f = []
    for d in ("bincomp_spectra", "bincomp_spectra_retry"):
        f += [(int(np.load(p)["TARGETID"]), str(p)) for p in sorted((SP / d).glob("star_*.npz"))]
    ext, _ = cat.read_manifest(I / "desi_dr1_ext1000_proposed.parquet")
    f += [(int(t), str(I / f"ext1000_spectra/ext_{int(e):04d}.npz")) for t, e in zip(ext["TARGETID"], ext["EXT_ID"])]
    q = pd.DataFrame(f, columns=["TARGETID", "PATH"]).drop_duplicates("TARGETID")
    q = q[~q.TARGETID.isin(used) & q.TARGETID.isin(c.index) & q.PATH.map(os.path.exists)]
    m = c.loc[q.TARGETID].reset_index(drop=True); m["PATH"] = q.PATH.to_numpy(); print("held-out on disk", len(m))
    cell = np.floor(m.FINAL_LOG10_TEFF / 0.03).astype(int).astype(str) + "_" + np.floor(m.FINAL_LOGG / 0.5).astype(int).astype(str)
    m = m.assign(cell=cell).sample(frac=1, random_state=50); m["k"] = m.groupby("cell").cumcount()
    m = m.sort_values("k", kind="stable").head(n_max).drop(columns="k").reset_index(drop=True)
    m["STAR_ID"] = 900001 + np.arange(len(m)); m["IN_PILOT"] = False
    from astropy.io import fits
    with fits.open(os.environ.get("DESI_MWSALL", "data/raw/mwsall-pix-iron.fits"), memmap=True) as h:
        g = h["GAIA"].data; k = lambda x, r: np.asarray(g[x])[np.asarray(r, int)].astype(float)
        ref = dust.d45_reference(c.REGIME.to_numpy(str), c.FINAL_TEFF.to_numpy(float), *(k(x, c.MWSALL_ROW) for x in ("AZERO_GSPPHOT", "PARALLAX", "PARALLAX_ERROR")), c.TARGET_RA.to_numpy(float), c.TARGET_DEC.to_numpy(float))
        a = dust.d45_a0(m.REGIME.to_numpy(str), m.FINAL_TEFF.to_numpy(float), *(k(x, m.MWSALL_ROW) for x in ("AZERO_GSPPHOT", "PARALLAX", "PARALLAX_ERROR")), m.TARGET_RA.to_numpy(float), m.TARGET_DEC.to_numpy(float), ref)
    m["A0"] = a["A0"]; m = m[np.isfinite(m.A0)].reset_index(drop=True)          # truth needs a dereddened spectrum
    L = D / "pool_spectra"; L.mkdir(parents=True, exist_ok=True)
    for s, p in zip(m.STAR_ID, m.PATH):
        if not os.path.lexists(L / f"star_{s:06d}.npz"):
            os.symlink(os.path.realpath(p), L / f"star_{s:06d}.npz")
    m.to_parquet(D / "pool.parquet"); print("pool", len(m), m.REGIME.value_counts().to_dict(), "cool giants", int(((m.FINAL_TEFF < 5000) & (m.FINAL_LOGG < 3.5)).sum()))


def _spec(r):
    s = dict(np.load(r["PATH"])); sp = r["REGIME"] == "hot_sp"
    o = pp.process_star(s, "SPMOD" if sp else "RVMOD", float(r["SP_RV_ADOP"] if sp else r["RVS_VRAD"]), a0=float(r["A0"]), ivar_floor=1e-3, sp_linear=True)
    w, v = o["wave"], o["valid"]
    if v[(w >= 3650) & (w < 9790)].mean() < 0.98:
        return None
    return np.interp(w, w[v], o["flux"][v]).astype(np.float32), v, np.interp(w, w[v], o["sigma"][v]).astype(np.float32)


def frames():
    import yaml
    from multiprocessing import Pool
    from astropy.io import fits
    from scipy.ndimage import gaussian_filter1d
    m = pd.read_parquet(D / "pool.parquet"); e = pd.read_parquet(D / "emission/20_emission_lines.parquet").set_index("STAR_ID").loc[m.STAR_ID]
    m = m[~((e.T2_emis == 1) | ((e.B_Ha_EW <= -1) & (e.B_Ha_EW.abs() / e.B_Ha_eEW >= 5))).to_numpy()].reset_index(drop=True)
    with Pool(6) as p:
        X = p.map(_spec, m.to_dict("records"), chunksize=8)
    k = [i for i, x in enumerate(X) if x is not None]; m = m.iloc[k].reset_index(drop=True)
    F, G = np.array([X[i][0] for i in k]), np.array([X[i][2] for i in k]); w = pp.output_grid()[0]; print("usable stars", len(m))
    rng = np.random.default_rng(50); T = m.FINAL_LOG10_TEFF.to_numpy(float); Q = m[["FINAL_LOG10_TEFF", "FINAL_LOGG", "FINAL_FEH", "FINAL_ALPHAFE"]].to_numpy(float)
    jobs = [("star", 1, 50.0, np.array([i]), np.ones(1)) for i in rng.permutation(len(m))[:300]]
    for n in (5, 25, 125):
        for sn in (5.0, 20.0, 100.0):
            for _ in range(40):                         # temperature centre and width vary, so that the means span a range
                pr = np.exp(-0.5 * ((T - rng.uniform(3.55, 3.88)) / rng.uniform(0.02, 0.12)) ** 2) + 1e-9
                jobs.append(("mix", n, sn, rng.choice(len(m), n, replace=False, p=pr / pr.sum()), rng.dirichlet(np.ones(n))))
    rng.shuffle(jobs); rows, Y, V, L = [], [], [], []
    for j, (kind, n, sn, ix, wt) in enumerate(jobs):
        f = wt @ F[ix]; q = wt @ Q[ix]; vel, sig, av = rng.uniform(-150, 150), rng.uniform(0, 30), rng.uniform(0, 1.5)
        lw = np.log(w); g = np.linspace(lw[0], lw[-1], w.size); dv = (g[1] - g[0]) * pp.C_KMS
        y = gaussian_filter1d(np.interp(g, lw, f), max(sig / dv, 1e-3)); y = np.interp(lw - vel / pp.C_KMS, g, y) / dust.deredden_factor(w, av, 3.1)
        y = y[:NW]; s = np.median(y[(w[:NW] > 5450) & (w[:NW] < 5550)]) / sn
        rows.append(dict(frame=j // NF, row=j % NF, kind=kind, n=n, sn=sn, lteff=q[0], logg=q[1], feh=q[2], afe=q[3], v=vel, sigma=sig, av=av, stars=" ".join(str(x) for x in m.STAR_ID.iloc[ix])))
        Y.append((y + rng.normal(0, s, NW)) * SCALE); V.append(np.full(NW, 1 / (s * SCALE) ** 2)); L.append(np.hypot(wt @ G[ix], 0.27)[:NW] * 2.354)
    t = pd.DataFrame(rows); t.to_csv(D / "truth.csv", index=False); (D / "yaml").mkdir(exist_ok=True)
    with fits.open(TEMPLATE) as h:
        for k in range(t.frame.max() + 1):
            z = np.flatnonzero(t.frame == k); n = z.size; b = h["SLITMAP"].data
            b = b[np.resize(np.flatnonzero((b["targettype"] == "science") & (b["fibstatus"] == 0)), n)].copy()
            b["fiberid"] = np.arange(1, n + 1); b["ra"], b["dec"] = 100 + 0.01 * (np.arange(n) % 11), 0.01 * (np.arange(n) // 11)
            A = lambda x: np.array([x[i] for i in z], np.float32)
            hh = fits.Header([("EXPOSURE", k + 1), ("POSCIRA", 100.05), ("POSCIDE", 0.05), ("POSCIPA", 0.0), ("COMMENT", "simulated from DESI stars; not an LVM exposure")])
            fits.HDUList([fits.PrimaryHDU(header=hh), fits.ImageHDU(A(Y), h["FLUX"].header, "FLUX"), fits.ImageHDU(A(V), h["IVAR"].header, "IVAR"),
                          fits.ImageHDU(np.zeros((n, NW), np.uint8), h["MASK"].header, "MASK"), fits.ImageHDU(w[:NW].astype(np.float32), h["WAVE"].header, "WAVE"),
                          fits.ImageHDU(A(L), h["LSF"].header, "LSF"), fits.ImageHDU(np.zeros((n, NW), np.float32), h["SKY"].header, "SKY"),
                          fits.BinTableHDU(b, name="SLITMAP")]).writeto(D / f"sim_{k}.fits", overwrite=True)
            c = yaml.safe_load((S / "hot_dap/yaml/hot.yaml").read_text())
            c.update({"output_path": str(D / f"out/{k}") + "/", "rsp-file": str(LIB / "desi-d56ts-obs-cl-342.fits"), "rsp-nl-file": str(LIB / "desi-d56ts-obs-cl-36.fits")})
            (D / f"out/{k}").mkdir(parents=True, exist_ok=True); (D / f"yaml/sim_{k}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    print(t.groupby(["kind", "n", "sn"]).size().to_string(), "\nframes", t.frame.max() + 1)


def lowsn(cut=2):
    import yaml
    from astropy.io import fits
    t = pd.read_csv(D / "truth.csv").sort_values(["frame", "row"]); q = t[t.sn == 5].reset_index(drop=True); o = []
    H = {k: fits.open(D / f"sim_{k}.fits") for k in sorted(q.frame.unique())}
    for j, g in enumerate((q.iloc[::2], q.iloc[1::2])):
        K, n = 100 + j, len(g); h = H[0]; b = h["SLITMAP"].data[:n].copy(); L = [fits.PrimaryHDU(header=h[0].header)]
        for x in h[1:]:
            L.append(fits.BinTableHDU(b, name="SLITMAP") if x.name == "SLITMAP" else x.copy() if x.name == "WAVE" else
                     fits.ImageHDU(np.array([H[a][x.name].data[i] for a, i in zip(g.frame, g.row)]), x.header, x.name))
        L[0].header["EXPOSURE"] = K + 1; fits.HDUList(L).writeto(D / f"sim_{K}.fits", overwrite=True)
        c = yaml.safe_load((D / "yaml/sim_0.yaml").read_text()); c.update({"output_path": str(D / f"out/{K}") + "/", "SN_CUT": cut})
        (D / f"out/{K}").mkdir(parents=True, exist_ok=True); (D / f"yaml/sim_{K}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
        o.append(pd.DataFrame({"frame": g.frame, "row": g.row, "new_frame": K, "new_row": range(n)}))
    pd.concat(o).to_csv(D / "lowsn_rows.csv", index=False); print("S/N = 5 spectra", len(q), "in frames 100, 101")


def run(ks, workers=os.environ.get("RECOVERY_WORKERS", "4")):
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONPATH=str(MT / "code"), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    bad = 0
    for k in ks:
        with open(D / f"run_{k}.log", "w") as f:
            r = subprocess.run(["nice", "-n", "10", f"{ENV}/bin/python", f"{ENV}/bin/lvm-dap-conf", str(D / f"sim_{k}.fits"), f"sim-{k}", str(D / f"yaml/sim_{k}.yaml"),
                                "--output-profile", "compact", "--fiber-workers", workers], cwd=os.environ.get("LVMDAP_WORKDIR", "."), env=env, stdout=f, stderr=subprocess.STDOUT)
        ok = r.returncode == 0 and (D / f"out/{k}/sim-{k}.dap.fits.gz").exists(); bad += not ok; print("frame", k, "ok" if ok else f"FAILED {r.returncode}", flush=True)
    sys.exit(bad > 0)


if __name__ == "__main__":
    {"pool": pool, "frames": frames, "lowsn": lowsn}[sys.argv[1]]() if sys.argv[1] != "run" else run(sys.argv[2:])
