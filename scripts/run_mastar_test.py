#!/usr/bin/env python
"""D-49: LVM-DAP fits of the same binned frames with three template families (MaStar, D-48 observed, D-48 model).

Only the template files, output path and code directory differ between arms; the YAML of the production run
1.4.0-alpha-bin/2.1.6 is otherwise kept, with w-range 3700-9800 A (D-49).  The code is a frozen copy of the
installed package.  Nothing is written outside <root>.   python run_mastar_test.py prepare|list|run JOB
"""
import os
import json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(os.environ.get("DESI_RSP_STORAGE", ".") + "/mastar_test")
Y = Path(os.environ.get("LVMDAP_PRODUCTS", "lvmdap") + "/1.4.0-alpha-bin/2.1.6/yaml")
CWD = os.environ.get("LVMDAP_WORKDIR", "."); ENV = os.environ.get("LVMDAP_ENV", "lvmdap_env")
T = os.environ.get("LVMDAP_PRODUCTS", "lvmdap") + "/desi_templates/desi-d48ts-{}-cl-{}.fits"
RUNS = Path(os.environ.get("LVMDAP_ANALYSIS", "lvmdap_analysis") + "/1.3.2/2.0.1e")
EXPO = ["00010553"] + [f"{e:08d}" for e in (3489, 6109, 6110, 6111, 6113, 6114, 6115, 6116, 6117, 6445, 6446, 6447, 6448, 6449, 52296)]


def mastar():
    from astropy.io import fits
    f = next(RUNS.rglob("dap-rsp342-sn5-00006109.dap.fits.gz"))
    d = fits.open(f)["INFO"].data
    i = dict(zip(d["param"], d["value"]))
    r = [str(i.get(k) or i.get(k.replace("_", "-"))) for k in ("rsp_file", "rsp_nl_file")]
    return [x if x.startswith("/") else str((Path(CWD) / x).resolve()) for x in r]


def jobs():
    arms = ("mastar", "obs", "mod")
    return [f"{a}:{EXPO[0]}" for a in arms] + [f"obsrep:{EXPO[0]}"] + [f"{a}:{e}" for e in EXPO[1:] for a in arms]


def prepare():
    import yaml
    ms = mastar(); print("MaStar", ms, [os.path.exists(x) for x in ms])
    tab = {"mastar": ms, **{a: [T.format(a[:3], 342), T.format(a[:3], 36)] for a in ("obs", "mod", "obsrep")}}
    meta = {}
    for j in jobs():
        a, e = j.split(":")
        c = yaml.safe_load((Y / f"lvm-dap_SN5_{e}.yaml").read_text())
        rel = c["output_path"].split("/2.1.6/")[1].strip("/")
        out = ROOT / "out" / a / e; out.mkdir(parents=True, exist_ok=True)
        c.update({"output_path": str(out) + "/", "lvmdap_dir": str(ROOT / "code"), "rsp-file": tab[a][0],
                  "rsp-nl-file": tab[a][1], "w-range": [3700, 9800]})
        (ROOT / "yaml" / f"{a}_{e}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
        fr = os.environ.get("LVM_REDUX", "lvm_redux") + f"/{rel.rsplit('/', 1)[0]}/lvmSFrame-bin-{e}.fits"
        meta[j] = fr
    print({f: os.path.exists(f) for f in sorted(set(meta.values()))})
    (ROOT / "jobs.json").write_text(json.dumps(meta, indent=1))


def run(j):
    a, e = j.split(":"); fr = json.loads((ROOT / "jobs.json").read_text())[j]
    if list((ROOT / "out" / a / e).glob("dap-*.dap.fits*")):
        return print(j, "exists", flush=True)
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONPATH=str(ROOT / "code"), OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    t = time.time()
    with open(ROOT / "logs" / f"{a}_{e}.log", "w") as f:
        r = subprocess.run(["nice", "-n", "15", f"{ENV}/bin/python", f"{ENV}/bin/lvm-dap-conf", fr, f"dap-rsp342-sn5-{e}",
                            str(ROOT / "yaml" / f"{a}_{e}.yaml"), "--output-profile", "compact", "--fiber-workers", "2"],
                           cwd=CWD, env=env, stdout=f, stderr=subprocess.STDOUT)
    print(j, "exit", r.returncode, f"{(time.time() - t) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    {"prepare": prepare, "list": lambda: print("\n".join(jobs()))}.get(sys.argv[1], lambda: run(sys.argv[2]))()
