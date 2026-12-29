#!/usr/bin/env python
"""D-57 observed templates on four LVM exposures of the MaStar comparison, against the recorded D-48 fits.

Same frames, frozen LVM-DAP 2.1.6 code and options as scripts/run_mastar_test.py; only the two template files change.
  fit       four exposures, two at a time       compare   reports/35_two_stage_d57/lvm_fits.json (spectra with S/N >= 10)
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mastar_test as t                      # noqa: E402

REPO = Path(__file__).resolve().parents[1]
E = ["00010553", "00052296", "00006449", "00006446"]
L = str(REPO / "data/processed/two_stage_d57/desi-d57ts-obs-cl-{}.fits")


def fit():
    import yaml
    j = json.loads((t.ROOT / "jobs.json").read_text())
    for e in E:
        c = yaml.safe_load((t.ROOT / "yaml" / f"obs_{e}.yaml").read_text()); out = t.ROOT / "out/obs57" / e; out.mkdir(parents=True, exist_ok=True)
        c.update({"output_path": str(out) + "/", "rsp-file": L.format(342), "rsp-nl-file": L.format(36)})
        (t.ROOT / "yaml" / f"obs57_{e}.yaml").write_text(yaml.safe_dump(c, sort_keys=False)); j[f"obs57:{e}"] = j[f"obs:{e}"]
    (t.ROOT / "jobs.json").write_text(json.dumps(j, indent=1))
    with ThreadPoolExecutor(2) as p:
        list(p.map(t.run, [f"obs57:{e}" for e in E]))


def compare():
    from astropy.io import fits
    rng, S, A = np.random.default_rng(35), {}, []
    for e in E:
        a, b = (fits.getdata(next((t.ROOT / "out" / k / e).glob("dap-*.dap.fits*")), "RSP") for k in ("obs", "obs57"))
        if not np.array_equal(a["id"], b["id"]):
            raise SystemExit(f"different spectra in {e}")
        ok = np.isfinite(a["MIN_CHISQ"] * b["MIN_CHISQ"]) & (a["med_flux"] > 10 * a["e_med_flux"]) & np.isfinite(a["e_z"])
        d = np.stack([b["MIN_CHISQ"] / a["MIN_CHISQ"], b["Teff"] - a["Teff"], b["Log_g"] - a["Log_g"], b["Fe"] - a["Fe"], b["alpha"] - a["alpha"], b["Av"] - a["Av"], (b["z"] - a["z"]) * 299792.458], 1)[ok]; A.append(d)
        S[e] = {"N": int(ok.sum()), **dict(zip(("chi2_ratio", "dTeff", "dlogg", "dFeH", "daFe", "dAv", "dv"), np.round(np.median(d, 0), 4).tolist()))}
    d = np.concatenate(A); S["all"] = {"N": len(d), "chi2_lower": int((d[:, 0] < 1).sum()), **{k: [round(float(np.median(d[:, i])), 4), round(float(np.std([np.median(rng.choice(d[:, i], len(d))) for _ in range(300)])), 4)] for i, k in enumerate(("chi2_ratio", "dTeff", "dlogg", "dFeH", "daFe", "dAv", "dv"))}}
    (REPO / "reports/35_two_stage_d57/lvm_fits.json").write_text(json.dumps(S, indent=1)); print(json.dumps(S, indent=1))


if __name__ == "__main__":
    {"fit": fit, "compare": compare}[sys.argv[1]]()
