#!/usr/bin/env python
"""D-62: the simulated spectra of D-50 fitted with version 57.  Same frames and options; only the templates change.   recovery_v57.py K ..."""
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recovery_test as r                        # noqa: E402

OLD, NEW = r.D, r.S / "recovery_d57"
LIB = r.ROOT / "data/processed/two_stage_d57"


def prepare(k):
    (NEW / "yaml").mkdir(parents=True, exist_ok=True); (NEW / f"out/{k}").mkdir(parents=True, exist_ok=True)
    f = NEW / f"sim_{k}.fits"
    if not f.exists():
        f.symlink_to(OLD / f.name)
    a = yaml.safe_load((OLD / f"yaml/sim_{k}.yaml").read_text()); c = dict(a)
    c.update({"output_path": str(NEW / f"out/{k}") + "/", "rsp-file": str(LIB / "desi-d57ts-obs-cl-342.fits"), "rsp-nl-file": str(LIB / "desi-d57ts-obs-cl-36.fits")})
    assert {x for x in c if c[x] != a[x]} == {"output_path", "rsp-file", "rsp-nl-file"} and all(Path(c[x]).exists() for x in ("rsp-file", "rsp-nl-file"))
    (NEW / f"yaml/sim_{k}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))


if __name__ == "__main__":
    ks = [k for k in map(int, sys.argv[1:]) if not (NEW / f"out/{k}/sim-{k}.dap.fits.gz").exists()]
    for k in ks:
        prepare(k)
    r.D = NEW; r.run(ks)
