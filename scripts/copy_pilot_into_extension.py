#!/usr/bin/env python3
"""Copy the already-retrieved pilot stars into the extension spectra directory.

Each extension star with IN_PILOT is matched to its pilot star by MWSALL_ROW and TARGETID;
the pilot npz arrays are written unchanged as ext_XXXX.npz, with the identifier key PILOT_ID
replaced by EXT_ID (the build script reads one file per manifest id).  Every array except the
identifier is checked to be byte-identical after the write.

    PYTHONNOUSERSITE=1 python -I scripts/copy_pilot_into_extension.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from desi_lvm_rsp import catalog as cat     # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ext-manifest", default=str(ROOT / "data/interim/desi_dr1_ext1000_proposed.parquet"))
    ap.add_argument("--pilot-manifest", default=str(ROOT / "data/interim/desi_dr1_pilot_proposed.parquet"))
    ap.add_argument("--pilot-spectra", default=str(ROOT / "data/interim/pilot_spectra"))
    ap.add_argument("--out", default=str(ROOT / "data/interim/ext1000_spectra"))
    a = ap.parse_args(argv)
    em, _ = cat.read_manifest(a.ext_manifest)
    pm, _ = cat.read_manifest(a.pilot_manifest)
    prow = {int(r): (int(p), int(t)) for r, p, t in zip(pm["MWSALL_ROW"], pm["PILOT_ID"], pm["TARGETID"])}
    n = 0
    for eid, row, tid, inp in zip(em["EXT_ID"], em["MWSALL_ROW"], em["TARGETID"], em["IN_PILOT"]):
        if not inp:
            continue
        pid, ptid = prow[int(row)]
        if ptid != int(tid):
            raise SystemExit(f"TARGETID mismatch for EXT_ID {eid}")
        s = dict(np.load(Path(a.pilot_spectra) / f"pilot_{pid:03d}.npz"))
        if int(s["TARGETID"]) != int(tid) or int(s["PILOT_ID"]) != pid:
            raise SystemExit(f"npz identity mismatch for pilot {pid}")
        s.pop("PILOT_ID")
        s["EXT_ID"] = np.asarray(int(eid))
        dst = Path(a.out) / f"ext_{int(eid):04d}.npz"
        if dst.exists():
            raise SystemExit(f"{dst} exists")
        np.savez(dst, **s)
        chk = np.load(dst)
        for k, v in s.items():
            if chk[k].dtype != v.dtype or chk[k].tobytes() != v.tobytes():
                raise SystemExit(f"array {k} differs after write ({dst})")
        n += 1
    print(f"copied {n} pilot stars")
    return 0


if __name__ == "__main__":
    sys.exit(main())
