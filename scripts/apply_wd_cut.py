#!/usr/bin/env python
"""D-51: remove the probable white dwarfs (adopted log g > 6) from a stage-1 manifest.

Bin assignment and every other column are unchanged; no star is added.
  python -I scripts/apply_wd_cut.py --input IN.parquet --output OUT.parquet --report DIR
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from desi_lvm_rsp import catalog as cat          # noqa: E402

LOGG_MAX = 6.0


def keep_mask(logg):
    """True for stars kept: finite log g <= 6 (a non-finite gravity is an error, not a cut)."""
    logg = np.asarray(logg, float)
    if not np.isfinite(logg).all():
        raise ValueError("non-finite FINAL_LOGG")
    return logg <= LOGG_MAX


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("input", "output", "report"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args(argv)
    man, prov = cat.read_manifest(a.input)
    dig, keep = cat.manifest_digest(man), keep_mask(man["FINAL_LOGG"])
    reg, kept, bid = (np.asarray(man[k]) for k in ("REGIME", "BIN_KEPT", "BIN_ID"))
    reg, kept = reg.astype(str), kept.astype(bool)
    out = {k: np.asarray(v)[keep] for k, v in man.items()}
    od = cat.manifest_digest(out)
    s = {"decision": "D-51 (user 2026-12-29)", "rule": f"remove FINAL_LOGG > {LOGG_MAX}", "input": str(a.input),
         "input_digest": dig, "output_digest": od, "n_in": int(keep.size), "n_removed": int((~keep).sum()),
         "n_out": int(keep.sum()), "removed_by_regime": {r: int((~keep & (reg == r)).sum()) for r in np.unique(reg)},
         "bins_emptied": int(len(set(bid[kept]) - set(bid[kept & keep]))),
         "single_stars_removed": int((~keep & ~kept).sum())}
    cat.write_manifest(out, {**prov, "parent_manifest_sha256_content": dig, "manifest_sha256_content": od,
                             "d51": s["rule"]}, Path(a.output))
    Path(a.report).mkdir(parents=True, exist_ok=True)
    (Path(a.report) / "wd_cut_summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    sys.exit(main())
