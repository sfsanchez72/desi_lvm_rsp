#!/usr/bin/env python
"""D-53: candidates to refill the bins that lost stars to the D-48 cut (retrieval manifest, catalogue only).

For each kept bin that lost n stars: the next members by SN_B (rank >= 10, 0-based), up to 2n, because some will
fail the H-alpha test in turn.  Same columns and STAR_ID convention (candidate row + 1) as the D-41 manifest.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from desi_lvm_rsp import catalog as cat          # noqa: E402

I = ROOT / "data/interim"


def choose(bin_id, rank, lost, factor=2, first=10):
    """Row indices with first <= rank < first + factor * lost[bin]."""
    n = np.array([lost.get(int(b), 0) for b in bin_id])
    return np.flatnonzero((rank >= first) & (rank < first + factor * n))


def main():
    full, _ = cat.read_manifest(I / "desi_dr1_bins_d41_top10_SN_B.parquet")
    cut, _ = cat.read_manifest(I / "desi_dr1_bins_d41_top10_SN_B_d48.parquet")
    asg, ap = cat.read_manifest(I / "desi_dr1_bins_d41.parquet")
    cand, cp = cat.read_manifest(I / "desi_dr1_quality_selected_d41.parquet")
    if not np.array_equal(np.asarray(asg["MWSALL_ROW"]), np.asarray(cand["MWSALL_ROW"])):
        raise SystemExit("bin assignment and candidates are not row-aligned")
    gone = ~np.isin(np.asarray(full["STAR_ID"]), np.asarray(cut["STAR_ID"])) & np.asarray(full["BIN_KEPT"], bool)
    b, n = np.unique(np.asarray(full["BIN_ID"])[gone], return_counts=True)
    lost = dict(zip(b.tolist(), n.tolist()))
    kept = np.asarray(asg["BIN_KEPT"], bool)
    bid = np.where(kept, np.asarray(asg["BIN_ID"], np.int64), -999)
    sel = choose(bid, np.asarray(asg["BIN_RANK_SN_B"]), lost)
    rel = cat.spectra_relpaths(*(np.asarray(cand[k])[sel] for k in ("SURVEY", "PROGRAM", "HEALPIX")))
    ext = np.asarray(asg["IN_EXT1000"], bool)[sel]
    out = {}
    for k in full:                                              # same columns, same order
        if k == "STAR_ID":
            out[k] = sel + 1
        elif k.endswith("_RELPATH"):
            out[k] = np.array(rel[k.split("_")[0].lower()])
        elif k == "IN_PILOT":
            out[k] = ext
        elif k == "BIN_KOPT_RANK_SN":
            out[k] = np.full(sel.size, -1, np.asarray(full[k]).dtype)
        else:
            out[k] = np.asarray((asg if k in asg else cand)[k])[sel]
        out[k] = np.asarray(out[k]).astype(np.asarray(full[k]).dtype) if np.asarray(full[k]).dtype.kind in "iufb" else out[k]
    dig = cat.manifest_digest(out)
    cat.write_manifest(out, {"sample_type": "D-53 refill candidates (retrieval manifest)", "assign_digest": cat.manifest_digest(asg),
                             "manifest_sha256_content": dig}, I / "desi_dr1_bins_d53_refill.parquet")
    chosen = np.unique(bid[sel], return_counts=True)
    print(json.dumps({"bins_touched": len(lost), "stars_lost": int(n.sum()), "candidates": int(sel.size), "already_local": int(ext.sum()),
                      "refillable_if_all_pass": int(sum(min(lost[int(x)], int(c)) for x, c in zip(*chosen))),
                      "estimated_GB": round(1.9 * (sel.size - ext.sum()) / 1000, 2), "digest": dig}, indent=1))


if __name__ == "__main__":
    main()
