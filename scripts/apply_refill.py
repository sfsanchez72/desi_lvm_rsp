#!/usr/bin/env python
"""D-53: add to the D-48 manifest the next candidates (by SN_B) of the bins that lost stars, if they pass the
same H-alpha test (T2, or EW <= -1 A at >= 5 sigma), up to the number lost.  Bin assignment unchanged.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from desi_lvm_rsp import catalog as cat          # noqa: E402

I = ROOT / "data/interim"
FL = ROOT / "reports/28_corrected_libraries/emission/20_emission_lines.parquet"


def pick(bin_id, rank, ok, lost):
    """Indices of the first lost[bin] passing stars of each bin in rank order."""
    out = []
    for b, n in lost.items():
        k = np.flatnonzero((bin_id == b) & ok)
        out += k[np.argsort(rank[k], kind="stable")][:n].tolist()
    return np.array(sorted(out), int)


def main():
    full, _ = cat.read_manifest(I / "desi_dr1_bins_d41_top10_SN_B.parquet")
    cut, prov = cat.read_manifest(I / "desi_dr1_bins_d41_top10_SN_B_d48.parquet")
    ref, _ = cat.read_manifest(I / "desi_dr1_bins_d53_refill.parquet")
    gone = ~np.isin(full["STAR_ID"], cut["STAR_ID"]) & np.asarray(full["BIN_KEPT"], bool)
    b, n = np.unique(np.asarray(full["BIN_ID"])[gone], return_counts=True)
    lost = dict(zip(b.tolist(), n.tolist()))
    tab = pd.read_parquet(FL).set_index("STAR_ID")
    if not tab.index.is_unique:
        raise SystemExit("repeated STAR_ID in the flag table")
    tid = pd.Series(np.asarray(ref["TARGETID"], np.int64), index=np.asarray(ref["STAR_ID"]))
    # compared as integers before reindex: missing rows would turn the 17-digit identifiers into floats
    if not (tab["TARGETID"].astype("int64").to_numpy() == tid.loc[tab.index].to_numpy()).all():
        raise SystemExit("flag table does not match the refill manifest")
    f = tab.reindex(np.asarray(ref["STAR_ID"]))
    have = f["TARGETID"].notna().to_numpy()
    emi = ((f["T2_emis"] == 1) | ((f["B_Ha_EW"] <= -1) & (f["B_Ha_EW"].abs() / f["B_Ha_eEW"] >= 5))).to_numpy()
    bid, rank = np.asarray(ref["BIN_ID"], np.int64), np.asarray(ref["BIN_RANK_SN_B"])
    sel = pick(bid, rank, have & ~emi, lost)
    opt = pick(bid, rank, ~have | ~emi, lost)                  # if every missing spectrum existed and passed
    miss = sorted(set(opt[~have[opt]].tolist()))
    out = {k: np.concatenate([np.asarray(cut[k]), np.asarray(ref[k])[sel]]) for k in cut}
    dig = cat.manifest_digest(out)
    s = {"decision": "D-53", "lost": int(n.sum()), "candidates": int(have.size), "tested": int(have.sum()),
         "failed_Ha_test": int(emi.sum()), "added": int(sel.size), "bins_refilled": int(len(set(bid[sel]))),
         "missing_spectra_that_could_have_been_used": np.asarray(ref["STAR_ID"])[miss].tolist(),
         "n_out": int(len(out["STAR_ID"])), "digest": dig}
    cat.write_manifest(out, {**prov, "manifest_sha256_content": dig, "d53": {k: s[k] for k in ("lost", "added")}},
                       I / "desi_dr1_bins_d53.parquet")
    (ROOT / "reports/28_corrected_libraries/refill_summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
