#!/usr/bin/env python
"""D-48 option 2 (user 2026-11-18, "Go for option 2 and redo the RSP templates"): remove the H-alpha
emission-line stars from the D-41 stage-1 manifest.

A star is removed if either
  * reference pixel test T2 fails: f(6563) > 1.1 * mean(f(6540), f(6583)) on 1-A averages, or
  * the LVM-DAP flux_elines measurement on observed - paired model gives H-alpha EW <= -1 A with S/N >= 5
(reports/20_emission_lines.md; flags from reports/20_emission_lines/20_emission_lines_flags.parquet).

Nothing else changes: the D-39 bin assignment (BIN_ID, BIN_KEPT, BIN_N = candidate count) is kept as is,
no star is added (no refill), and a kept bin is averaged over its remaining members.  Kept bins left with
no member disappear; removed sparse-bin stars disappear.  Run with python -I.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from desi_lvm_rsp import catalog as cat          # noqa: E402

IN = ROOT / "data/interim/desi_dr1_bins_d41_top10_SN_B.parquet"
IN_DIGEST = "65212d9677daf78f2c6ddfc7f5728a05273c0f75848492d99aeeaa56cb8a5718"
FLAGS = ROOT / "reports/20_emission_lines/20_emission_lines_flags.parquet"
OUT = ROOT / "data/interim/desi_dr1_bins_d41_top10_SN_B_d48.parquet"
REPORT = ROOT / "reports/21_two_stage_d48"


def main():
    man, prov = cat.read_manifest(IN)
    dig = cat.manifest_digest(man)
    if dig != IN_DIGEST:
        raise SystemExit(f"input manifest digest {dig} is not {IN_DIGEST}")
    f = pd.read_parquet(FLAGS, columns=["STAR_ID", "TARGETID", "T2", "B_Ha_strong", "B_Ha_EW", "B_Ha_eEW",
                                        "T2_ratio"])
    sid = np.asarray(man["STAR_ID"], np.int64)
    if not np.array_equal(f["STAR_ID"].to_numpy(np.int64), sid) or \
            not np.array_equal(f["TARGETID"].to_numpy(np.int64), np.asarray(man["TARGETID"], np.int64)):
        raise SystemExit("flag table is not row-aligned with the manifest")
    drop = (f["T2"] | f["B_Ha_strong"]).to_numpy(bool)
    keep = ~drop
    out = {k: np.asarray(v)[keep] for k, v in man.items()}
    kept, bid = np.asarray(man["BIN_KEPT"], bool), np.asarray(man["BIN_ID"], np.int64)
    n_before = pd.Series(kept[kept]).groupby(bid[kept]).size()
    left = pd.Series(keep[kept]).groupby(bid[kept]).sum()
    reg = np.asarray(man["REGIME"]).astype(str)
    summ = {"decision": "D-48 option 2 (user 2026-11-18)",
            "rule": "remove if T2 (f6563 > 1.1 mean(f6540, f6583), 1-A averages) or observed-minus-model "
                    "H-alpha EW <= -1 A with |EW|/eEW >= 5 (LVM-DAP flux_elines_RSS_EW_tab)",
            "input_manifest": str(IN.relative_to(ROOT)), "input_digest": dig,
            "n_in": int(sid.size), "n_removed": int(drop.sum()), "n_out": int(keep.sum()),
            "removed_by": {"T2_only": int((f["T2"] & ~f["B_Ha_strong"]).sum()),
                           "B_only": int((~f["T2"] & f["B_Ha_strong"]).sum()),
                           "both": int((f["T2"] & f["B_Ha_strong"]).sum())},
            "removed_by_regime_kept": {f"{r}/{'kept_bin' if k else 'sparse'}": int((drop & (reg == r) & (kept == k)).sum())
                                       for r in ("cool", "hot_rvs", "hot_sp") for k in (True, False)},
            "kept_bins_in": int(n_before.size),
            "kept_bins_touched": int((left < n_before.loc[left.index]).sum()),
            "kept_bins_emptied": int((left == 0).sum()),
            "kept_bins_remaining_members": {str(int(k)): int(v) for k, v in
                                            left[(left < n_before.loc[left.index]) & (left > 0)].value_counts().sort_index().items()},
            "sparse_inputs_in": int((~kept).sum()), "sparse_inputs_removed": int((drop & ~kept).sum()),
            "refill": "none (only the per-bin top 10 by SN_B were retrieved)"}
    oprov = {**prov, "parent_manifest_sha256_content": dig,
             "d48": {k: summ[k] for k in ("decision", "rule", "n_removed", "refill")},
             "sample_type": prov.get("sample_type", "") + "; D-48 option 2 H-alpha emission-line stars removed"}
    out_dig = cat.manifest_digest(out)
    oprov["manifest_sha256_content"] = out_dig
    cat.write_manifest(out, oprov, OUT)
    summ["output_manifest"] = str(OUT.relative_to(ROOT)); summ["output_digest"] = out_dig
    REPORT.mkdir(parents=True, exist_ok=True)
    rm = f.loc[drop, ["STAR_ID", "TARGETID", "T2", "B_Ha_strong", "T2_ratio", "B_Ha_EW", "B_Ha_eEW"]].copy()
    for c in ("REGIME", "BIN_ID", "BIN_KEPT", "FINAL_TEFF", "FINAL_LOGG", "FINAL_FEH"):
        rm[c] = np.asarray(man[c])[drop]
    rm.to_csv(REPORT / "21_removed_stars.csv", index=False)
    (REPORT / "21_cut_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    sys.exit(main())
