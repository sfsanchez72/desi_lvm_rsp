"""Milestone 2: approved D-01 S/N criterion applied to the stage-1 candidate manifest.

D-01 (approved by the user 2026-11-14)::

    finite(SN_B, SN_R, SN_Z) & (max(SN_B, SN_R, SN_Z) > max_threshold)
                             & (min(SN_B, SN_R, SN_Z) >= min_threshold)

with ``max_threshold = 50`` (strict) and ``min_threshold = 5`` (inclusive) by default, both
configurable (``config/project.yaml: selection.sn_criterion``).

The criterion is applied as a pure row filter on the parent manifest (the stage-1 S/N superset),
never by re-reading the catalogue.  That is exact only when every catalogue row satisfying the
criterion is in the parent: the parent keeps rows with ``any finite arm <op> parent_threshold``;
a passing row has a finite arm ``> max_threshold``, so containment holds whenever
``max_threshold >= parent_threshold`` (for either parent comparison ``>`` or ``>=``).
``check_parent_contains`` enforces this and refuses partial (pilot) parents unless allowed.

Output: the **S/N-selected intermediate sample**.  All parent columns are carried unchanged,
in parent (catalogue) order; derived ``SN_MAX_BRZ``/``SN_MIN_BRZ`` and recorded-only
``{RVS,SP}_COORD4D_USABLE`` are added.  No quality, duplicate, parameter-source, grid-edge or
coverage decision is applied (D-02..D-05, D-23..D-25 open).
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass

import numpy as np

from . import catalog as cat
from . import coverage as cov

ARMS = ("SN_B", "SN_R", "SN_Z")
SAMPLE_TYPE = ("S/N-selected intermediate sample (D-01 approved); no quality, duplicate, "
               "parameter-source, grid-edge or coverage-subsampling cut applied")


@dataclass(frozen=True)
class SNCriterion:
    max_threshold: float = 50.0      # max over arms strictly greater than this
    min_threshold: float = 5.0       # min over arms greater than or equal to this

    def expression(self):
        return (f"finite(SN_B,SN_R,SN_Z) & max(SN_B,SN_R,SN_Z) > {self.max_threshold:g} "
                f"& min(SN_B,SN_R,SN_Z) >= {self.min_threshold:g}")

    @classmethod
    def from_config(cls, conf_selection):
        c = conf_selection.get("sn_criterion")
        if not c:
            raise KeyError("config selection.sn_criterion missing")
        if list(c.get("arms", ARMS)) != list(ARMS):
            raise ValueError(f"sn_criterion.arms must be {list(ARMS)}")
        return cls(max_threshold=float(c["max_threshold"]), min_threshold=float(c["min_threshold"]))


def sn_extrema(sn_b, sn_r, sn_z):
    """(finite_all, max, min) over the three arms; max/min are NaN unless all three finite."""
    a = np.column_stack([np.asarray(x, float) for x in (sn_b, sn_r, sn_z)])
    fin = np.all(np.isfinite(a), axis=1)
    with np.errstate(invalid="ignore"):
        mx = np.where(fin, np.max(np.where(fin[:, None], a, 0), axis=1), np.nan)
        mn = np.where(fin, np.min(np.where(fin[:, None], a, 0), axis=1), np.nan)
    return fin, mx, mn


def sn_criterion_pass(sn_b, sn_r, sn_z, crit: SNCriterion):
    """Boolean D-01 pass per row.  Any non-finite arm (NaN, +inf, -inf) fails."""
    fin, mx, mn = sn_extrema(sn_b, sn_r, sn_z)
    with np.errstate(invalid="ignore"):
        return fin & (mx > crit.max_threshold) & (mn >= crit.min_threshold)


def check_parent_contains(parent_prov, crit: SNCriterion, allow_partial=False):
    """Raise unless filtering the parent is equivalent to applying ``crit`` to the catalogue."""
    for k in ("sn_threshold", "sn_comparison", "sn_definitions", "rows_scanned"):
        if k not in parent_prov:
            raise ValueError(f"parent manifest provenance lacks '{k}'")
    if parent_prov["sn_comparison"] not in cat.COMPARISONS:
        raise ValueError(f"unknown parent sn_comparison {parent_prov['sn_comparison']!r}")
    missing = [a for a in ARMS if a not in parent_prov["sn_definitions"]]
    if missing:
        raise ValueError(f"parent superset does not include single-arm definitions {missing}")
    if not crit.max_threshold >= float(parent_prov["sn_threshold"]):
        raise ValueError(f"max_threshold {crit.max_threshold} < parent superset threshold "
                         f"{parent_prov['sn_threshold']}: rows may be missing; rescan required")
    if parent_prov.get("max_rows") is not None and not allow_partial:
        raise ValueError("parent manifest is a partial (pilot) scan; pass allow_partial=True")


def apply(man, parent_prov, crit: SNCriterion, parent_path=None, allow_partial=False):
    """Return (child manifest, child provenance, pass mask over parent rows)."""
    check_parent_contains(parent_prov, crit, allow_partial)
    digest = cat.manifest_digest(man)
    rec = parent_prov.get("manifest_sha256_content")
    if rec is not None and rec != digest:
        raise ValueError(f"parent content digest {digest} != recorded {rec}")
    ok = sn_criterion_pass(man["SN_B"], man["SN_R"], man["SN_Z"], crit)
    idx = np.nonzero(ok)[0]
    child = {k: np.asarray(v)[idx] for k, v in man.items()}
    _, mx, mn = sn_extrema(child["SN_B"], child["SN_R"], child["SN_Z"])
    child["SN_MAX_BRZ"] = mx.astype(np.float32)        # exact: max/min of float32 values
    child["SN_MIN_BRZ"] = mn.astype(np.float32)
    for src in ("RVS", "SP"):                           # recorded only (M2-R2), never applied
        child[f"{src}_COORD4D_USABLE"] = cov.usable_4d(child, src)
    prov = {"sample_type": SAMPLE_TYPE,
            "decision": "D-01 approved by user 2026-11-14 (docs/DECISIONS.md)",
            "sn_criterion": {**asdict(crit), "expression": crit.expression(), "arms": list(ARMS)},
            "applied_to": "parent manifest rows (no catalogue re-read); containment checked",
            "n_parent_rows": int(len(ok)), "n_selected_rows": int(idx.size),
            "parent_manifest_path": None if parent_path is None else os.path.abspath(parent_path),
            "parent_manifest_file_sha256": None if parent_path is None else cat.sha256_file(parent_path),
            "parent_manifest_content_digest": digest,
            "parent_provenance": parent_prov,
            "not_applied": ["D-02 quality flags", "D-03 duplicates", "D-04 parameter source",
                            "D-05 grid edges", "D-23/D-24 SP sentinel/grids", "D-25 coverage subsampling"]}
    prov["manifest_sha256_content"] = cat.manifest_digest(child)
    return child, prov, ok
