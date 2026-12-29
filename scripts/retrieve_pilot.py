#!/usr/bin/env python
"""Retrieve the approved 100-star pilot rows (coadd, RVMOD, SPMOD) by validated HTTP range reads,
plus the three whole files of HEALPix main/backup/26161 and their official checksum lists.

Approved 2026-11-14 for the pilot only.  Cumulative transfer cap 1.6 GB (all requests: FITS
headers, TARGETID lookups, retries, whole files, checksum lists); see desi_lvm_rsp.retrieval.
Also used (user instruction 2026-11-14, "run point 4") for the ~1000-star extension
(reports/08_extension_proposal.md): --expected-digest of that manifest, --skip-in-pilot (stars
already retrieved), --no-validation (whole-file validation was done in the pilot), cap 2.6 GB.
Files absent from --sizes are sized by a HEAD request (counted against the cap).

Writes only under --out (must not exist yet):
  segments/<relpath>/<a>-<b>.bin   every received range body, verbatim
  layout/<relpath>.json            HDU layout derived from the received headers
  whole/<basename>                 the validation files and checksum lists
  rows.json                        per star and product: file row index, byte spans used
  requests.jsonl                   one line per request / retry
  retrieval_summary.json           totals, cap, failures, provenance
Nothing is fetched beyond the manifest; existing inputs are only read.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from desi_lvm_rsp import catalog as cat          # noqa: E402
from desi_lvm_rsp import retrieval as rt         # noqa: E402

BASE = "https://data.desi.lbl.gov/public/dr1"
CAP = 1_600_000_000
EXPECTED_MANIFEST_DIGEST = "cde487253d3611c9c398e1db9b7e89918e238cffef5d94468ebd0aea228b3a82"
VALIDATION = {
    "coadd": "spectro/redux/iron/healpix/main/backup/261/26161/coadd-main-backup-26161.fits",
    "rvmod": "vac/dr1/mws/iron/v1.0/rv_output/240520/healpix/main/backup/261/26161/rvmod_coadd-main-backup-26161.fits",
    "spmod": "vac/dr1/mws/iron/v1.0/sp_output/230211/healpix/main/backup/261/26161/spmod_coadd-main-backup-26161.fits",
}
# candidate official checksum lists (naming as verified for rv_output in M1)
CHECKSUM_LISTS = {
    "coadd": ["spectro/redux/iron/healpix/main/backup/261/26161/redux_iron_healpix_main_backup_261_26161.sha256sum"],
    "rvmod": ["vac/dr1/mws/iron/v1.0/rv_output/240520/healpix/main/backup/261/26161/"
              "dr1_vac_dr1_mws_iron_v1.0_rv_output_240520_healpix_main_backup_261_26161.sha256sum"],
    "spmod": ["vac/dr1/mws/iron/v1.0/sp_output/230211/healpix/main/backup/261/26161/"
              "dr1_vac_dr1_mws_iron_v1.0_sp_output_230211_healpix_main_backup_261_26161.sha256sum"],
}
ARMS = "BRZ"


class Saver:
    def __init__(self, fetch, out):
        self.fetch, self.out = fetch, Path(out)

    def get(self, rel, a, b):
        data = self.fetch.range(rel, a, b)
        p = self.out / "segments" / rel / f"{a}-{a + len(data) - 1}.bin"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return data

    range = get                                       # walk_layout calls .range()


def find_row(saver, rel, h, tid):
    tab = saver.get(rel, h["data_offset"], h["data_offset"] + h["data_size"] - 1)
    ids = rt.targetids(tab, h["kv"])
    hit = [int(i) for i in (ids == tid).nonzero()[0]]
    return hit, int(ids.size)


def file_job(kind, rel, size, tids, saver):
    """All requested rows of one remote file.  Returns {targetid: info} and the layout."""
    if size is None:
        size = saver.fetch.head_size(rel)
        if size <= 0:
            raise ValueError(f"HEAD size {size} for {rel}")
    hdus = rt.walk_layout(saver, rel, size)
    lay = {"rel": rel, "size": size, "hdus": hdus}
    p = saver.out / "layout" / (rel + ".json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(lay))
    names = rt.by_name(hdus)
    if kind == "spmod":
        tabs = [h for h in hdus if h["kv"].get("XTENSION", "").strip() == "BINTABLE"
                and h["kv"].get("TTYPE1", "").strip() == "TARGETID"]
        idh = tabs[0]                                  # first TARGETID table (FIBERMAP-like, HDU 7)
    else:
        idh = names["FIBERMAP"]
    res = {}
    for tid in tids:
        hit, nrows = find_row(saver, rel, idh, tid)
        info = {"kind": kind, "rel": rel, "id_hdu": idh["index"], "id_extname": idh["extname"],
                "id_rows": nrows, "matches": hit, "spans": {}}
        if len(hit) == 1:
            r = hit[0]
            parts = {"coadd": ("WAVELENGTH", "FLUX", "IVAR", "MASK", "RESOLUTION"),
                     "rvmod": ("WAVELENGTH", "MODEL"), "spmod": ("WAVELENGTH", "MODEL")}[kind]
            for arm in ARMS:
                for part in parts:
                    h = names[f"{arm}_{part}"]
                    if part == "WAVELENGTH":
                        a, n = h["data_offset"], h["data_size"]
                    else:
                        a, n = rt.row_span(h, r)
                    saver.get(rel, a, a + n - 1)
                    info["spans"][f"{arm}_{part}"] = [h["index"], a, n]
        res[tid] = info
    return res, lay


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(ROOT / "data/interim/desi_dr1_pilot_proposed.parquet"))
    ap.add_argument("--sizes", default=str(ROOT / "reports/03_pilot/03_pilot_file_sizes.log"))
    ap.add_argument("--out", default=str(ROOT / "data/raw/pilot"))
    ap.add_argument("--cap", type=int, default=CAP)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--prior-reserved", type=int, default=0,
                    help="bytes already reserved by earlier (failed) pilot runs; counted against the cap")
    ap.add_argument("--expected-digest", default=EXPECTED_MANIFEST_DIGEST,
                    help="content digest of the approved manifest")
    ap.add_argument("--skip-in-pilot", action="store_true", help="skip rows with IN_PILOT true")
    ap.add_argument("--no-validation", action="store_true", help="skip the whole-file validation downloads")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty; refusing to mix retrievals")
    out.mkdir(parents=True, exist_ok=True)
    man, prov = cat.read_manifest(a.manifest)
    dig = cat.manifest_digest(man)
    if dig != a.expected_digest or prov.get("manifest_sha256_content") != dig:
        raise SystemExit(f"manifest digest {dig} is not the approved {a.expected_digest}")
    sizes = {}
    for line in open(a.sizes):
        p = line.split()
        if len(p) == 4 and p[1] == "200":
            sizes[p[3]] = int(p[2])
    budget = rt.Budget(a.cap)
    budget.reserved = a.prior_reserved
    fetch = rt.Fetcher(BASE, budget, log_path=out / "requests.jsonl")
    saver = Saver(fetch, out)
    t0 = time.time()
    jobs = {}
    skip = np.asarray(man["IN_PILOT"], bool) if a.skip_in_pilot else np.zeros(len(man["TARGETID"]), bool)
    for i in range(len(man["TARGETID"])):
        if skip[i]:
            continue
        tid = int(man["TARGETID"][i])
        for kind, col in (("coadd", "COADD_RELPATH"), ("rvmod", "RVMOD_RELPATH"), ("spmod", "SPMOD_RELPATH")):
            jobs.setdefault((kind, str(man[col][i])), []).append(tid)
    rows, failures, layouts = {}, [], {}
    stop = None
    try:
        # validation files first (small, and they bound the remaining budget)
        whole, lists = {}, {}
        (out / "whole").mkdir()
        for kind, rel in ({} if a.no_validation else VALIDATION).items():
            n, sha = fetch.whole(rel, out / "whole" / os.path.basename(rel), sizes[rel])
            whole[kind] = {"rel": rel, "bytes": n, "sha256": sha}
        for kind, cands in ({} if a.no_validation else CHECKSUM_LISTS).items():
            for rel in cands:
                try:
                    n = fetch.head_size(rel)
                except Exception as e:                    # noqa: BLE001 - recorded, not fatal
                    lists[kind] = {"rel": rel, "error": repr(e)}
                    continue
                if n < 0 or n > 10_000_000:
                    lists[kind] = {"rel": rel, "error": f"size {n}"}
                    continue
                nn, sha = fetch.whole(rel, out / "whole" / os.path.basename(rel), n)
                lists[kind] = {"rel": rel, "bytes": nn, "sha256": sha}
                break
        with ThreadPoolExecutor(a.workers) as ex:
            fut = {ex.submit(file_job, k, rel, sizes.get(rel), tids, saver): (k, rel) for (k, rel), tids in jobs.items()}
            for f in as_completed(fut):
                k, rel = fut[f]
                try:
                    res, lay = f.result()
                except rt.CapExceeded as e:
                    stop = repr(e)
                    failures.append({"kind": k, "rel": rel, "error": repr(e)})
                    for g in fut:
                        g.cancel()
                    continue
                except Exception as e:                    # noqa: BLE001 - recorded and reported
                    failures.append({"kind": k, "rel": rel, "error": repr(e)})
                    continue
                for tid, info in res.items():
                    rows.setdefault(str(tid), {})[k] = info
                layouts[rel] = len(lay["hdus"])
    finally:
        fetch.close()
    summ = {"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "base": BASE, "cap_bytes": a.cap,
            "reserved_bytes": budget.reserved, "prior_reserved_bytes": a.prior_reserved, "received_body_bytes": budget.received,
            "requests": budget.requests, "http_overhead_allowance_per_request": budget.allowance,
            "wall_s": round(time.time() - t0, 1), "stopped_by_cap": stop, "failures": failures,
            "n_files": len(jobs), "n_files_done": len(layouts), "whole_files": whole, "checksum_lists": lists,
            "manifest": os.path.abspath(a.manifest), "manifest_content_digest": dig,
            "skip_in_pilot": a.skip_in_pilot, "no_validation": a.no_validation, "n_skipped_rows": int(skip.sum()),
            "manifest_file_sha256": cat.sha256_file(a.manifest)}
    (out / "rows.json").write_text(json.dumps(rows, indent=0))
    (out / "retrieval_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: v for k, v in summ.items() if k != "whole_files"}, indent=1))
    print(json.dumps(whole, indent=1))
    return 1 if (failures or stop) else 0


if __name__ == "__main__":
    sys.exit(main())
