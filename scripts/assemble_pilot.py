#!/usr/bin/env python
"""Validate the pilot retrieval and assemble per-star arrays (no processing, no policy).

Run with ``python -I`` (reads downloaded, untrusted files).  Checks:
  1. whole validation files: sha256 against the official checksum lists (when retrieved);
  2. every range segment of the three validation files equals the whole file at that offset;
     decoded rows equal astropy's reading of the whole file;
  3. every pilot TARGETID is found exactly once in its coadd and RVMOD file (and SPMOD where
     present); FIBERMAP row bytes of the model products equal the coadd FIBERMAP row;
     FIBERMAP TARGET_RA/DEC equal the manifest;
  4. model rows are aligned to the same TARGETID as the observed row.
Writes data/interim/pilot_spectra/<PILOT_ID>.npz (raw decoded arrays only, native units) and
a JSON validation report.  For the ~1000-star extension: --id-column EXT_ID --prefix ext --width 4
--skip-in-pilot (checks 1-2 are skipped automatically when no whole files were retrieved).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from desi_lvm_rsp import catalog as cat          # noqa: E402
from desi_lvm_rsp import retrieval as rt         # noqa: E402

ARMS = "BRZ"


def load_layout(raw, rel):
    return json.loads((raw / "layout" / (rel + ".json")).read_text())["hdus"]


def seg(raw, rel, a, n):
    return (raw / "segments" / rel / f"{a}-{a + n - 1}.bin").read_bytes()


def decode_image(b, kv, shape=None):
    arr = np.frombuffer(b, rt.image_dtype(kv))
    bz, bs = float(kv.get("BZERO", 0) or 0), float(kv.get("BSCALE", 1) or 1)
    if int(kv["BITPIX"]) > 0:
        if bs != 1:
            raise ValueError("scaled integer image")
        arr = (arr.astype(np.int64) + int(bz)) if bz else arr.astype(np.int64)
    else:
        arr = arr.astype(np.float64) * bs + bz if (bz or bs != 1) else arr.astype(arr.dtype.newbyteorder("="))
    return arr if shape is None else arr.reshape(shape)


def decode_model_row(b, kv):
    """Binary-table row of SPMOD MODEL (n vector float64 columns) or RVMOD image row."""
    if kv.get("XTENSION", "").strip() == "BINTABLE":
        out, off = {}, 0
        for i in range(1, int(kv["TFIELDS"]) + 1):
            tf = kv[f"TFORM{i}"].strip()
            if not tf.endswith("D"):
                raise ValueError(f"unexpected TFORM {tf}")
            n = int(tf[:-1] or 1)
            out[kv[f"TTYPE{i}"].strip()] = np.frombuffer(b[off:off + 8 * n], ">f8").astype(float)
            off += 8 * n
        if off != len(b):
            raise ValueError("row length mismatch")
        return out
    return {"model": decode_image(b, kv)}


def fibermap_row(raw, rel, idx_hdu, row):
    h = idx_hdu
    tab = seg(raw, rel, h["data_offset"], h["data_size"])
    w = int(h["kv"]["NAXIS1"])
    return tab[row * w:(row + 1) * w], h


def col(rowbytes, kv, name, dtype):
    off, tf = rt.bintable_column_offset(kv, name)
    return np.frombuffer(rowbytes[off:off + np.dtype(dtype).itemsize], dtype)[0]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=str(ROOT / "data/raw/pilot"))
    ap.add_argument("--manifest", default=str(ROOT / "data/interim/desi_dr1_pilot_proposed.parquet"))
    ap.add_argument("--out", default=str(ROOT / "data/interim/pilot_spectra"))
    ap.add_argument("--report", default=str(ROOT / "reports/04_pilot_retrieval/04_validation.json"))
    ap.add_argument("--id-column", default="PILOT_ID")
    ap.add_argument("--prefix", default="pilot")
    ap.add_argument("--width", type=int, default=3)
    ap.add_argument("--skip-in-pilot", action="store_true")
    a = ap.parse_args(argv)
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man, _ = cat.read_manifest(a.manifest)
    summ = json.loads((raw / "retrieval_summary.json").read_text())
    rows = json.loads((raw / "rows.json").read_text())
    rep = {"checksums": {}, "range_vs_whole": {}, "association": {}, "problems": []}

    # 1. official checksums
    for kind, w in summ["whole_files"].items():
        lst = summ["checksum_lists"].get(kind, {})
        name = Path(w["rel"]).name
        ent = {"file": w["rel"], "sha256_local": w["sha256"], "list": lst.get("rel"), "official": None}
        if "error" not in lst and lst:
            for line in (raw / "whole" / Path(lst["rel"]).name).read_text().splitlines():
                p = line.split()
                if len(p) == 2 and p[1].lstrip("*") == name:
                    ent["official"] = p[0]
        h = hashlib.sha256((raw / "whole" / name).read_bytes()).hexdigest()
        ent["sha256_recomputed"] = h
        ent["status"] = ("MATCH" if ent["official"] == h == w["sha256"] else
                         "NO_OFFICIAL_CHECKSUM" if ent["official"] is None else "MISMATCH")
        rep["checksums"][kind] = ent
        if ent["status"] != "MATCH":
            rep["problems"].append(f"checksum {kind}: {ent['status']}")

    # 2. range segments vs whole files
    from astropy.io import fits
    for kind, w in summ["whole_files"].items():
        rel = w["rel"]
        whole = (raw / "whole" / Path(rel).name).read_bytes()
        segdir = raw / "segments" / rel
        n_seg, n_bad, nbytes = 0, 0, 0
        for p in sorted(segdir.glob("*.bin")):
            s0, s1 = map(int, p.stem.split("-"))
            b = p.read_bytes()
            n_seg += 1; nbytes += len(b)
            n_bad += b != whole[s0:s1 + 1]
        dec = {}
        with fits.open(raw / "whole" / Path(rel).name, memmap=False) as hl:
            for tid, prod in rows.items():
                info = prod.get(kind)
                if not info or info["rel"] != rel or len(info["matches"]) != 1:
                    continue
                r = info["matches"][0]
                for key, (hidx, s0, n) in info["spans"].items():
                    kv = load_layout(raw, rel)[hidx]["kv"]
                    b = seg(raw, rel, s0, n)
                    ref = hl[hidx].data
                    if key.endswith("WAVELENGTH"):
                        ok = np.array_equal(decode_image(b, kv), np.asarray(ref, float), equal_nan=True)
                    elif kv.get("XTENSION", "").strip() == "BINTABLE":
                        d = decode_model_row(b, kv)
                        ok = all(np.array_equal(d[c], np.asarray(ref[c][r], float), equal_nan=True) for c in d)
                    else:
                        shape = np.asarray(ref[r]).shape
                        rr = np.asarray(ref[r])
                        ok = np.array_equal(decode_image(b, kv, shape), rr, equal_nan=rr.dtype.kind == "f")
                    dec[key] = bool(ok)
                    if not ok:
                        rep["problems"].append(f"decoded {kind} {key} differs from astropy")
                hidx = info["id_hdu"]
                ok = int(hl[hidx].data["TARGETID"][r]) == int(tid)
                dec["TARGETID"] = bool(ok)
        rep["range_vs_whole"][kind] = {"segments": n_seg, "bytes": nbytes, "byte_mismatches": int(n_bad),
                                       "decoded_equal_astropy": dec}
        if n_bad or n_seg == 0:
            rep["problems"].append(f"range segments vs whole {kind}: {n_bad}/{n_seg} differ")

    # 3-4. association and assembly
    pid = np.asarray(man[a.id_column])
    skip = np.asarray(man["IN_PILOT"], bool) if a.skip_in_pilot else np.zeros(pid.size, bool)
    rep["n_skipped_in_pilot"] = int(skip.sum())
    for i in range(pid.size):
        if skip[i]:
            continue
        tid = str(int(man["TARGETID"][i]))
        prod = rows.get(tid, {})
        ent = {}
        arrays = {"TARGETID": np.int64(tid), a.id_column: np.int64(pid[i])}
        fm = {}
        for kind in ("coadd", "rvmod", "spmod"):
            info = prod.get(kind)
            if info is None:
                ent[kind] = "NOT_RETRIEVED"
                continue
            m = info["matches"]
            ent[kind] = {"n_matches": len(m), "row": m[0] if len(m) == 1 else None, "file_rows": info["id_rows"]}
            if len(m) != 1:
                continue
            lay = load_layout(raw, info["rel"])
            rb, h = fibermap_row(raw, info["rel"], lay[info["id_hdu"]], m[0])
            fm[kind] = (rb, h)
            for key, (hidx, s0, n) in info["spans"].items():
                kv = lay[hidx]["kv"]
                b = seg(raw, info["rel"], s0, n)
                if key.endswith("RESOLUTION"):
                    arrays[f"{kind}_{key}"] = decode_image(b, kv, (int(kv["NAXIS2"]), int(kv["NAXIS1"])))
                elif key.endswith("WAVELENGTH"):
                    arrays[f"{kind}_{key}"] = decode_image(b, kv)
                elif kind == "spmod" and key.endswith("MODEL"):
                    for c, v in decode_model_row(b, kv).items():
                        arrays[f"{kind}_{key}_{c}"] = v
                else:
                    arrays[f"{kind}_{key}"] = decode_image(b, kv)
        if "coadd" in fm:
            rb, h = fm["coadd"]
            ra, dec = col(rb, h["kv"], "TARGET_RA", ">f8"), col(rb, h["kv"], "TARGET_DEC", ">f8")
            ent["radec_equal_manifest"] = bool(np.isclose(ra, man["TARGET_RA"][i], atol=1e-9, rtol=0) and
                                               np.isclose(dec, man["TARGET_DEC"][i], atol=1e-9, rtol=0))
            for k in ("rvmod", "spmod"):
                if k in fm:
                    rb2, h2 = fm[k]
                    same_layout = h2["kv"].get("NAXIS1") == h["kv"].get("NAXIS1")
                    ent[f"{k}_fibermap_row_bytes_equal_coadd"] = bool(same_layout and rb2 == rb)
                    ent[f"{k}_targetid_equal"] = int(col(rb2, h2["kv"], "TARGETID", ">i8")) == int(tid)
        rep["association"][tid] = ent
        if ent.get("coadd", {}) == "NOT_RETRIEVED" or not isinstance(ent.get("coadd"), dict) \
                or ent["coadd"]["n_matches"] != 1:
            rep["problems"].append(f"{tid}: coadd row not unique/found")
        if not isinstance(ent.get("rvmod"), dict) or ent["rvmod"]["n_matches"] != 1:
            rep["problems"].append(f"{tid}: RVMOD row not unique/found")
        if str(man["REGIME"][i]) == "hot_sp" and (not isinstance(ent.get("spmod"), dict)
                                                  or ent["spmod"]["n_matches"] != 1):
            rep["problems"].append(f"{tid}: hot_sp star without SPMOD row")
        if ent.get("radec_equal_manifest") is False:
            rep["problems"].append(f"{tid}: FIBERMAP RA/DEC differ from manifest")
        for k in ("rvmod", "spmod"):
            if ent.get(f"{k}_targetid_equal") is False:
                rep["problems"].append(f"{tid}: {k} TARGETID differs")
        np.savez(out / f"{a.prefix}_{int(pid[i]):0{a.width}d}.npz", **arrays)
    tot = {k: sum(1 for e in rep["association"].values() if isinstance(e.get(k), dict) and e[k]["n_matches"] == 1)
           for k in ("coadd", "rvmod", "spmod")}
    rep["n_unique_rows_found"] = tot
    rep["fibermap_bytes_equal"] = {k: sum(1 for e in rep["association"].values()
                                         if e.get(f"{k}_fibermap_row_bytes_equal_coadd")) for k in ("rvmod", "spmod")}
    Path(a.report).write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: rep[k] for k in ("checksums", "range_vs_whole", "n_unique_rows_found",
                                          "fibermap_bytes_equal", "problems")}, indent=1, default=str))
    return 1 if rep["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
