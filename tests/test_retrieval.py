"""Pilot retrieval: range validation, transfer cap, FITS layout from ranges (no network)."""
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
for d in ("src", "scripts"):
    sys.path.insert(0, str(ROOT / d))
from desi_lvm_rsp import retrieval as rt      # noqa: E402


class Resp:
    def __init__(self, body, status, headers):
        self._b, self.status, self.headers = io.BytesIO(body), status, headers

    def getcode(self):
        return self.status

    def read(self, n=-1):
        return self._b.read(n)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


def server(files, bad=None):
    calls = []

    def opener(req, timeout=None):
        rel = req.full_url.split("/base/", 1)[1]
        data = files[rel]
        calls.append((req.get_method(), rel, req.headers.get("Range")))
        if req.get_method() == "HEAD":
            return Resp(b"", 200, {"Content-Length": str(len(data))})
        r = req.headers.get("Range")
        if r is None:
            return Resp(data, 200, {"Content-Length": str(len(data))})
        a, b = map(int, r.split("=")[1].split("-"))
        b = min(b, len(data) - 1)
        if bad == "ignore_range":
            return Resp(data, 200, {})
        if bad == "shift":
            a += 1
        return Resp(data[a:b + 1], 206, {"Content-Range": f"bytes {a}-{b}/{len(data)}"})
    opener.calls = calls
    return opener


def coadd_like(tids=(11, 22, 33), npix=(50, 40, 60), seed=0):
    rng = np.random.default_rng(seed)
    n = len(tids)
    hl = [fits.PrimaryHDU()]
    fm = fits.BinTableHDU.from_columns([fits.Column("TARGETID", "K", array=np.array(tids)),
                                        fits.Column("X", "E", array=rng.normal(size=n)),
                                        fits.Column("NAME", "8A", array=np.array(["a"] * n))], name="FIBERMAP")
    hl.append(fm)
    for arm, m in zip("BRZ", npix):
        hl.append(fits.ImageHDU(np.linspace(3600, 4000, m), name=f"{arm}_WAVELENGTH"))
        hl.append(fits.ImageHDU(rng.normal(size=(n, m)).astype(">f4"), name=f"{arm}_FLUX"))
        hl.append(fits.ImageHDU(rng.uniform(size=(n, m)).astype(">f4"), name=f"{arm}_IVAR"))
        hl.append(fits.ImageHDU(rng.integers(0, 4, size=(n, m)).astype(">i4"), name=f"{arm}_MASK"))
        hl.append(fits.ImageHDU(rng.normal(size=(n, 11, m)).astype(">f4"), name=f"{arm}_RESOLUTION"))
    bio = io.BytesIO()
    fits.HDUList(hl).writeto(bio)
    return bio.getvalue()


def test_budget_refuses_before_exceeding_cap():
    b = rt.Budget(5000, allowance=100)
    b.reserve(2000); b.reserve(2700)                      # 4900 reserved
    with pytest.raises(rt.CapExceeded):
        b.reserve(1)                                      # 4900 + 101 > 5000
    assert b.reserved == 4900 and b.requests == 2


def test_retries_reserve_again_and_cap_stops():
    data = coadd_like()
    op = server({"f.fits": data}, bad="shift")            # every response invalid
    f = rt.Fetcher("http://x/base", rt.Budget(10_000, allowance=0), opener=op, retries=2, sleep=lambda s: None)
    with pytest.raises(rt.RangeError):
        f.range("f.fits", 0, 999)
    assert f.budget.reserved == 3000 and len(op.calls) == 3   # 3 attempts, each reserved
    f2 = rt.Fetcher("http://x/base", rt.Budget(2500, allowance=0), opener=op, retries=5, sleep=lambda s: None)
    with pytest.raises(rt.CapExceeded):
        f2.range("f.fits", 0, 999)
    assert f2.budget.reserved == 2000                     # third attempt never sent


def test_range_rejects_ignored_range():
    op = server({"f.fits": coadd_like()}, bad="ignore_range")
    f = rt.Fetcher("http://x/base", rt.Budget(10 ** 9), opener=op, retries=0, sleep=lambda s: None)
    with pytest.raises(rt.RangeError):
        f.range("f.fits", 0, 99)


def test_walk_layout_matches_astropy_and_rows_are_exact():
    data = coadd_like()
    f = rt.Fetcher("http://x/base", rt.Budget(10 ** 9), opener=server({"f.fits": data}))
    hdus = rt.walk_layout(f, "f.fits", len(data))
    with fits.open(io.BytesIO(data)) as hl:
        assert len(hdus) == len(hl)
        for h, ref in zip(hdus, hl):
            info = ref.fileinfo()
            assert h["header_offset"] == info["hdrLoc"] and h["data_offset"] == info["datLoc"]
            assert h["data_size"] == info["datSpan"] or h["data_size"] <= info["datSpan"]
        names = rt.by_name(hdus)
        tab = f.range("f.fits", names["FIBERMAP"]["data_offset"],
                      names["FIBERMAP"]["data_offset"] + names["FIBERMAP"]["data_size"] - 1)
        assert rt.targetids(tab, names["FIBERMAP"]["kv"]).tolist() == [11, 22, 33]
        for part in ("FLUX", "IVAR", "MASK", "RESOLUTION"):
            h = names[f"R_{part}"]
            a, n = rt.row_span(h, 1)
            arr = np.frombuffer(f.range("f.fits", a, a + n - 1), rt.image_dtype(h["kv"]))
            assert np.array_equal(arr, np.asarray(hl[f"R_{part}"].data[1]).ravel())
        with pytest.raises(IndexError):
            rt.row_span(names["R_FLUX"], 3)


def test_whole_file_size_and_hash():
    import hashlib
    data = coadd_like()
    f = rt.Fetcher("http://x/base", rt.Budget(10 ** 9), opener=server({"f.fits": data}))
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        n, sha = f.whole("f.fits", Path(d) / "f.fits", len(data))
        assert n == len(data) and sha == hashlib.sha256(data).hexdigest()
        with pytest.raises(rt.RangeError):
            rt.Fetcher("http://x/base", rt.Budget(10 ** 9), opener=server({"f.fits": data}),
                       retries=0).whole("f.fits", Path(d) / "g", len(data) - 10)


def test_file_job_finds_row_and_saves_verbatim(tmp_path):
    import retrieve_pilot as rp
    data = coadd_like(tids=(5, 7, 9))
    f = rt.Fetcher("http://x/base", rt.Budget(10 ** 9), opener=server({"a/c.fits": data}))
    sv = rp.Saver(f, tmp_path)
    res, lay = rp.file_job("coadd", "a/c.fits", len(data), [9, 8], sv)
    assert res[9]["matches"] == [2] and res[8]["matches"] == []
    for key, (hidx, a, n) in res[9]["spans"].items():
        seg = tmp_path / "segments" / "a/c.fits" / f"{a}-{a + n - 1}.bin"
        assert seg.read_bytes() == data[a:a + n]
    assert set(res[9]["spans"]) == {f"{arm}_{p}" for arm in "BRZ"
                                    for p in ("WAVELENGTH", "FLUX", "IVAR", "MASK", "RESOLUTION")}


def test_parse_header_quotes():
    card = lambda s: s.ljust(80).encode()
    raw = card("EXTNAME = 'O''BRIEN '           / x") + card("NAXIS   =                    0") + card("END")
    kv, cards, end = rt.parse_header(raw)
    assert end and kv["EXTNAME"] == "O'BRIEN" and kv["NAXIS"] == "0"
