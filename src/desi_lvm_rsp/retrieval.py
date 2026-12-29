"""Milestone 3 pilot retrieval: bounded, validated HTTP range reads of DESI DR1 FITS files.

Approved scope (user, 2026-11-14): the 100-star pilot manifest; coadd, RVMOD and SPMOD rows of
those stars; the three whole files of HEALPix main/backup/26161 for validation; a cumulative
transfer cap of 1.6 GB that includes FITS headers, TARGETID lookups, retries and validation
files.

Byte accounting convention: before every request the *requested* body length plus a fixed
per-request allowance for HTTP protocol overhead is reserved against the cap, and the
reservation is kept whether or not the request succeeds (a retry reserves again).  A request
that would take the reserved total above the cap is never sent (``CapExceeded``).  Actually
received body bytes are recorded separately.

Range responses are accepted only as HTTP 206 with a Content-Range equal to the request (or
ending exactly at the file's last byte); bodies are read with a bound.  This is the validated
logic of ``reports/evidence/probes/remote_fits_headers.py`` (review M1 R2), moved here.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
import urllib.error
import urllib.request

import numpy as np

BLOCK = 2880
HTTP_OVERHEAD_ALLOWANCE = 1024          # bytes reserved per request for status line + headers
USER_AGENT = "desi-pilot-retriever/1.0"
_CR = re.compile(r"bytes\s+(\d+)-(\d+)/(\d+|\*)")


class RangeError(RuntimeError):
    """The server response does not honour the requested byte range."""


class CapExceeded(RuntimeError):
    """The next request would exceed the approved cumulative transfer cap."""


class Budget:
    """Thread-safe cumulative transfer cap: requested body bytes + a fixed per-attempt allowance.

    The allowance is an assumption about HTTP overhead, not a measured or enforced bound on
    headers, redirects or error bodies (review RET-R3); actual wire bytes are not counted."""

    def __init__(self, cap_bytes, allowance=HTTP_OVERHEAD_ALLOWANCE):
        self.cap = int(cap_bytes)
        self.allowance = int(allowance)
        self.reserved = 0
        self.received = 0
        self.requests = 0
        self._lock = threading.Lock()

    def reserve(self, nbytes):
        need = int(nbytes) + self.allowance
        with self._lock:
            if self.reserved + need > self.cap:
                raise CapExceeded(f"request of {nbytes} B would take reserved {self.reserved} B "
                                  f"above the cap {self.cap} B")
            self.reserved += need
            self.requests += 1

    def add_received(self, nbytes):
        with self._lock:
            self.received += int(nbytes)


class Fetcher:
    """Validated range / whole-file fetches against a Budget, with retries and a JSONL log."""

    def __init__(self, base, budget, log_path=None, opener=None, retries=3, timeout=60, sleep=time.sleep):
        self.base = base.rstrip("/") + "/"
        self.budget = budget
        self.opener = opener or urllib.request.urlopen
        self.retries = retries
        self.timeout = timeout
        self.sleep = sleep
        self._log = open(log_path, "a") if log_path else None
        self._lock = threading.Lock()

    def close(self):
        if self._log:
            self._log.close()

    def _record(self, **kw):
        if self._log:
            with self._lock:
                self._log.write(json.dumps(kw) + "\n")
                self._log.flush()

    def _attempts(self, fn, what):
        last = None
        for k in range(self.retries + 1):
            try:
                return fn(k)
            except CapExceeded:
                raise
            except (RangeError, urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                if isinstance(e, urllib.error.HTTPError) and e.code in (404, 416):
                    raise
                last = e
                self._record(event="retry", what=what, attempt=k, error=repr(e))
                self.sleep(min(2 ** k, 10))
        raise last

    def range(self, rel, a, b):
        """Bytes [a, b] (inclusive) of base/rel."""
        if b < a:
            raise ValueError("empty range")
        url = self.base + rel
        want = b - a + 1

        def once(k):
            self.budget.reserve(want)
            req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}", "User-Agent": USER_AGENT})
            t0 = time.time()
            resp = self.opener(req, timeout=self.timeout)
            try:
                status = getattr(resp, "status", None) or resp.getcode()
                if status != 206:
                    raise RangeError(f"HTTP {status} (expected 206 Partial Content); range ignored")
                cr = resp.headers.get("Content-Range", "")
                m = _CR.fullmatch(cr.strip())
                if not m:
                    raise RangeError(f"missing/invalid Content-Range: {cr!r}")
                s, e = int(m.group(1)), int(m.group(2))
                total = None if m.group(3) == "*" else int(m.group(3))
                if s != a or e > b or e < s:
                    raise RangeError(f"Content-Range {cr!r} does not match requested {a}-{b}")
                if total is not None and e >= total:
                    raise RangeError(f"Content-Range {cr!r} ends beyond declared total size")
                if e < b and (total is None or e != total - 1):
                    raise RangeError(f"short non-terminal range {cr!r} for requested {a}-{b}")
                data = resp.read(want + 1)
                self.budget.add_received(len(data))
                if len(data) > want or len(data) != e - s + 1:
                    raise RangeError(f"body length {len(data)} inconsistent with Content-Range {cr!r}")
            finally:
                resp.close()
            self._record(event="range", rel=rel, a=a, b=b, n=len(data), total=total, attempt=k,
                         sha256=hashlib.sha256(data).hexdigest(), sec=round(time.time() - t0, 3))
            return data
        return self._attempts(once, f"{rel}:{a}-{b}")

    def head_size(self, rel):
        url = self.base + rel

        def once(k):
            self.budget.reserve(0)
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
            with self.opener(req, timeout=self.timeout) as r:
                n = int(r.headers.get("Content-Length", -1))
            self._record(event="head", rel=rel, size=n, attempt=k)
            return n
        return self._attempts(once, f"HEAD {rel}")

    def whole(self, rel, dest, expected_size):
        """Stream base/rel to dest (reserving expected_size); return (n, sha256)."""
        url = self.base + rel

        def once(k):
            self.budget.reserve(expected_size)
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            h, n = hashlib.sha256(), 0
            with self.opener(req, timeout=self.timeout) as r, open(dest, "wb") as f:
                status = getattr(r, "status", None) or r.getcode()
                if status != 200:
                    raise RangeError(f"HTTP {status} for whole-file GET")
                while True:
                    chunk = r.read(min(1 << 20, expected_size + 1 - n))
                    if not chunk:
                        break
                    n += len(chunk)
                    self.budget.add_received(len(chunk))
                    if n > expected_size:
                        raise RangeError(f"body exceeds expected size {expected_size}")
                    h.update(chunk)
                    f.write(chunk)
            if n != expected_size:
                raise RangeError(f"received {n} B, expected {expected_size} B")
            self._record(event="whole", rel=rel, n=n, sha256=h.hexdigest(), attempt=k)
            return n, h.hexdigest()
        return self._attempts(once, f"GET {rel}")


# ----------------------------------------------------------------------------- FITS layout
def parse_header(raw):
    """Parse FITS header cards from raw bytes; return (dict of key->value str, ncards, end_found)."""
    kv, cards = {}, []
    for i in range(0, len(raw) - len(raw) % 80, 80):
        c = raw[i:i + 80].decode("ascii", "replace")
        cards.append(c)
        key = c[:8].strip()
        if key == "END":
            return kv, cards, True
        if c[8:10] == "= ":
            v = c[10:]
            if v.lstrip().startswith("'"):
                s = v.lstrip()[1:]
                j = s.find("'")
                while j >= 0 and s[j + 1:j + 2] == "'":       # escaped quote
                    j = s.find("'", j + 2)
                val = (s[:j] if j >= 0 else s).rstrip().replace("''", "'")
            else:
                val = v.split("/")[0].strip()
            kv.setdefault(key, val)
    return kv, cards, False


def data_size(kv):
    nax = int(kv.get("NAXIS", 0))
    if nax == 0:
        return 0
    n = abs(int(kv["BITPIX"])) // 8
    for i in range(1, nax + 1):
        n *= int(kv[f"NAXIS{i}"])
    return int(kv.get("GCOUNT", 1)) * (n + int(kv.get("PCOUNT", 0)))


def walk_layout(fetch, rel, file_size, blocks_per_request=4, max_hdus=64):
    """Read every HDU header of base/rel by ranges; return list of HDU dicts
    {index, extname, header_offset, data_offset, data_size, kv, cards}."""
    hdus, off = [], 0
    while off < file_size and len(hdus) < max_hdus:
        raw, start = b"", off
        while True:
            b = min(off + BLOCK * blocks_per_request, file_size) - 1
            chunk = fetch.range(rel, off, b)
            raw += chunk
            off += len(chunk)
            kv, cards, end = parse_header(raw)
            if end:
                break
            if off >= file_size:
                raise ValueError(f"{rel}: header at {start} has no END card")
        hlen = int(math.ceil((len(cards) * 80) / BLOCK) * BLOCK)
        dsz = data_size(kv)
        hdus.append({"index": len(hdus), "extname": kv.get("EXTNAME", "PRIMARY" if not hdus else ""),
                     "header_offset": start, "data_offset": start + hlen, "data_size": dsz,
                     "kv": kv, "cards": [c.rstrip() for c in cards]})
        off = start + hlen + int(math.ceil(dsz / BLOCK) * BLOCK)
    if off != file_size:
        raise ValueError(f"{rel}: HDU walk ends at {off}, file size {file_size}")
    return hdus


def by_name(hdus):
    out = {}
    for h in hdus:
        if h["extname"]:
            if h["extname"] in out:
                raise ValueError(f"duplicate EXTNAME {h['extname']}")
            out[h["extname"]] = h
    return out


def row_span(h, row):
    """(offset, nbytes) of row ``row`` along the last axis of an image or of a binary table."""
    kv = h["kv"]
    nax = int(kv["NAXIS"])
    nrows = int(kv[f"NAXIS{nax}"])
    if not 0 <= row < nrows:
        raise IndexError(f"row {row} outside 0..{nrows - 1}")
    per = h["data_size"] // nrows if kv.get("XTENSION", "").strip() != "BINTABLE" else int(kv["NAXIS1"])
    return h["data_offset"] + row * per, per


def bintable_column_offset(kv, name):
    """Byte offset, TFORM of column ``name`` within a binary-table row."""
    sizes = {"L": 1, "X": None, "B": 1, "I": 2, "J": 4, "K": 8, "A": 1, "E": 4, "D": 8, "C": 8, "M": 16}
    off = 0
    for i in range(1, int(kv["TFIELDS"]) + 1):
        tf = kv[f"TFORM{i}"].strip()
        m = re.fullmatch(r"(\d*)([LXBIJKAEDCMPQ])(.*)", tf)
        rep, code = int(m.group(1) or 1), m.group(2)
        if kv[f"TTYPE{i}"].strip() == name:
            return off, tf
        if code in "PQ" or sizes[code] is None:
            raise ValueError(f"unsupported TFORM {tf}")
        off += rep * sizes[code]
    raise KeyError(name)


def targetids(table_bytes, kv):
    """TARGETID column (big-endian int64, TFORM 'K') of a whole binary table."""
    off, tf = bintable_column_offset(kv, "TARGETID")
    if tf not in ("K", "1K"):
        raise ValueError(f"TARGETID TFORM {tf}")
    w, n = int(kv["NAXIS1"]), int(kv["NAXIS2"])
    if len(table_bytes) != w * n:
        raise ValueError("table byte length mismatch")
    a = np.frombuffer(table_bytes, np.uint8).reshape(n, w)[:, off:off + 8]
    return a.copy().view(">i8").ravel().astype(np.int64)


def image_dtype(kv):
    return {8: ">u1", 16: ">i2", 32: ">i4", 64: ">i8", -32: ">f4", -64: ">f8"}[int(kv["BITPIX"])]
