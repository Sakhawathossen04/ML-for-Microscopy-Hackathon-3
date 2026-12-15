"""Fetch only pinned members of a public ZIP64 archive using pooled HTTP keep-alive."""
import concurrent.futures
import hashlib
import io
import json
import struct
import threading
import time
import urllib.request
import zipfile
import zlib
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter

B = Path(__file__).resolve().parent
src = json.loads((B / "source.json").read_text())
end = src["archive_bytes"]
url = src["url"]

_tls = threading.local()


def _session() -> requests.Session:
    if not hasattr(_tls, "sess"):
        s = requests.Session()
        s.headers.update({"Accept-Encoding": "identity", "User-Agent": "MicHack3-reliable-sem research"})
        adapter = HTTPAdapter(pool_connections=12, pool_maxsize=12)
        s.mount("https://", adapter)
        s.mount("http://", adapter)
        _tls.sess = s
    return _tls.sess


def part(start, stop):
    expected = stop - start
    for i in range(6):
        try:
            r = _session().get(url, headers={"Range": f"bytes={start}-{stop-1}"}, timeout=(15, 45))
            if r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {start}-{stop-1}/{end}":
                raise IOError(str((r.status_code, r.headers.get("Content-Range"))))
            payload = r.content
            if len(payload) != expected:
                raise IOError(f"incomplete range: {len(payload)} != {expected}")
            return payload
        except Exception as ex:
            print(start, stop, i, str(ex), flush=True)
            if i == 5:
                raise
            time.sleep(min(20, 2 * (i + 1)))


def members():
    c = B / "central.json"
    if c.exists():
        return json.loads(c.read_text())
    size = 500000
    tail = part(end - size, end)

    class Tail(io.BytesIO):
        def seek(self, offset, whence=0):
            if whence == 0:
                offset -= end - size
            return super().seek(offset, whence) + end - size

        def tell(self):
            return super().tell() + end - size

    with zipfile.ZipFile(Tail(tail)) as z:
        info = {a.filename: [a.header_offset, a.compress_size, a.file_size, a.CRC, a.compress_type] for a in z.infolist() if not a.is_dir()}
    c.write_text(json.dumps(info))
    return info


def fetch(name):
    info = members()
    key, = [k for k in info if k.endswith(name) and (k == name or k.endswith("/" + name))]
    off, n, size, crc, method = info[key]
    cache = B / "external" / Path(key).name
    cache.parent.mkdir(exist_ok=True)
    if cache.exists() and zlib.crc32(cache.read_bytes()) == crc:
        return cache
    b = part(off, min(end, off + n + 1024))
    assert b[:4] == b"PK\x03\x04"
    pos = 30 + sum(struct.unpack_from("<HH", b, 26))
    payload = b[pos : pos + n]
    raw = zlib.decompress(payload, -15) if method == 8 else payload
    assert len(raw) == size and zlib.crc32(raw) == crc
    cache.write_bytes(raw)
    print(cache.name, len(raw), flush=True)
    return cache


if __name__ == "__main__":
    m = members()
    print(len(m), list(m)[:5], list(m)[-5:])
    if not (B / "meta.xlsx").exists():
        (B / "meta.xlsx").write_bytes(fetch("Metadata_All_Samples.xlsx").read_bytes())
