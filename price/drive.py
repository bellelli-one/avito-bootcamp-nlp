"""Anonymous download of the pinned v5 release. Does not use browser credentials."""

import hashlib
import re
import shutil
import time
from html.parser import HTMLParser
from http.client import HTTPException
from http.cookiejar import CookieJar
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPCookieProcessor, Request, build_opener

ENDPOINT = "https://drive.usercontent.google.com/download"
CHUNK = 2**20


class Confirmation(HTMLParser):
    """Drive sometimes asks for explicit confirmation for large files."""

    def __init__(self):
        super().__init__()
        self.fields = {}
        self.active = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "form":
            action = urlsplit(attrs.get("action") or "")
            self.active = attrs.get("id") == "download-form" and action.path == "/download"
        elif self.active and tag == "input" and attrs.get("type") == "hidden":
            name = attrs.get("name")
            if name in {"id", "confirm", "uuid", "at", "resourcekey"}:
                self.fields[name] = attrs.get("value", "")

    def handle_endtag(self, tag):
        if tag == "form":
            self.active = False


def open_archive(opener, meta, start, end=None):
    """Resolve the public link and return a binary response, never an HTML login page."""
    params = {"id": meta["file_id"], "export": "download", "confirm": "t"}
    if meta.get("resourcekey"):
        params["resourcekey"] = meta["resourcekey"]
    headers = {
        "Accept-Encoding": "identity",
        "Range": f"bytes={start}-{end if end is not None else ''}",
    }
    for _ in range(2):
        req = Request(ENDPOINT + "?" + urlencode(params), headers=headers)
        response = opener.open(req, timeout=90)
        if "text/html" not in response.headers.get("Content-Type", "").lower():
            return response
        parser = Confirmation()
        with response:
            parser.feed(response.read(512_000).decode("utf-8", "replace"))
        if parser.fields.get("id") != meta["file_id"] or not parser.fields.get("confirm"):
            break
        params.update(parser.fields)
    raise RuntimeError("Google Drive returned a web page. Check public access or download quota.")


def _transfer(opener, meta, part, start):
    size = meta["bytes"]
    with open_archive(opener, meta, start) as response:
        if response.status == 206:
            cr = response.headers.get("Content-Range", "")
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", cr)
            if not match:
                raise RuntimeError("Missing or invalid Content-Range from Google Drive.")
            first, last, total = map(int, match.groups())
            if first != start or not first <= last < total or total != size:
                raise RuntimeError("Unexpected byte range from Google Drive.")
        elif response.status == 200:
            # Some servers ignore Range. Never append a full response to a partial ZIP.
            start, last = 0, size - 1
        else:
            raise RuntimeError(f"Unexpected download status {response.status}.")
        length = response.headers.get("Content-Length")
        if length is not None and int(length) != last + 1 - start:
            raise RuntimeError("Unexpected archive size from Google Drive.")
        written = start
        report = time.monotonic()
        with part.open("ab" if start else "wb") as out:
            while chunk := response.read(CHUNK):
                written += len(chunk)
                if written > last + 1:
                    raise RuntimeError("Download exceeds expected size.")
                out.write(chunk)
                if time.monotonic() - report >= 10 or written == size:
                    print(
                        f"v5: {written / 1e9:.2f} / {size / 1e9:.2f} GB ({written / size:.1%})",
                        flush=True,
                    )
                    report = time.monotonic()
        if written != last + 1:
            raise ConnectionError("Transfer interrupted.")


def download(meta, cache, unpack_bytes):
    """Keep partial data across runs. Only return the archive if its digest matches."""
    if not meta.get("file_id"):
        raise RuntimeError("No public Google Drive file configured. Supply --v5-zip PATH.")
    cache.mkdir(parents=True, exist_ok=True)
    part = cache / (meta["sha256"] + ".zip.part")
    size = meta["bytes"]
    opener = build_opener(HTTPCookieProcessor(CookieJar()))
    failures = 0
    while True:
        start = part.stat().st_size if part.exists() else 0
        if start > size:
            part.unlink()
            start = 0
        required = size - start + unpack_bytes
        if shutil.disk_usage(cache).free < required:
            raise RuntimeError(f"Need {required / 1e9:.2f} GB free for v5 download and extraction.")
        if start == size:
            break
        print(f"Downloading v5 from Google Drive, starting at {start / 1e9:.2f} GB...", flush=True)
        try:
            _transfer(opener, meta, part, start)
        except (HTTPException, URLError, ConnectionError, TimeoutError) as exc:
            if isinstance(exc, HTTPError) and exc.code not in {408, 429, 500, 502, 503, 504}:
                raise RuntimeError(f"Google Drive returned HTTP {exc.code}.") from exc
            if failures >= 4:
                raise RuntimeError("Download interrupted. Rerun to resume.") from exc
            time.sleep(2**failures)
            failures += 1
    print("Checking SHA-256 of v5 archive...", flush=True)
    with part.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != meta["sha256"]:
        part.unlink()
        raise ValueError("Wrong v5 ZIP SHA-256. Discarded the damaged download. Rerun to retry.")
    return part
