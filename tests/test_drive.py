"""Replay interrupted and confirmed downloads without making network requests."""

import hashlib
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

from price import drive


class Response(io.BytesIO):
    def __init__(self, data, status=200, **headers):
        super().__init__(data)
        self.status = status
        self.headers = headers


class DriveTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.cache = Path(temp.name)
        self.data = b"PK....weights"
        self.meta = {
            "bytes": len(self.data),
            "sha256": hashlib.sha256(self.data).hexdigest(),
            "file_id": "id_for_tests",
        }
        self.part = self.cache / (self.meta["sha256"] + ".zip.part")
        self.opener = self.enterContext(patch.object(drive, "build_opener")).return_value
        self.enterContext(patch.object(drive.time, "sleep"))
        self.enterContext(redirect_stdout(io.StringIO()))

    def get(self):
        return drive.download(self.meta, self.cache, 0).read_bytes()

    def tail(self, start):
        n = len(self.data)
        return Response(self.data[start:], 206, **{"Content-Range": f"bytes {start}-{n - 1}/{n}"})

    def test_interruption_resumes_and_reuses_complete_cache(self):
        self.opener.open.side_effect = [Response(self.data[:4]), self.tail(4)]
        self.assertEqual(self.get(), self.data)
        self.assertEqual(self.get(), self.data)
        first, second = self.opener.open.call_args_list
        self.assertEqual(first.args[0].get_header("Range"), "bytes=0-")
        self.assertEqual(second.args[0].get_header("Range"), "bytes=4-")

    def test_resume_across_processes(self):
        self.part.write_bytes(self.data[:5])
        self.opener.open.return_value = self.tail(5)
        self.assertEqual(self.get(), self.data)
        self.assertEqual(self.opener.open.call_args.args[0].get_header("Range"), "bytes=5-")

    def test_server_ignores_range(self):
        self.part.write_bytes(b"old")
        self.opener.open.return_value = Response(self.data)
        self.assertEqual(self.get(), self.data)

    def test_wrong_range_preserves_partial(self):
        self.part.write_bytes(self.data[:5])
        self.opener.open.return_value = self.tail(3)
        with self.assertRaisesRegex(RuntimeError, "range"):
            self.get()
        self.assertEqual(self.part.read_bytes(), self.data[:5])

    def test_checksum_error_discards_download(self):
        self.opener.open.return_value = Response(b"X" * len(self.data))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.get()
        self.assertFalse(self.part.exists())

    def test_large_file_confirmation(self):
        html = b"""<form id="download-form" action="https://drive.usercontent.google.com/download">
          <input type="hidden" name="id" value="id_for_tests">
          <input type="hidden" name="confirm" value="yes">
          <input type="hidden" name="uuid" value="opaque">
        </form>"""
        self.opener.open.side_effect = [
            Response(html, **{"Content-Type": "text/html; charset=UTF-8"}),
            Response(self.data),
        ]
        self.assertEqual(self.get(), self.data)
        url = urlsplit(self.opener.open.call_args.args[0].full_url)
        self.assertEqual(url.hostname, "drive.usercontent.google.com")
        self.assertEqual(parse_qs(url.query)["uuid"], ["opaque"])

    def test_html_or_access_error_is_not_a_zip(self):
        self.opener.open.return_value = Response(
            b"<html>Quota</html>", **{"Content-Type": "text/html"}
        )
        with self.assertRaisesRegex(RuntimeError, "quota"):
            self.get()
        self.opener.open.side_effect = HTTPError("url", 403, "Forbidden", {}, None)
        with self.assertRaisesRegex(RuntimeError, "HTTP 403"):
            self.get()
        self.assertFalse(self.part.exists())

    def test_not_enough_space_does_not_start_download(self):
        with patch.object(drive.shutil, "disk_usage") as disk:
            disk.return_value.free = len(self.data)
            with self.assertRaisesRegex(RuntimeError, "GB free"):
                drive.download(self.meta, self.cache, 1)
            self.opener.open.assert_not_called()


if __name__ == "__main__":
    unittest.main()
