import importlib.util
import io
import json
from pathlib import Path
import re
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("navi_large_fetch", ROOT / "dev/script/fetch_navi_large_scene.py")
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)


class Response(io.BytesIO):
    def __init__(self, data, status, headers):
        super().__init__(data)
        self.status, self.headers = status, headers


class LargeCaptureTest(unittest.TestCase):
    def archive(self):
        data = io.BytesIO()
        with tarfile.open(fileobj=data, mode="w:gz") as archive:
            for scene, count in [("multiview-00-phone", 20),
                                 ("video-00-phone-clip", 101), ("video-01-phone-later", 120)]:
                records = [dict(filename=f"{i}.jpg", camera=dict(camera_model="phone"),
                                video_id="clip") for i in range(count)]
                # Images precede annotations, deliberately exercising cached replay.
                files = {**{f"images/{i}.jpg": b"image fixture" for i in range(count)},
                         "annotations.json": json.dumps(records).encode()}
                for name, value in files.items():
                    member = tarfile.TarInfo(f"navi_v1.5/object/{scene}/{name}")
                    member.size = len(value)
                    archive.addfile(member, io.BytesIO(value))
        return data.getvalue()

    def server(self, payload, wrong_etag=False):
        def open_request(request, timeout):
            if request.get_method() == "HEAD":
                return Response(b"", 200, {"ETag": '"one"', "Content-Length": str(len(payload))})
            start, end = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", request.get_header("Range")).groups())
            return Response(payload[start:end + 1], 206,
                {"ETag": '"two"' if wrong_etag else '"one"',
                 "Content-Range": f"bytes {start}-{end}/{len(payload)}"})
        return open_request

    def test_selects_first_complete_large_capture_without_combining_scenes(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "selected"
            with patch.object(sys, "argv", ["fetch", "--output", str(output), "--cache",
                              str(Path(directory) / "cache"), "--max-mib", "1", "--workers", "2"]), \
                 patch.object(fetch.urllib.request, "urlopen", side_effect=self.server(self.archive())), \
                 patch("builtins.print"):
                fetch.main()
            report = json.loads((output / "download_manifest.json").read_text())
            self.assertTrue(report["complete"])
            self.assertEqual(report["scene"], "object/video-00-phone-clip")
            self.assertEqual(report["num_images"], 101)
            self.assertEqual(len(report["files"]), 102)
            self.assertEqual(len(list(output.rglob("*.jpg"))), 101)

    def test_inconsistent_archive_ranges_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(fetch.urllib.request, "urlopen", side_effect=self.server(b"12345678", True)):
            reader = fetch.RangeReader(fetch.URL, Path(directory), 8, 1, chunk_bytes=4)
            try:
                with self.assertRaisesRegex(ValueError, "inconsistent HTTP range"):
                    reader.read(4)
            finally:
                reader.close()

    def test_unsafe_tar_paths_are_ignored(self):
        for path in ["/navi_v1.5/o/video-0/a", "navi_v1.5/../video-0/a",
                     "navi_v1.5/o\\escape/video-0/a", "navi_v1.5/C:/video-0/a"]:
            self.assertIsNone(fetch.scene_parts(tarfile.TarInfo(path)))


if __name__ == "__main__":
    unittest.main()
