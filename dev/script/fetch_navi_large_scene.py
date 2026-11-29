#!/usr/bin/env python3
"""Fetch the first eligible >100-image static NAVI capture from a bounded prefix.

HTTP ranges are cached and pinned to one archive ETag. No scenes are selected by
SfM results, and captures from different environments/videos are never combined.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
import threading
import time
import urllib.request

URL = "https://storage.googleapis.com/gresearch/navi-dataset/navi_v1.5.tar.gz"


def sha(data):
    return hashlib.sha256(data).hexdigest()


class RangeReader(io.RawIOBase):
    def __init__(self, url, cache, limit, workers, chunk_bytes=1024 * 1024):
        self.url, self.cache, self.limit, self.chunk_bytes = url, cache, limit, chunk_bytes
        self.position, self.current_index, self.current = 0, -1, b""
        self.workers, self.futures = workers, {}
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.lock = threading.Lock()
        self.cache.mkdir(parents=True, exist_ok=True)
        self.manifest_path = cache / "ranges.json"
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as response:
            self.etag = response.headers["ETag"]
            self.total_bytes = int(response.headers["Content-Length"])
        self.limit = min(self.limit, self.total_bytes)
        self.manifest = dict(url=url, etag=self.etag, total_bytes=self.total_bytes,
                             chunk_bytes=chunk_bytes, chunks={})
        if self.manifest_path.exists():
            previous = json.loads(self.manifest_path.read_text())
            if any(previous[key] != self.manifest[key] for key in self.manifest if key != "chunks"):
                raise ValueError("Cached archive identity differs")
            self.manifest = previous

    def fetch(self, index):
        start = index * self.chunk_bytes
        end = min(start + self.chunk_bytes, self.limit) - 1
        path = self.cache / f"{index:06}.bin"
        expected = end - start + 1
        if path.exists():
            data = path.read_bytes()
            if len(data) == expected and sha(data) == self.manifest["chunks"].get(str(index)):
                return data
        for attempt in range(3):
            try:
                request = urllib.request.Request(self.url, headers={
                    "Range": f"bytes={start}-{end}", "If-Match": self.etag,
                    "Accept-Encoding": "identity"})
                with urllib.request.urlopen(request, timeout=30) as response:
                    if response.status != 206 or response.headers.get("ETag") != self.etag or \
                       response.headers.get("Content-Range") != f"bytes {start}-{end}/{self.total_bytes}":
                        raise ValueError("Server returned an inconsistent HTTP range")
                    data = response.read(expected + 1)
                if len(data) != expected:
                    raise ValueError("Incomplete HTTP range")
                temporary = path.with_suffix(".part")
                temporary.write_bytes(data)
                temporary.replace(path)
                with self.lock:
                    self.manifest["chunks"][str(index)] = sha(data)
                    temporary = self.manifest_path.with_suffix(".tmp")
                    temporary.write_text(json.dumps(self.manifest, indent=2) + "\n")
                    temporary.replace(self.manifest_path)
                return data
            except (OSError, ValueError):
                if attempt == 2:
                    raise

    def read(self, size=-1):
        size = min(self.limit - self.position, size if size >= 0 else self.limit)
        output = bytearray()
        while len(output) < size:
            index, offset = divmod(self.position, self.chunk_bytes)
            if index != self.current_index:
                for i in range(index, min(index + self.workers,
                                          (self.limit + self.chunk_bytes - 1) // self.chunk_bytes)):
                    if i not in self.futures:
                        self.futures[i] = self.pool.submit(self.fetch, i)
                self.current = self.futures.pop(index).result()
                self.current_index = index
                if index % 16 == 0:
                    print(f"PREFIX {index} MiB", flush=True)
            count = min(size - len(output), len(self.current) - offset)
            output.extend(self.current[offset:offset + count])
            self.position += count
        return bytes(output)

    def rewind(self):
        self.position, self.current_index, self.current = 0, -1, b""

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        super().close()


def scene_parts(member):
    parts = PurePosixPath(member.name).parts
    if not member.isfile() or len(parts) < 4 or parts[0] != "navi_v1.5" or \
       any(p in (".", "..") or "\\" in p or ":" in p for p in parts):
        return None
    if not (parts[2].startswith("multiview-") or parts[2].startswith("video")):
        return None
    return parts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--min-images", type=int, default=101)
    parser.add_argument("--max-mib", type=int, default=512)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    if args.min_images < 101 or min(args.max_mib, args.workers) < 1:
        parser.error("min-images must exceed 100; budget and workers must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    reader = RangeReader(URL, args.cache, args.max_mib * 1024 * 1024, args.workers)
    report = dict(url=URL, release="v1.5", etag=reader.etag, archive_bytes=reader.total_bytes,
                  selection="first archive-order static capture with sufficient annotations and one camera/video",
                  min_images=args.min_images, catalog=[], complete=False)
    selected, expected, seen = None, set(), set()
    scene_images = {}
    started = time.monotonic()
    try:
        with tarfile.open(fileobj=reader, mode="r|gz") as archive:
            for member in archive:
                parts = scene_parts(member)
                if parts is None:
                    continue
                scene = "/".join(parts[1:3])
                if len(parts) == 5 and parts[3] == "images":
                    scene_images.setdefault(scene, set()).add(parts[4])
                if len(parts) == 4 and parts[3] == "annotations.json":
                    if member.size > 16 * 1024 * 1024:
                        raise ValueError("Unexpectedly large annotation")
                    records = json.load(archive.extractfile(member))
                    cameras = {r["camera"]["camera_model"] for r in records}
                    videos = {r.get("video_id") for r in records}
                    valid = len(cameras) == 1 and len(videos) == 1
                    report["catalog"].append(dict(scene=scene, images=len(records), single_capture=valid))
                    print("CATALOG", scene, len(records), flush=True)
                    if selected is None and valid and len(records) >= args.min_images:
                        expected = {r["filename"] for r in records}
                        if len(expected) != len(records) or any(
                                PurePosixPath(n).name != n or "\\" in n or ":" in n for n in expected):
                            raise ValueError("Unsafe or duplicate annotation filenames")
                        selected = scene
                        seen = scene_images.get(scene, set()) & expected
                        report.update(scene=scene, num_images=len(records), camera_models=sorted(cameras),
                                      video_ids=list(videos), files={})
                        print("SELECT", scene, len(records), flush=True)
                if selected == scene and len(parts) == 5 and parts[3] == "images" and parts[4] in expected:
                    seen.add(parts[4])
                if selected and seen == expected:
                    break
        if not selected or seen != expected:
            raise ValueError("No complete eligible capture found within prefix budget")
        report["consumed_prefix_bytes"] = reader.position
        # Replay cached data so images preceding annotations are also supported.
        reader.rewind()
        with tarfile.open(fileobj=reader, mode="r|gz") as archive:
            for member in archive:
                parts = scene_parts(member)
                if parts is None or "/".join(parts[1:3]) != selected:
                    continue
                if not ((len(parts) == 4 and parts[3] == "annotations.json") or
                        (len(parts) == 5 and parts[3] == "images" and parts[4] in expected)):
                    continue
                if member.size > 32 * 1024 * 1024:
                    raise ValueError("Unexpectedly large selected member")
                payload = archive.extractfile(member).read()
                if len(payload) != member.size:
                    raise ValueError("Truncated archive member")
                relative = Path(*parts[1:])
                target = args.output / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)
                report["files"][relative.as_posix()] = dict(bytes=len(payload), sha256=sha(payload))
                if len(report["files"]) == len(expected) + 1:
                    break
        report["complete"] = len(report["files"]) == len(expected) + 1
    finally:
        reader.close()
        report["seconds"] = time.monotonic() - started
        report["cached_chunks"] = len(reader.manifest["chunks"])
        (args.output / "download_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    if not report["complete"]:
        raise RuntimeError("Incomplete capture")
    print("COMPLETE", selected, len(expected), report["seconds"], flush=True)


if __name__ == "__main__":
    main()
