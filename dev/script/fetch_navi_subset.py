#!/usr/bin/env python3
"""Extract a bounded pilot subset from the official NAVI v1.0 archive."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
import urllib.request

URL = "https://storage.googleapis.com/gresearch/navi-dataset/navi_v1.0.tar.gz"


class BoundedReader(io.RawIOBase):
    def __init__(self, source, limit):
        self.source, self.limit, self.count = source, limit, 0
        self.digest = hashlib.sha256()

    def read(self, size=-1):
        size = min(self.limit - self.count, size if size >= 0 else self.limit)
        data = self.source.read(size) if size > 0 else b""
        self.count += len(data)
        self.digest.update(data)
        return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenes", type=int, default=3)
    parser.add_argument("--objects", type=int,
                        help="Select this many distinct objects in archive order instead of a global scene count")
    parser.add_argument("--scenes-per-object", type=int, default=1)
    parser.add_argument("--exclude-object", action="append", default=[])
    parser.add_argument("--max-mib", type=int, default=512)
    args = parser.parse_args()
    if args.scenes <= 0 or args.max_mib <= 0 or args.scenes_per_object <= 0 or (args.objects is not None and args.objects <= 0):
        parser.error("Scene count and download budget must be positive")
    requested_scenes = args.objects * args.scenes_per_object if args.objects else args.scenes
    args.output.mkdir(parents=True, exist_ok=False)
    limit = args.max_mib * 1024 * 1024
    request = urllib.request.Request(URL, headers={"Range": f"bytes=0-{limit - 1}",
                                                   "Accept-Encoding": "identity"})
    report = {"url": URL, "release": "v1.0", "selection": "first multiview scenes in archive order",
              "requested_scenes": requested_scenes, "download_budget_bytes": limit, "scenes": {}}
    if args.objects:
        report.update(selection="first distinct objects and first multiview scenes per object in archive order",
                      requested_objects=args.objects, scenes_per_object=args.scenes_per_object,
                      excluded_objects=args.exclude_object)
    selected_objects = {}
    with urllib.request.urlopen(request, timeout=60) as response:
        reader = BoundedReader(response, limit)
        report["etag"] = response.headers.get("ETag")
        report["content_range"] = response.headers.get("Content-Range")
        try:
            with tarfile.open(fileobj=reader, mode="r|gz") as archive:
                for member in archive:
                    parts = PurePosixPath(member.name).parts
                    if (not member.isfile() or len(parts) < 4 or parts[0] != "navi_v1.0"
                            or ".." in parts or not parts[2].startswith("multiview-")):
                        continue
                    scene = "/".join(parts[1:3])
                    if parts[1] in args.exclude_object:
                        continue
                    if scene not in report["scenes"]:
                        if len(report["scenes"]) == requested_scenes:
                            continue
                        if args.objects:
                            if parts[1] not in selected_objects and len(selected_objects) == args.objects:
                                continue
                            if selected_objects.get(parts[1], 0) >= args.scenes_per_object:
                                continue
                            selected_objects[parts[1]] = selected_objects.get(parts[1], 0) + 1
                        report["scenes"][scene] = {"files": {}, "complete": False}
                        print("SELECT", scene, flush=True)
                    entry = report["scenes"][scene]
                    selected = ((len(parts) == 4 and parts[3] == "annotations.json") or
                                (len(parts) == 5 and parts[3] == "images" and
                                 Path(parts[4]).suffix.lower() in (".jpg", ".jpeg", ".png")))
                    if not selected:
                        continue
                    if member.size > 32 * 1024 * 1024:
                        raise ValueError("Unexpectedly large member: " + member.name)
                    relative = Path(*parts[1:])
                    target = args.output / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    payload = archive.extractfile(member).read()
                    target.write_bytes(payload)
                    entry["files"][str(relative)] = hashlib.sha256(payload).hexdigest()
                    annotation = args.output / scene / "annotations.json"
                    if annotation.exists():
                        records = json.loads(annotation.read_text())
                        expected = [args.output / scene / "images" / record["filename"] for record in records]
                        if any(Path(record["filename"]).name != record["filename"] for record in records):
                            raise ValueError("Unsafe image filename in annotations")
                        entry["complete"] = bool(records) and all(path.is_file() for path in expected)
                        entry["num_images"] = len(records)
                    if (len(report["scenes"]) == requested_scenes and
                            all(value["complete"] for value in report["scenes"].values())):
                        break
        except (tarfile.ReadError, EOFError) as error:
            report["stream_error"] = str(error)
        report["downloaded_bytes"] = reader.count
        report["downloaded_prefix_sha256"] = reader.digest.hexdigest()
    report["complete"] = (len(report["scenes"]) == requested_scenes and
                          all(value["complete"] for value in report["scenes"].values()))
    (args.output / "download_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "scenes"}, indent=2))
    print(json.dumps({key: {k: v for k, v in value.items() if k != "files"}
                      for key, value in report["scenes"].items()}, indent=2))
    if not report["complete"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
