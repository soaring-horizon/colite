#!/usr/bin/env python3
"""Prepare NAVI static multiview/video images and evaluate SfM poses independently.

NAVI's official projection uses q=[w,x,y,z], p_cam=R*p_object+t,
positive depth and pixel coordinates fx*x/z+cx, fy*y/z+cy. Reference
poses are used only by evaluation, never by the reconstruction commands.
"""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def rotation(q):
    q = np.asarray(q, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) == 0:
        raise ValueError("Invalid quaternion")
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def angle(matrix):
    return float(np.degrees(np.arccos(np.clip((np.trace(matrix)-1)/2, -1, 1))))


def prepare(scene, output, max_images=None):
    from PIL import Image, ImageOps
    is_video = scene.name.startswith(("video-", "video_multiobject-"))
    if not scene.name.startswith("multiview-") and not is_video:
        raise ValueError("Only static multiview or single-video scenes are supported")
    annotation = scene / "annotations.json"
    records = json.loads(annotation.read_text())
    if is_video:
        videos = {r.get("video_id") for r in records}
        models = {r["camera"].get("camera_model") for r in records}
        if len(videos) != 1 or None in videos or len(models) != 1 or None in models or \
           any(r.get("scene_name") != scene.name for r in records):
            raise ValueError("Video preparation requires one annotated video, camera and scene")
    if max_images is not None:
        if max_images < 3:
            raise ValueError("At least three images are required")
        records = records[:max_images]
    if len(records) < 3:
        raise ValueError("At least three annotated images are required")
    output.mkdir(parents=True, exist_ok=False)
    images = output / "images"
    images.mkdir()
    reference = {}
    cameras, poses = [], []
    for idx, record in enumerate(records, 1):
        name = record["filename"]
        if Path(name).name != name or name in reference:
            raise ValueError("Unsafe or duplicate image name")
        source = scene / "images" / name
        h, w = record["image_size"]
        with Image.open(source) as image:
            if ImageOps.exif_transpose(image).size != (w, h):
                raise ValueError("EXIF-oriented dimensions disagree with annotations: " + name)
        camera = record["camera"]
        r, t = rotation(camera["q"]), np.asarray(camera["t"], dtype=float)
        if t.shape != (3,) or not np.isfinite(t).all():
            raise ValueError("Invalid translation")
        focal = float(camera["focal_length"])
        if not np.isfinite(focal) or focal <= 0:
            raise ValueError("Invalid focal length")
        try:
            os.link(source, images / name)
        except OSError:
            shutil.copyfile(source, images / name)
        reference[name] = {"rotation": r.tolist(), "translation": t.tolist(),
                           "center": (-r.T @ t).tolist(), "width": w, "height": h,
                           "focal": focal, "image_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
        cameras.append(f"{idx} PINHOLE {w} {h} {focal:.17g} {focal:.17g} {w//2} {h//2}\n")
        values = [*camera["q"], *camera["t"]]
        poses.append(f"{idx} " + " ".join(format(float(v), '.17g') for v in values) + f" {idx} {name}\n\n")
    ref_dir = output / "reference"
    ref_dir.mkdir()
    (ref_dir / "cameras.txt").write_text("".join(cameras))
    (ref_dir / "images.txt").write_text("".join(poses))
    (ref_dir / "points3D.txt").write_text("# Pose reference only\n")
    payload = {"source": str(scene.resolve()), "annotation_sha256": hashlib.sha256(annotation.read_bytes()).hexdigest(),
               "reference_kind": ("NAVI v1.5 supplied video scene alignment" if is_video else
                                  "NAVI manually verified image-to-scan alignment"),
               "coordinates": "object/world to camera, +z depth, +y image down, wxyz quaternion",
               "selection": "annotation order", "original_images": len(json.loads(annotation.read_text())),
               "images": reference}
    if is_video:
        payload.update(capture_type="video", video_id=next(iter(videos)),
                       camera_model=next(iter(models)),
                       occluded_images=sum(bool(r.get("occluded")) for r in records))
    save(ref_dir / "reference.json", payload)
    return payload


def read_poses(path, allow_missing=False):
    poses = {}
    if path is None or not (path / "images.txt").is_file():
        if allow_missing:
            return poses
        raise FileNotFoundError("A COLMAP TXT images.txt is required")
    with (path / "images.txt").open() as stream:
        for line in stream:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.split(maxsplit=9)
            if len(fields) != 10 or fields[9].strip() in poses:
                raise ValueError("Malformed or duplicate model image")
            r = rotation([float(v) for v in fields[1:5]])
            t = np.array([float(v) for v in fields[5:8]])
            if not np.isfinite(t).all():
                raise ValueError("Non-finite model pose")
            poses[fields[9].strip()] = (r, -r.T @ t)
            if next(stream, None) is None:
                raise ValueError("Missing second image record line")
    return poses


def evaluate(reference, candidate, thresholds=(5, 10, 20)):
    truth = reference["images"]
    names = sorted(truth)
    common = sorted(set(names) & candidate.keys())
    result = {"expected_images": len(names), "registered_images": len(common),
              "registration_ratio": len(common)/len(names) if names else 0,
              "missing_images": sorted(set(names)-candidate.keys()),
              "extra_images": sorted(candidate.keys()-set(names)), "alignment_valid": False}
    expected_pairs, evaluated_pairs, degenerate_pairs = 0, 0, 0
    successes = {str(threshold): 0 for threshold in thresholds}
    diameter = 0.0
    for first, second in itertools.combinations(names, 2):
        a, b = truth[first], truth[second]
        reference_vector = np.asarray(a["center"])-b["center"]
        baseline = np.linalg.norm(reference_vector)
        diameter = max(diameter, float(baseline))
        if baseline <= 1e-12:
            degenerate_pairs += 1
            continue
        expected_pairs += 1
        if first not in candidate or second not in candidate:
            continue
        ra, ca = candidate[first]
        rb, cb = candidate[second]
        predicted_vector = rb @ (ca-cb)
        target_vector = np.asarray(b["rotation"]) @ reference_vector
        norm = np.linalg.norm(predicted_vector)
        if norm <= 1e-12:
            continue
        translation_error = float(np.degrees(np.arccos(np.clip(
            np.dot(predicted_vector, target_vector)/(norm*baseline), -1, 1))))
        target_relative = np.asarray(b["rotation"]) @ np.asarray(a["rotation"]).T
        rotation_error = angle((rb @ ra.T) @ target_relative.T)
        evaluated_pairs += 1
        for threshold in successes:
            if max(rotation_error, translation_error) <= float(threshold):
                successes[threshold] += 1
    result.update(expected_pairs=expected_pairs, evaluated_pairs=evaluated_pairs,
                  degenerate_reference_pairs=degenerate_pairs,
                  pair_accuracy={key: value/expected_pairs if expected_pairs else 0
                                 for key, value in successes.items()})
    if len(common) >= 3:
        source = np.array([candidate[name][1] for name in common])
        target = np.array([truth[name]["center"] for name in common])
        x, y = source-source.mean(axis=0), target-target.mean(axis=0)
        u, singular, vt = np.linalg.svd(x.T @ y)
        correction = np.diag([1, 1, np.linalg.det(vt.T @ u.T)])
        if singular[0] > 0 and singular[1] > singular[0]*1e-12:
            r = vt.T @ correction @ u.T
            scale = np.sum(singular*np.diag(correction))/np.sum(x*x)
            t = target.mean(axis=0)-scale*r @ source.mean(axis=0)
            errors = np.linalg.norm(scale*source @ r.T+t-target, axis=1)
            rotations = [angle((candidate[name][0] @ r.T) @ np.asarray(truth[name]["rotation"]).T)
                         for name in common]
            result.update(alignment_valid=True, similarity_scale=float(scale),
                          center_rmse_annotation_units=float(np.sqrt(np.mean(errors**2))),
                          center_rmse_over_diameter=float(np.sqrt(np.mean(errors**2))/diameter),
                          mean_rotation_error_deg=float(np.mean(rotations)))
    return result


def run(colite, prepared, output, device, max_size):
    output.mkdir(parents=True, exist_ok=False)
    workspace = output / "workspace"
    stages = [
        ("extract", ["feature_extractor", "--image_path", str(prepared/"images"),
                     "--FeatureExtraction.use_gpu", "1" if device == "gpu" else "0",
                     "--FeatureExtraction.max_image_size", str(max_size),
                     "--FeatureExtraction.num_threads", "8", "--SiftExtraction.max_num_features", "8192",
                     "--ImageReader.single_camera", "1", "--ImageReader.camera_model", "SIMPLE_RADIAL"]),
        ("match", ["exhaustive_matcher", "--FeatureMatching.use_gpu", "1" if device == "gpu" else "0",
                   "--FeatureMatching.num_threads", "8", "--FeatureMatching.guided_matching", "1"]),
        ("mapper", ["mapper"])]
    report = {"executable": str(colite), "executable_sha256": hashlib.sha256(colite.read_bytes()).hexdigest(),
              "reference_used_for_reconstruction": False, "stages": []}
    for name, args in stages:
        argv = [str(colite), *args, "--Colite.workspace_path", str(workspace)]
        started = time.perf_counter()
        with (output/f"{name}.stdout.log").open('w') as stdout, (output/f"{name}.stderr.log").open('w') as stderr:
            process = subprocess.run(argv, stdout=stdout, stderr=stderr, timeout=600)
        report["stages"].append({"argv": argv, "returncode": process.returncode,
                                 "wall_seconds": time.perf_counter()-started})
        if process.returncode:
            break
    report["reconstruction_success"] = len(report["stages"]) == 3 and report["stages"][-1]["returncode"] == 0
    report["candidate_scope"] = "primary_model"
    report["failure_stage"] = None if report["reconstruction_success"] else name
    report["poses"] = evaluate(json.loads((prepared/"reference/reference.json").read_text()),
                               read_poses(workspace/"sparse", allow_missing=not report["reconstruction_success"]))
    save(output/"report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--scene", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-images", type=int)
    p = sub.add_parser("evaluate")
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True, help="COLMAP TXT model directory")
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("run")
    p.add_argument("--colite", type=Path, required=True)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    p.add_argument("--max-image-size", type=int, default=1600)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args.scene.resolve(), args.output.resolve(), args.max_images)
        print(f"Prepared {len(result['images'])} images; reference is evaluation-only")
    elif args.command == "evaluate":
        result = evaluate(json.loads(args.reference.read_text()), read_poses(args.candidate))
        save(args.output, result)
        print(json.dumps(result, indent=2))
    else:
        result = run(args.colite.resolve(), args.prepared.resolve(), args.output.resolve(), args.device, args.max_image_size)
        print(json.dumps(result["poses"], indent=2))


if __name__ == "__main__":
    main()
