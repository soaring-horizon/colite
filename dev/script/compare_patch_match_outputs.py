#!/usr/bin/env python3
"""Compare COLITE and COLMAP depth maps on a shared COLMAP text model."""

import argparse
import json
from pathlib import Path

import numpy as np


def read_colite(path: Path):
    # Keep historical experiment readers usable; current Colite writes COLMAP.
    with path.open("rb") as stream:
        standard = stream.read(1).isdigit()
    if standard:
        values = read_colmap(path)
        valid = values[np.isfinite(values) & (values > 0)]
        return values, float(valid.min()) if valid.size else -1., float(valid.max()) if valid.size else -1.
    with path.open("rb") as stream:
        magic = stream.readline().decode().split()
        if magic != ["COLITE_DEPTH_MAP_BINARY", "1"]:
            raise ValueError(f"Unsupported COLITE map: {path}")
        width, height, depth_min, depth_max = stream.readline().decode().split()
        data = np.frombuffer(stream.read(), dtype="<f4")
    return data.reshape(int(height), int(width)), float(depth_min), float(depth_max)


def read_colmap(path: Path):
    with path.open("rb") as stream:
        header = bytearray()
        while header.count(b"&") < 3:
            byte = stream.read(1)
            if not byte:
                raise ValueError(f"Invalid COLMAP map: {path}")
            header.extend(byte)
        width, height, channels = map(int, header.decode().split("&")[:3])
        if width <= 0 or height <= 0 or channels != 1:
            raise ValueError(f"Invalid depth map dimensions/channels: {path}")
        data = np.frombuffer(stream.read(), dtype="<f4")
    array = data.reshape((width, height, channels), order="F").transpose(1, 0, 2)
    return array[:, :, 0]


def quaternion_matrix(q):
    q = np.asarray(q, dtype=np.float64)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ])


def read_model(model: Path):
    cameras = {}
    for line in (model / "cameras.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            fields = line.split()
            cameras[int(fields[0])] = (int(fields[2]), int(fields[3]))
    points = {}
    for line in (model / "points3D.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            fields = line.split()
            points[int(fields[0])] = np.asarray(fields[1:4], dtype=np.float64)
    images = {}
    lines = [line for line in (model / "images.txt").read_text().splitlines()
             if not line.startswith("#")]
    for index in range(0, len(lines), 2):
        fields = lines[index].split(maxsplit=9)
        samples = lines[index + 1].split() if index + 1 < len(lines) else []
        observations = []
        for offset in range(0, len(samples), 3):
            point_id = int(samples[offset + 2])
            if point_id >= 0 and point_id in points:
                observations.append((float(samples[offset]), float(samples[offset + 1]), point_id))
        images[fields[9]] = {
            "q": np.asarray(fields[1:5], dtype=np.float64),
            "t": np.asarray(fields[5:8], dtype=np.float64),
            "camera": cameras[int(fields[8])],
            "observations": observations,
        }
    return images, points


def quantiles(values):
    if len(values) == 0:
        return {"count": 0}
    values = np.asarray(values, dtype=np.float64)
    return {
        "count": int(values.size),
        "median": float(np.median(values)),
        "p90": float(np.quantile(values, 0.90)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
        "mean": float(np.mean(values)),
        "fraction_above": {str(t): float(np.mean(values > t)) for t in (0.01, 0.02, 0.05)},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--colite_depth_dir", type=Path, required=True)
    parser.add_argument("--colmap_depth_dir", type=Path, required=True)
    parser.add_argument("--colmap_suffix", default="photometric",
                        choices=("photometric", "geometric"))
    parser.add_argument("--colite_suffix", default=None,
                        help="Default matches colmap_suffix; empty string reads historical native filenames")
    parser.add_argument("--model_path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    images, points = read_model(args.model_path)
    direct_errors = []
    sparse_errors = {"colite": [], "colmap": []}
    common_sparse_errors = {"colite": [], "colmap": []}
    num_sparse_samples = 0
    num_sparse_outside = 0
    valid = {"colite": 0, "colmap": 0, "common": 0, "pixels": 0}
    per_image = []
    for name, image in sorted(images.items()):
        suffix = args.colmap_suffix if args.colite_suffix is None else args.colite_suffix
        colite_path = args.colite_depth_dir / (name + (f".{suffix}" if suffix else "") + ".bin")
        colmap_path = args.colmap_depth_dir / f"{name}.{args.colmap_suffix}.bin"
        if not colite_path.exists() or not colmap_path.exists():
            raise FileNotFoundError(f"Missing depth map for {name}: {colite_path}, {colmap_path}")
        colite, _, _ = read_colite(colite_path)
        colmap = read_colmap(colmap_path)
        if colite.shape != colmap.shape:
            raise ValueError(f"Map shape mismatch for {name}: {colite.shape} vs {colmap.shape}")
        colite_valid = np.isfinite(colite) & (colite > 0)
        colmap_valid = np.isfinite(colmap) & (colmap > 0)
        common = colite_valid & colmap_valid
        valid["pixels"] += colite.size
        valid["colite"] += int(colite_valid.sum())
        valid["colmap"] += int(colmap_valid.sum())
        valid["common"] += int(common.sum())
        if common.any():
            # Keep dense comparisons in compact NumPy buffers. Converting tens
            # of millions of half-resolution pixels to Python floats can use
            # several GiB and makes the comparison itself the memory bottleneck.
            direct_errors.append(
                (np.abs(colite[common] - colmap[common]) /
                 np.maximum(colmap[common], 1e-12)).astype(np.float32)
            )

        rotation = quaternion_matrix(image["q"])
        camera_width, camera_height = image["camera"]
        height, width = colite.shape
        for x, y, point_id in image["observations"]:
            depth = float((rotation @ points[point_id] + image["t"])[2])
            if depth <= 0:
                continue
            # COLMAP rescales observations with the camera's x/y factors.
            # Out-of-image observations cannot validate a border depth pixel.
            col = int(round(x * width / camera_width))
            row = int(round(y * height / camera_height))
            if not (0 <= col < width and 0 <= row < height):
                num_sparse_outside += 1
                continue
            num_sparse_samples += 1
            errors = {}
            for key, depth_map in (("colite", colite), ("colmap", colmap)):
                estimate = float(depth_map[row, col])
                if np.isfinite(estimate) and estimate > 0:
                    errors[key] = abs(estimate - depth) / depth
                    sparse_errors[key].append(errors[key])
            if len(errors) == 2:
                for key in errors:
                    common_sparse_errors[key].append(errors[key])
        per_image.append({
            "name": name,
            "shape": [height, width],
            "colite_valid_ratio": float(colite_valid.mean()),
            "colmap_valid_ratio": float(colmap_valid.mean()),
            "common_valid_ratio": float(common.mean()),
        })

    if not valid["pixels"]:
        raise ValueError("No depth pixels were compared")
    differences = (np.concatenate(direct_errors) if direct_errors
                   else np.empty(0, dtype=np.float32))
    result = {
        "geometry_ground_truth": False,
        "sparse_reference": "input model, not independent ground truth",
        "num_images": len(per_image),
        "valid_ratio": {key: valid[key] / valid["pixels"] for key in ("colite", "colmap", "common")},
        "common_depth_relative_difference": quantiles(differences),
        "common_depth_agreement": {str(threshold): float(np.mean(differences <= threshold))
            if differences.size else None for threshold in (0.01, 0.02, 0.05)},
        "sparse_samples": num_sparse_samples,
        "sparse_samples_outside_image": num_sparse_outside,
        "sparse_sample_coverage": {key: len(values) / num_sparse_samples
            if num_sparse_samples else None for key, values in sparse_errors.items()},
        "common_sparse_point_relative_depth_error": {
            key: quantiles(values) for key, values in common_sparse_errors.items()},
        "sparse_point_relative_depth_error": {
            "colite": quantiles(sparse_errors["colite"]),
            "colmap": quantiles(sparse_errors["colmap"]),
        },
        "per_image": per_image,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
