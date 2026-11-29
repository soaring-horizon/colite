#!/usr/bin/env python3
"""Decompose native model residual tails; these are not ground-truth errors."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from _project_paths import add_release_scripts

add_release_scripts()
from analyze_sfm_geometric_merges import read_model
from benchmark_sfm import model_stats


def statistics(errors, threshold):
    values = np.asarray(errors, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected nonempty finite residuals")
    count = int(np.count_nonzero(values > threshold))
    return dict(observations=len(values), mean=float(values.mean()),
                p95=float(np.percentile(values, 95)), p99=float(np.percentile(values, 99)),
                rmse=float(np.sqrt(np.mean(values * values))), tail_observations=count,
                tail_fraction=count / len(values))


def analyze(path, threshold):
    errors = {}
    summary = model_stats(path, errors)
    if len(errors) != summary["observations"]:
        raise ValueError("Repeated image/feature observations cannot be grouped uniquely")
    _, images, points = read_model(path)
    dimensions = {}
    with (path / "cameras.txt").open() as stream:
        for line in stream:
            if line.strip() and not line.startswith("#"):
                fields = line.split()
                dimensions[int(fields[0])] = np.asarray(fields[2:4], dtype=float)
    names = {}
    with (path / "images.txt").open() as stream:
        for line in stream:
            if line.strip() and not line.startswith("#"):
                fields = line.split(maxsplit=9)
                names[int(fields[0])] = fields[9].strip()
                next(stream)
    groups = {key: defaultdict(list) for key in ("track_length", "image_region", "image")}
    for _, track in points.values():
        length = len(track)
        length_group = (str(length) if length < 4 else
                        "4-7" if length < 8 else "8-15" if length < 16 else "16+")
        for image_id, index in track:
            error = errors[(image_id, index)]
            _, _, camera_id, xy = images[image_id]
            normalized = xy[index] / dimensions[camera_id]
            if not np.isfinite(normalized).all() or np.any(normalized < 0) or np.any(normalized >= 1):
                region = "outside"
            else:
                region = "border_10_percent" if np.any(normalized < .1) or np.any(normalized > .9) else "interior"
            groups["track_length"][length_group].append(error)
            groups["image_region"][region].append(error)
            groups["image"][names[image_id]].append(error)
    all_stats = statistics(list(errors.values()), threshold)
    if abs(all_stats["mean"] - summary["observation_error_mean"]) > 1e-10:
        raise ValueError("Residual summary disagrees")
    total_tail = all_stats["tail_observations"]
    result = dict(path=str(path), model=summary, all_observations=all_stats, groups={})
    for key, buckets in groups.items():
        entries = {name: statistics(values, threshold) for name, values in sorted(buckets.items())}
        if sum(row["observations"] for row in entries.values()) != summary["observations"]:
            raise ValueError("Cohort partition does not cover every observation")
        if sum(row["tail_observations"] for row in entries.values()) != total_tail:
            raise ValueError("Cohort partition does not cover the residual tail")
        for row in entries.values():
            row["share_of_all_observations"] = row["observations"] / summary["observations"]
            row["share_of_tail"] = row["tail_observations"] / total_tail if total_tail else 0
        result["groups"][key] = entries
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--colite-model", type=Path, required=True)
    parser.add_argument("--colmap-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tail-error-px", type=float, default=3.0)
    args = parser.parse_args()
    if not np.isfinite(args.tail_error_px) or args.tail_error_px <= 0:
        parser.error("tail-error-px must be finite and positive")
    result = dict(scope="Separate native models and observations; internal residuals, not ground truth",
                  tail_error_px=args.tail_error_px,
                  models={engine: analyze(getattr(args, engine + "_model").resolve(), args.tail_error_px)
                          for engine in ("colite", "colmap")})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({engine: row["all_observations"] for engine, row in result["models"].items()}, indent=2))


if __name__ == "__main__":
    main()
