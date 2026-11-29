#!/usr/bin/env python3
"""Controlled native-filesystem stereo benchmark and cross-engine fusion.

Use a fresh --output directory on a native Linux filesystem. Both engines use
the same COLMAP-undistorted images/model and explicit source lists. Timings
include process startup and output writes; conversions are outside timing.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def measure(command, target):
    target.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with (target / "stdout.log").open("w") as out, (target / "stderr.log").open("w") as err:
        completed = subprocess.run(
            ["/usr/bin/time", "-v", "-o", str(target / "resources.txt"), *map(str, command)],
            stdout=out, stderr=err, env={**os.environ, "OMP_NUM_THREADS": "8",
                "OPENBLAS_NUM_THREADS": "1", "QT_QPA_PLATFORM": "offscreen", "LC_ALL": "C"})
    result = {"command": list(map(str, command)), "returncode": completed.returncode,
              "seconds": time.perf_counter() - started}
    for line in (target / "resources.txt").read_text().splitlines():
        if "Maximum resident set size (kbytes):" in line:
            result["peak_rss_mib"] = int(line.rsplit(":", 1)[1]) / 1024
    dump(target / "measurement.json", result)
    print(target.name, json.dumps(result), flush=True)
    if completed.returncode:
        raise RuntimeError(f"Command failed: {target}; see stderr.log")
    return result


def model_images(model):
    lines = [line for line in (model / "images.txt").read_text().splitlines()
             if not line.startswith("#")]
    return {int(line.split()[0]): line.split(maxsplit=9)[9] for line in lines[::2] if line}


def convert_map(source, target, normal):
    """Convert archived native experiment files; current runs need no converter."""
    import numpy as np
    with source.open("rb") as stream:
        magic = stream.readline().decode().split()
        expected = "COLITE_NORMAL_MAP_BINARY" if normal else "COLITE_DEPTH_MAP_BINARY"
        if magic != [expected, "1"]:
            raise ValueError(f"Unexpected map format: {source}")
        width, height = map(int, stream.readline().split()[:2])
        values = np.fromfile(stream, dtype="<f4")
    channels = 3 if normal else 1
    if values.size != width * height * channels:
        raise ValueError(f"Invalid map dimensions: {source}")
    with target.open("wb") as stream:
        stream.write(f"{width}&{height}&{channels}&".encode())
        (values.reshape(-1, 3).T.copy() if normal else values).tofile(stream)


def ply_count(path):
    with path.open("rb") as stream:
        for _ in range(100):
            line = stream.readline()
            if line.startswith(b"element vertex "):
                return int(line.split()[-1])
            if not line or line.strip() == b"end_header":
                break
    raise ValueError(f"Missing PLY vertex count: {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--colite", type=Path, required=True)
    p.add_argument("--colmap", type=Path, required=True)
    p.add_argument("--images", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--workspace", type=Path, help="Already-undistorted images/sparse workspace; skips a second undistortion")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-image-size", type=int, default=800)
    p.add_argument("--sources", type=int, default=20)
    p.add_argument("--cache-images", type=int, default=16)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--colite-filter-profile", choices=("reprojection", "strict", "ncc"),
                   default="strict", help="reprojection uses the final 1px/two-source gate; "
                   "strict additionally uses 1%% depth and combined-cost <=0.45 (not an NCC filter); ncc uses separate final per-source NCC/geometry gates")
    args = p.parse_args()
    if args.workspace is not None:
        if args.images is not None or args.model is not None:
            p.error("Use --workspace or --images/--model, not both")
    elif args.images is None or args.model is None:
        p.error("Provide --workspace or both --images and --model")
    if args.repeats < 1 or args.sources < 1 or args.max_image_size < 1:
        p.error("repeats, sources, max-image-size must be positive")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    bins = {}
    for name in ("colite", "colmap"):
        binary = getattr(args, name).resolve()
        bins[name] = root / name
        shutil.copy2(binary, bins[name])
    report = {"settings": vars(args).copy(), "binary_sha256": {
        name: hashlib.sha256(binary.read_bytes()).hexdigest() for name, binary in bins.items()},
        "runs": [], "geometry_ground_truth": False}
    report["settings"] = {k: str(v) if isinstance(v, Path) else v for k, v in report["settings"].items()}
    common = root / "common"
    if args.workspace is not None:
        # Never copy cached depth/normal outputs into a fresh comparison.
        shutil.copytree(args.workspace / "images", common / "images")
        shutil.copytree(args.workspace / "sparse", common / "sparse")
    else:
        shutil.copytree(args.images, root / "input_images")
        shutil.copytree(args.model, root / "input_model")
        measure([bins["colmap"], "image_undistorter", "--image_path", root / "input_images",
            "--input_path", root / "input_model", "--output_path", common,
            "--output_type", "COLMAP", "--max_image_size", args.max_image_size,
            "--num_threads", "8"], root / "prepare")
    measure([bins["colmap"], "model_converter", "--input_path", common / "sparse",
        "--output_path", common / "sparse", "--output_type", "TXT"], root / "convert_model")
    names = model_images(common / "sparse")
    for category in ("depth_maps", "normal_maps", "consistency_graphs"):
        (common / "stereo" / category).mkdir(parents=True, exist_ok=True)
    (common / "stereo/fusion.cfg").write_text("".join(name + "\n" for name in names.values()))
    common_options = ["--Colite.resolution_level", "0", "--Colite.image_cache_size", str(args.cache_images)]
    base = [*common_options, "--PatchMatchStereo.max_image_size", str(args.max_image_size),
        "--PatchMatchStereo.num_threads", "8", "--Colite.max_num_source_images", str(args.sources),
        "--Colite.source_selection_mode", "colmap"]
    fusion_base = [*common_options, "--StereoFusion.max_image_size", str(args.max_image_size),
                   "--StereoFusion.num_threads", "8"]
    selection = root / "selection"
    measure([bins["colite"], "recon_mvs", "--input_path", common / "sparse", "--image_path", common / "images",
        "--output_path", selection, *base], root / "select_sources")
    sources = {key: [] for key in names}
    with (selection / "source_images.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            sources[int(row["target_image_id"])].append(names[int(row["source_image_id"])])
    if any(not values for values in sources.values()):
        raise ValueError("Some reference images have no source views")
    # Explicit lists isolate optimizer behavior from automatic source ranking.
    config = "".join(f"{names[key]}\n{', '.join(values)}\n" for key, values in sources.items())
    (common / "stereo" / "patch-match.cfg").write_text(config)
    report["images"] = len(names)
    dump(root / "report.json", report)
    for repeat in range(1, args.repeats + 1):
        run = {"repeat": repeat, "stages": {}}
        report["runs"].append(run)
        for engine in ("colite", "colmap"):
            work = root / f"repeat_{repeat}" / engine
            shutil.copytree(common, work)
            if engine == "colite":
                command = [bins[engine], "patch_match_stereo", "--workspace_path", work, *base,
                    "--Colite.patch_match_backend", "cuda", "--PatchMatchStereo.gpu_index", "0",
                    "--PatchMatchStereo.num_iterations", "5", "--PatchMatchStereo.window_radius", "5",
                    "--Colite.patch_match_bilateral_ncc", "1", "--Colite.patch_match_dynamic_source_selection", "1",
                    "--Colite.patch_match_directional_hmm", "1", "--PatchMatchStereo.num_samples", "15",
                    "--Colite.patch_match_checkerboard_rounds", "4",
                    "--PatchMatchStereo.geom_consistency", '1', "--Colite.patch_match_geometric_refinement_iterations", "5",
                    "--PatchMatchStereo.geom_consistency_regularizer", "0.3",
                    "--Colite.geometric_max_reprojection_error_pixels", "1", "--Colite.geometric_max_relative_depth_error",
                    "0.01" if args.colite_filter_profile == "strict" else "0",
                    "--Colite.filter_photometric_max_cost", "0.45" if args.colite_filter_profile == "strict" else "-1",
                    "--Colite.filter_geometric_min_num_consistent_sources", "2"]
                command += ["--PatchMatchStereo.filter", "1" if args.colite_filter_profile == "ncc" else "0"]
            else:
                command = [bins[engine], "patch_match_stereo", "--workspace_path", work,
                    "--PatchMatchStereo.gpu_index", "0", "--PatchMatchStereo.num_threads", "8",
                    "--PatchMatchStereo.max_image_size", str(args.max_image_size), "--default_random_seed", "42"]
            run["stages"][engine + "_patch_match"] = measure(command, work / "logs" / "patch_match")
            dump(root / "report.json", report)
        quality_path = root / f"repeat_{repeat}" / "depth_quality.json"
        subprocess.run([sys.executable, str(Path(__file__).with_name("compare_patch_match_outputs.py")),
            "--colite_depth_dir", str(root / f"repeat_{repeat}/colite/stereo/depth_maps"),
            "--colmap_depth_dir", str(root / f"repeat_{repeat}/colmap/stereo/depth_maps"),
            "--colmap_suffix", "geometric", "--model_path", str(common / "sparse"),
            "--output", str(quality_path)], stdout=subprocess.DEVNULL, check=True)
        run["depth_quality"] = json.loads(quality_path.read_text())
        # Each engine consumes both producers' files with identical names/bytes.
        for producer in ("colite", "colmap"):
            produced = root / f"repeat_{repeat}" / producer
            for consumer in ("colite", "colmap"):
                work = root / f"repeat_{repeat}" / f"{producer}_maps_{consumer}_fusion"
                shutil.copytree(common, work)
                for kind in ("depth_maps", "normal_maps"):
                    target = work / "stereo" / kind
                    target.mkdir(exist_ok=True)
                    for name in names.values():
                        source = produced / "stereo" / kind / (name + ".geometric.bin")
                        dest = target / (name + ".geometric.bin")
                        os.link(source, dest)
                if consumer == "colite":
                    command = [bins[consumer], "stereo_fusion", "--workspace_path", work,
                        "--output_path", work / "dense/fused.ply", *fusion_base,
                        "--StereoFusion.min_num_pixels", "5", "--StereoFusion.max_num_pixels", "10000"]
                    cloud = work / "dense" / "fused.ply"
                else:
                    cloud = work / "fused.ply"
                    command = [bins[consumer], "stereo_fusion", "--workspace_path", work, "--input_type", "geometric",
                        "--output_path", cloud, "--StereoFusion.num_threads", "8",
                        "--StereoFusion.max_image_size", str(args.max_image_size)]
                key = f"{producer}_maps_{consumer}_fusion"
                run["stages"][key] = measure(command, work / "logs" / "fusion")
                run["stages"][key]["points"] = ply_count(cloud)
                dump(root / "report.json", report)
        dump(root / "report.json", report)
    print(root / "report.json", flush=True)


if __name__ == "__main__":
    main()
