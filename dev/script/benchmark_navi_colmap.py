#!/usr/bin/env python3
"""Run fresh, serial Colite/COLMAP NAVI trials against evaluation-only poses."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

from _project_paths import RELEASE_SCRIPTS
from benchmark_sfm import database_stats, model_stats, workspace_stats
from navi_sfm_benchmark import evaluate, read_poses, save


def command(output, name, argv, env):
    argv = [str(v) for v in argv]
    started = time.perf_counter()
    timed_out = False
    with (output / f"{name}.stdout.log").open("w") as stdout, (output / f"{name}.stderr.log").open("w") as stderr:
        try:
            code = subprocess.run(argv, env=env, stdout=stdout, stderr=stderr, timeout=600).returncode
        except subprocess.TimeoutExpired:
            code, timed_out = None, True
    record = dict(argv=argv, returncode=code, timed_out=timed_out,
                  wall_seconds=time.perf_counter() - started)
    save(output / f"{name}.json", record)
    return record


def sfm_arguments(image_path, max_size):
    """Shared explicit settings for NAVI and larger scene comparisons."""
    feature = ["--image_path", image_path, "--ImageReader.single_camera", "1",
               "--ImageReader.camera_model", "SIMPLE_RADIAL", "--FeatureExtraction.use_gpu", "1",
               "--FeatureExtraction.gpu_index", "0", "--FeatureExtraction.num_threads", "8",
               "--FeatureExtraction.max_image_size", str(max_size), "--SiftExtraction.max_num_features", "8192"]
    matching = ["--FeatureMatching.use_gpu", "1", "--FeatureMatching.gpu_index", "0",
                "--FeatureMatching.num_threads", "8", "--FeatureMatching.guided_matching", "1",
                "--SiftMatching.max_ratio", "0.8", "--SiftMatching.max_distance", "0.7",
                "--SiftMatching.cross_check", "1", "--TwoViewGeometry.min_num_inliers", "15",
                "--TwoViewGeometry.max_error", "4"]
    mapping = ["--Mapper.min_model_size", "10", "--Mapper.multiple_models", "1",
               "--Mapper.ba_refine_focal_length", "1", "--Mapper.ba_refine_principal_point", "0",
               "--Mapper.ba_refine_extra_params", "1", "--Mapper.init_min_num_inliers", "100",
               "--Mapper.init_min_tri_angle", "16", "--Mapper.abs_pose_max_error", "12",
               "--Mapper.abs_pose_min_num_inliers", "30", "--Mapper.abs_pose_min_inlier_ratio", "0.25",
               "--Mapper.filter_max_reproj_error", "4", "--Mapper.filter_min_tri_angle", "1.5",
               "--Mapper.ba_global_max_refinements", "5", "--Mapper.ba_global_max_refinement_change", "0.0005"]
    return feature, matching, mapping


def trial(engine, executable, colmap, prepared, output, env, max_size):
    output.mkdir(parents=True, exist_ok=False)
    image_path, workspace, database = prepared / "images", output / "workspace", output / "database.db"
    feature, matching, mapping = sfm_arguments(image_path, max_size)
    if engine == "colmap":
        # Colite always estimates relative poses during geometry verification.
        matching += ["--TwoViewGeometry.compute_relative_pose", "1", "--TwoViewGeometry.random_seed", "0"]
        storage = ["--database_path", database]
        sparse = output / "sparse"
        sparse.mkdir()
        mapping += ["--image_path", image_path, "--output_path", sparse]
    else:
        storage = ["--Colite.workspace_path", workspace]
        matching += ["--Colite.guided_match_ratio", "0.8"]
    report = dict(engine=engine, stages={}, reference_used_for_reconstruction=False)
    for stage, module, args in [("extract", "feature_extractor", feature),
                                ("match", "exhaustive_matcher", matching), ("mapper", "mapper", mapping)]:
        record = command(output, stage, [executable, module, *storage, *args], env)
        report["stages"][stage] = record
        save(output / "report.json", report)
        print(engine, prepared.name, stage, record["returncode"], round(record["wall_seconds"], 3), flush=True)
        if record["returncode"] != 0:
            break
    if report["stages"].get("match", {}).get("returncode") == 0:
        report["frontend"] = database_stats(database) if engine == "colmap" else workspace_stats(workspace)
    models = []
    if engine == "colmap":
        for model in sorted(sparse.iterdir()):
            if not (model / "images.bin").is_file():
                continue
            text = output / "txt" / model.name
            text.mkdir(parents=True)
            conversion = command(output, f"convert_{model.name}", [colmap, "model_converter",
                                 "--input_path", model, "--output_path", text, "--output_type", "TXT"], env)
            if conversion["returncode"] != 0:
                raise RuntimeError(f"Model conversion failed: {model}")
            models.append(text)
    elif (workspace / "sparse/images.txt").is_file():
        models = sorted(path for path in (workspace / "sparse/models").glob("*")
                        if (path / "images.txt").is_file()) or [workspace / "sparse"]
        report["model_manifest"] = (workspace / "sparse/models.txt").read_text() if (workspace / "sparse/models.txt").is_file() else None
    poses = [(path, read_poses(path)) for path in models]
    poses.sort(key=lambda pair: (-len(pair[1]), str(pair[0])))
    reference = json.loads((prepared / "reference/reference.json").read_text())
    report["exported_models"] = [dict(path=str(path), registered_images=len(value),
                                     poses=evaluate(reference, value), model=model_stats(path)) for path, value in poses]
    report["exported_registered_image_union"] = len(set().union(*(set(value) for _, value in poses))) if poses else 0
    report["candidate_scope"] = "largest_exported_primary_model"
    report["poses"] = evaluate(reference, poses[0][1] if poses else {})
    if poses:
        report["model"] = model_stats(poses[0][0])
    report["reconstruction_success"] = bool(poses)
    report["pipeline_returncode"] = report["stages"][stage]["returncode"]
    report["pipeline_wall_seconds"] = sum(v["wall_seconds"] for v in report["stages"].values())
    save(output / "report.json", report)
    return report


def controlled_trial(executable, prepared, source, output, env, source_engine):
    """Use verified frontend data, never reconstructed or annotated poses."""
    output.mkdir(parents=True, exist_ok=False)
    workspace = output / "workspace"
    converter = RELEASE_SCRIPTS / "convert_colmap_database_to_colite_workspace.py"
    records = {}
    if source_engine == "colmap":
        records["import"] = command(output, "import", [sys.executable, converter, "--database_path", source / "database.db",
                                    "--image_path", prepared / "images", "--output_path", workspace,
                                    "--compute_pair_angles"], env)
        if records["import"]["returncode"] != 0:
            raise RuntimeError(f"Frontend import failed: {output}")
    else:
        shutil.copytree(source / "workspace", workspace, ignore=shutil.ignore_patterns("sparse", "cache"))
    result = dict(stages=records, source_frontend=str(source), source_engine=source_engine,
                  input_file_sha256={str(path.relative_to(workspace)): hashlib.sha256(path.read_bytes()).hexdigest()
                                     for path in workspace.rglob("*") if path.is_file()},
                  final_or_reference_poses_imported=False, conditions={})
    # This smaller threshold is explicitly diagnostic; never replaces the default result.
    for label, minimum in [("default", 10), ("retain_small_diagnostic", 2)]:
        records[label] = command(output, label, [executable, "mapper", "--Colite.workspace_path", workspace,
                                  "--Mapper.min_model_size", str(minimum), "--log_level", "1"], env)
        model = workspace / "sparse"
        poses = read_poses(model) if records[label]["returncode"] == 0 else {}
        condition = dict(poses=evaluate(json.loads((prepared / "reference/reference.json").read_text()), poses),
                         min_model_size=minimum)
        if poses:
            condition["model"] = model_stats(model)
        result["conditions"][label] = condition
        save(output / "report.json", result)
        print("controlled", prepared.name, label, condition["poses"]["registered_images"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--colite", type=Path, required=True)
    parser.add_argument("--colmap", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-image-size", type=int, default=1600)
    parser.add_argument("--controlled-from", type=Path,
                        help="Only run Colite mapper on repeat_1 frontend from an existing baseline")
    parser.add_argument("--controlled-source-engine", choices=["colmap", "colite"], default="colmap")
    args = parser.parse_args()
    if args.repeats < 1 or args.max_image_size < 1:
        parser.error("repeats and max-image-size must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    executables = {key: value.resolve() for key, value in [("colite", args.colite), ("colmap", args.colmap)]}
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="8")
    scenes = sorted(path for path in args.prepared_root.resolve().iterdir() if (path / "reference/reference.json").is_file())
    if not scenes:
        raise ValueError("No prepared scenes")
    report = dict(repeats=args.repeats, trials=[], summary={}, max_image_size=args.max_image_size,
                  timing_scope="serial fresh pipeline; includes process startup and I/O; excludes conversion/evaluation",
                  annotation_use="evaluation only; no reference poses or focal lengths in commands")
    environment = dict(executables={key: dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                                   for key, path in executables.items()},
                       gpu=subprocess.getoutput("nvidia-smi"), cpu=subprocess.getoutput("lscpu"),
                       overrides={key: env[key] for key in ["QT_QPA_PLATFORM", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"]})
    environment["versions"] = {key: subprocess.run([str(path), "-h"], capture_output=True, text=True).stdout.splitlines()[:3]
                               for key, path in executables.items()}
    environment["input_references"] = {scene.name: json.loads((scene / "reference/reference.json").read_text()) for scene in scenes}
    # Verify that every engine receives the exact images recorded by prepare.
    for scene in scenes:
        for name, record in environment["input_references"][scene.name]["images"].items():
            if hashlib.sha256((scene / "images" / name).read_bytes()).hexdigest() != record["image_sha256"]:
                raise ValueError(f"Image changed: {scene / 'images' / name}")
    save(output / "environment.json", environment)
    if args.controlled_from:
        source_root = args.controlled_from.resolve()
        baseline = json.loads((source_root / "environment.json").read_text())
        if baseline["executables"] != environment["executables"]:
            raise ValueError("Controlled executables differ from the baseline")
        for scene in scenes:
            if baseline["input_references"][scene.name] != environment["input_references"][scene.name]:
                raise ValueError(f"Controlled reference/image manifest differs: {scene.name}")
        report["controlled"] = {scene.name: controlled_trial(executables["colite"], scene,
                                  source_root / scene.name / "repeat_1" / args.controlled_source_engine,
                                  output / scene.name, env, args.controlled_source_engine)
                                for scene in scenes}
        save(output / "report.json", report)
        return
    for repeat in range(args.repeats):
        for idx, scene in enumerate(scenes):
            order = ["colite", "colmap"] if (repeat + idx) % 2 == 0 else ["colmap", "colite"]
            for engine in order:
                result = trial(engine, executables[engine], executables["colmap"], scene,
                               output / scene.name / f"repeat_{repeat + 1}" / engine, env, args.max_image_size)
                report["trials"].append(dict(scene=scene.name, repeat=repeat + 1, **result))
                save(output / "report.json", report)
    for scene in scenes:
        report["summary"][scene.name] = {}
        for engine in executables:
            trials = [v for v in report["trials"] if v["scene"] == scene.name and v["engine"] == engine]
            complete = [v for v in trials if v["reconstruction_success"] and v["pipeline_returncode"] == 0]
            times = [v["pipeline_wall_seconds"] for v in complete]
            report["summary"][scene.name][engine] = dict(
                exported_nonempty_runs=len(complete),
                full_registration_runs=sum(v["poses"]["registered_images"] == v["poses"]["expected_images"] for v in complete),
                registered_images=[v["poses"]["registered_images"] for v in trials],
                pair_accuracy_10=[v["poses"]["pair_accuracy"]["10"] for v in trials],
                completed_pipeline_seconds_median=statistics.median(times) if times else None,
                stage_seconds_median={stage: statistics.median([v["stages"][stage]["wall_seconds"] for v in trials if stage in v["stages"]])
                                      for stage in ["extract", "match", "mapper"]})
    save(output / "report.json", report)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
