#!/usr/bin/env python3
"""Serial mapper retest using frozen native frontends and aligned recorded options.

Requires Linux, numpy, GNU time and the locally built Colite/COLMAP executables.
Each trial gets fresh storage; analysis and COLMAP TXT conversion follow all
mapper measurements. Existing output directories are never reused or removed.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sqlite3
import statistics
import subprocess

from benchmark_scene_colmap import collect_models, command, digest
from navi_sfm_benchmark import evaluate, read_poses, save


def options(argv):
    excluded = {"--Colite.workspace_path", "--database_path", "--image_path",
                "--output_path", "--Colite.use_position_priors"}
    pairs = list(zip(argv[2::2], argv[3::2]))
    if len(argv[2:]) != 2 * len(pairs):
        raise ValueError("Expected recorded mapper options as key/value pairs")
    return {key: value for key, value in pairs if key not in excluded}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True,
                        help="Original comparison repeat folder containing colite/ and colmap/")
    parser.add_argument("--image-path", type=Path, required=True)
    parser.add_argument("--colite", type=Path, required=True)
    parser.add_argument("--colmap", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args()
    if min(args.repeats, args.timeout) < 1:
        parser.error("repeats and timeout must be positive")
    baseline, images, output = args.baseline.resolve(), args.image_path.resolve(), args.output.resolve()
    recorded = {engine: json.loads((baseline / engine / "report.json").read_text())
                ["stages"]["mapper"]["argv"] for engine in ("colite", "colmap")}
    if options(recorded["colite"]) != options(recorded["colmap"]):
        raise ValueError("Recorded shared mapper options differ")
    if dict(zip(recorded["colite"][2::2], recorded["colite"][3::2])).get(
            "--Colite.use_position_priors") != "0":
        raise ValueError("Position priors must be disabled")
    source = baseline / "colite/workspace"
    files = [source / "cameras.txt", source / "images.tsv",
             *sorted((source / "features").glob("*.bin")),
             source / "matches/raw_matches.tsv", source / "matches/verified_matches.tsv"]
    database = baseline / "colmap/database.db"
    wal = Path(str(database) + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError("Source database has a nonempty WAL; checkpoint it before freezing")
    with sqlite3.connect(database.as_uri() + "?immutable=1", uri=True) as db:
        if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("Source database failed quick_check")
        database_names = {row[0] for row in db.execute("SELECT name FROM images")}
    image_files = sorted(p for p in images.iterdir() if p.suffix.lower() in
                         (".jpg", ".jpeg", ".png", ".tif", ".tiff") and p.is_file())
    names = {p.name for p in image_files}
    workspace_names = {line.split("\t")[2] for line in (source / "images.tsv").read_text().splitlines()
                       if line.strip() and not line.startswith("#")}
    if len(names) < 3 or workspace_names != names or database_names != names:
        raise ValueError("Image inventory differs between frontends and source images")
    sources = {str(p): digest(p) for p in [*files, database, *image_files]}
    output.mkdir(parents=True, exist_ok=False)
    executables = {}
    for engine in ("colite", "colmap"):
        target = output / engine
        shutil.copy2(getattr(args, engine).resolve(), target)
        executables[engine] = target
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", OMP_NUM_THREADS="8",
               OPENBLAS_NUM_THREADS="1", LC_ALL="C", PYTHONDONTWRITEBYTECODE="1")
    env.pop("GLOG_vmodule", None)
    env.pop("GLOG_v", None)
    environment = dict(executables={engine: dict(source=str(getattr(args, engine).resolve()),
                        path=str(path), sha256=digest(path)) for engine, path in executables.items()},
                       overrides={k: env[k] for k in ("QT_QPA_PLATFORM", "OMP_NUM_THREADS",
                                  "OPENBLAS_NUM_THREADS", "LC_ALL", "PYTHONDONTWRITEBYTECODE")},
                       cpu=subprocess.getoutput("lscpu"), gpu=subprocess.getoutput("nvidia-smi"),
                       source_sha256=sources, shared_mapper_options=options(recorded["colite"]))
    save(output / "environment.json", environment)
    report = dict(image_count=len(names), repeats=args.repeats, trials=[], summary={},
                  timing_scope="Fresh native mapper processes, including startup and model I/O; "
                               "serial alternating engine order; conversion/evaluation excluded; not cold-cache",
                  frontend_scope="Same images; each engine reuses its own frozen original frontend",
                  reference_kind="Cross-engine reconstruction consistency, not ground truth",
                  position_priors_used=False)
    for repeat in range(1, args.repeats + 1):
        for engine in (["colite", "colmap"] if repeat % 2 else ["colmap", "colite"]):
            folder = output / f"repeat_{repeat}" / engine
            folder.mkdir(parents=True)
            replacements = {}
            if engine == "colite":
                workspace = folder / "workspace"
                for path in files:
                    target = workspace / path.relative_to(source)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        os.link(path, target)
                    except OSError:
                        shutil.copy2(path, target)
                replacements["--Colite.workspace_path"] = str(workspace)
            else:
                shutil.copy2(database, folder / "database.db")
                (folder / "sparse").mkdir()
                replacements.update({"--database_path": str(folder / "database.db"),
                                     "--image_path": str(images), "--output_path": str(folder / "sparse")})
            argv = [str(executables[engine]), "mapper"]
            for key, value in zip(recorded[engine][2::2], recorded[engine][3::2]):
                argv.extend((key, replacements.get(key, value)))
            print(f"START repeat={repeat} engine={engine}", flush=True)
            result = command(folder, "mapper", argv, env, args.timeout)
            resources = result["resources"]
            trial = dict(engine=engine, repeat=repeat, mapper=result,
                         peak_rss_mib=float(resources.get("Maximum resident set size (kbytes)", 0)) / 1024,
                         cpu_seconds=sum(float(resources.get(k, 0)) for k in
                                         ("User time (seconds)", "System time (seconds)")))
            report["trials"].append(trial)
            save(folder / "report.json", trial)
            save(output / "report.json", report)
            if result["returncode"] != 0:
                raise RuntimeError(f"Mapper failed: {folder}")
    # Analysis/conversion cannot overlap or inflate any mapper measurement.
    for trial in report["trials"]:
        folder = output / f"repeat_{trial['repeat']}" / trial["engine"]
        models, union = collect_models(trial["engine"], folder, executables["colmap"],
                                      env, args.timeout, names)
        if not models:
            raise RuntimeError(f"No exported model: {folder}")
        trial.update(exported_models=models, registered_image_union=union, model=models[0]["model"])
        trial["txt_conversion_seconds"] = sum(json.loads(path.read_text())["wall_seconds"]
                                              for path in folder.glob("convert_*.json"))
        trial["mapper_with_txt_seconds"] = trial["mapper"]["wall_seconds"] + trial["txt_conversion_seconds"]
        if trial["engine"] == "colmap":
            trial["database_unchanged"] = digest(folder / "database.db") == sources[str(database)]
        save(folder / "report.json", trial)
        save(output / "report.json", report)
    for repeat in range(1, args.repeats + 1):
        trials = {t["engine"]: t for t in report["trials"] if t["repeat"] == repeat}
        poses = {e: read_poses(Path(t["exported_models"][0]["path"])) for e, t in trials.items()}
        reference = dict(images={n: dict(rotation=r.tolist(), center=c.tolist())
                                 for n, (r, c) in poses["colmap"].items()})
        comparison = evaluate(reference, poses["colite"])
        comparison["reference_kind"] = report["reference_kind"]
        save(output / f"repeat_{repeat}" / "pose_consistency.json", comparison)
    for engine in executables:
        trials = [t for t in report["trials"] if t["engine"] == engine]
        report["summary"][engine] = dict(
            successful_runs=len(trials), full_registration_runs=sum(t["model"]["images"] == len(names) for t in trials),
            mapper_seconds_median=statistics.median(t["mapper"]["wall_seconds"] for t in trials),
            mapper_with_txt_seconds_median=statistics.median(t["mapper_with_txt_seconds"] for t in trials),
            peak_rss_mib_median=statistics.median(t["peak_rss_mib"] for t in trials),
            cpu_seconds_median=statistics.median(t["cpu_seconds"] for t in trials),
            model_medians={key: statistics.median(t["model"][key] for t in trials)
                           for key in trials[0]["model"] if trials[0]["model"][key] is not None})
    report["source_unchanged"] = all(digest(Path(p)) == sha for p, sha in sources.items())
    report["executables_unchanged"] = all(digest(p) == environment["executables"][e]["sha256"]
                                          for e, p in executables.items())
    save(output / "report.json", report)
    if not report["source_unchanged"] or not report["executables_unchanged"]:
        raise RuntimeError("Frozen inputs or executables changed")
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
