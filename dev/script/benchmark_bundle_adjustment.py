#!/usr/bin/env python3
"""Rerun mapping from immutable file-workspace features and matches."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

from benchmark_sfm import model_stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--colite", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verbose-ba", action="store_true")
    parser.add_argument("--reference-model", type=Path,
                        help="Compare residuals on identical image/feature observations")
    parser.add_argument("--mapper-args", nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args()
    source = args.workspace.resolve()
    target = args.output.resolve()
    target.mkdir(parents=True, exist_ok=False)
    workspace = target / "workspace"
    workspace.mkdir()
    files = [source / "cameras.txt", source / "images.tsv",
             *sorted((source / "features").glob("*.bin")),
             source / "matches/raw_matches.tsv",
             source / "matches/verified_matches.tsv"]
    digest = hashlib.sha256()
    for item in files:
        relative = item.relative_to(source)
        digest.update(str(relative).encode())
        digest.update(hashlib.sha256(item.read_bytes()).digest())
        destination = workspace / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(item, destination)
        except OSError:
            shutil.copyfile(item, destination)
    executable = args.colite.resolve()
    argv = [str(executable), "mapper", "--Colite.workspace_path",
            str(workspace), *args.mapper_args]
    if args.verbose_ba:
        argv += ["--log_level", "1"]
    report = {"executable": str(executable),
              "executable_sha256": hashlib.sha256(executable.read_bytes()).hexdigest(),
              "source": str(source), "frontend_sha256": digest.hexdigest(),
              "argv": argv}
    environment = dict(os.environ)
    started = time.perf_counter()
    with (target / "stdout.log").open("w") as stdout, (target / "stderr.log").open("w") as stderr:
        process = subprocess.run(argv, stdout=stdout, stderr=stderr, env=environment)
    report.update(returncode=process.returncode, wall_seconds=time.perf_counter() - started)
    log = (target / "stderr.log").read_text()
    report["linear_solver_warnings"] = log.count("Linear solver failure")
    report["evaluation_failures"] = log.count("Residual and Jacobian evaluation failed")
    if process.returncode == 0:
        observations = {}
        report["model"] = model_stats(workspace / "sparse", observations)
        if args.reference_model:
            before = {}
            model_stats(args.reference_model.resolve(), before)
            common = sorted(before.keys() & observations.keys())
            report["common_observations"] = {
                "count": len(common), "before_count": len(before),
                "retention_ratio": len(common) / len(before) if before else 0,
                "before_mean": float(np.mean([before[key] for key in common])) if common else None,
                "after_mean": float(np.mean([observations[key] for key in common])) if common else None,
                "before_p95": float(np.percentile([before[key] for key in common], 95)) if common else None,
                "after_p95": float(np.percentile([observations[key] for key in common], 95)) if common else None,
            }
    (target / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    if process.returncode:
        raise SystemExit(process.returncode)


if __name__ == "__main__":
    main()
