#!/usr/bin/env python3
"""Check serial benchmark_scene_colmap results against SfM resource targets.

Uses medians of native process wall time and per-run peak RSS, including
startup, I/O and shutdown. This gate does not replace geometric quality checks.
"""
import argparse
import json
import math
from pathlib import Path
import statistics


STAGES = ("extract", "match", "mapper")
ENGINES = ("colite", "colmap")


def positive(value, name):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"Expected a finite positive {name}: {value!r}")
    return number


def evaluate(report, max_memory_ratio=1.5, max_time_ratio=1.0, min_repeats=3):
    positive(max_memory_ratio, "memory ratio")
    positive(max_time_ratio, "time ratio")
    if min_repeats < 1:
        raise ValueError("min_repeats must be positive")
    image_count = positive(report["image_count"], "image count")
    trials = {engine: [row for row in report["trials"] if row["engine"] == engine]
              for engine in ENGINES}
    repeats = {}
    for engine, rows in trials.items():
        repeats[engine] = {row["repeat"] for row in rows}
        if len(rows) < min_repeats or len(rows) != len(repeats[engine]):
            raise ValueError(f"Expected at least {min_repeats} distinct {engine} trials")
        for row in rows:
            if row["pipeline_returncode"] != 0:
                raise ValueError(f"Failed {engine} pipeline, repeat {row['repeat']}")
            for stage in STAGES:
                value = row["stages"][stage]
                if value["returncode"] != 0 or value.get("timed_out", False):
                    raise ValueError(f"Failed {engine} {stage}, repeat {row['repeat']}")
                positive(value["wall_seconds"], "wall time")
                positive(value["resources"]["Maximum resident set size (kbytes)"], "peak RSS")
    if repeats["colite"] != repeats["colmap"]:
        raise ValueError("Engines must have the same repeat IDs")

    def summarize(rows, stage):
        seconds, rss = [], []
        for row in rows:
            values = [row["stages"][stage]] if stage != "pipeline" else list(
                row["stages"][key] for key in STAGES)
            seconds.append(sum(float(value["wall_seconds"]) for value in values))
            rss.append(max(float(value["resources"]["Maximum resident set size (kbytes)"])
                           for value in values) / 1024)
        return {"seconds_median": statistics.median(seconds),
                "peak_rss_mib_median": statistics.median(rss),
                "seconds": seconds, "peak_rss_mib": rss,
                "worst_peak_rss_mib": max(rss)}

    result = {"image_count": image_count, "repeats": len(repeats["colite"]),
              "targets": {"max_memory_ratio": max_memory_ratio,
                          "max_time_ratio": max_time_ratio, "min_repeats": min_repeats},
              "scope": "Native process startup, I/O and shutdown included; per-stage medians; "
                       "pipeline time is the sum of its three stages in each trial",
              "geometric_quality_checked": False, "stages": {}}
    for stage in (*STAGES, "pipeline"):
        values = {engine: summarize(rows, stage) for engine, rows in trials.items()}
        memory_ratio = values["colite"]["peak_rss_mib_median"] / values["colmap"]["peak_rss_mib_median"]
        time_ratio = values["colite"]["seconds_median"] / values["colmap"]["seconds_median"]
        result["stages"][stage] = dict(values, memory_ratio=memory_ratio, time_ratio=time_ratio,
            memory_pass=memory_ratio <= max_memory_ratio, time_pass=time_ratio <= max_time_ratio)
    result["full_registration"] = {
        engine: all(row["registered_images"] == image_count for row in rows)
        for engine, rows in trials.items()}
    result["accepted"] = all(result["full_registration"].values()) and all(
        row["memory_pass"] and row["time_pass"] for row in result["stages"].values())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=Path, nargs="+", required=True,
                        help="Completed benchmark directories containing report.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-memory-ratio", type=float, default=1.5)
    parser.add_argument("--max-time-ratio", type=float, default=1.0)
    parser.add_argument("--min-repeats", type=int, default=3)
    args = parser.parse_args()
    results = []
    for benchmark in args.benchmarks:
        try:
            result = evaluate(json.loads((benchmark / "report.json").read_text()),
                              args.max_memory_ratio, args.max_time_ratio, args.min_repeats)
        except (KeyError, TypeError, ValueError) as error:
            result = {"accepted": False, "validation_error": str(error)}
        results.append(dict(result, benchmark=str(benchmark.resolve())))
    output = {"accepted": all(row["accepted"] for row in results), "benchmarks": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    for row in results:
        print(f"{'PASS' if row['accepted'] else 'FAIL'} {row['benchmark']}")
    return 0 if output["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
