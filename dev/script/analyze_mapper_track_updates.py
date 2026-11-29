#!/usr/bin/env python3
"""Compare incremental triangulation timing logs and ordered update traces."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def read_trace(path):
    triangulations = []
    updates = []
    create_seconds = update_seconds = total_update_seconds = 0.0
    for line in path.read_text().splitlines():
        if "Triangulation timing:" in line:
            fields = dict(re.findall(r"(\w+)=([^\s]+)", line))
            triangulations.append((int(fields["image"]), int(fields["created"])))
            create_seconds += float(fields["create_seconds"])
            update_seconds += float(fields["update_seconds"])
        elif "Track update timing:" in line:
            fields = dict(re.findall(r"(\w+)=([^\s]+)", line))
            updates.append(tuple(int(fields[key]) for key in
                                 ("image", "matches", "completed", "merged")))
            total_update_seconds += float(fields["seconds"])
    if not triangulations or not updates:
        raise ValueError(f"No triangulation/update trace: {path}")
    metrics = {
        "log_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "triangulation_calls": len(triangulations),
        "track_update_calls": len(updates),
        "match_visits_including_repeats": sum(row[1] for row in updates),
        "completed_observations": sum(row[2] for row in updates),
        "merged_points": sum(row[3] for row in updates),
        "create_seconds": create_seconds,
        "embedded_track_update_seconds": update_seconds,
        "all_track_update_seconds": total_update_seconds,
    }
    return metrics, triangulations, updates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    before, before_tri, before_updates = read_trace(args.before)
    after, after_tri, after_updates = read_trace(args.after)
    result = {
        "before": before, "after": after,
        "ordered_triangulation_trace_identical": before_tri == after_tri,
        "ordered_track_update_trace_identical": before_updates == after_updates,
        "timing_note": "embedded update time is included in all update time; do not add them",
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if before_tri != after_tri or before_updates != after_updates:
        raise ValueError("Ordered operation traces differ; review geometry before accepting")


if __name__ == "__main__":
    main()
