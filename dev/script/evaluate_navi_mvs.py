#!/usr/bin/env python3
"""Evaluate an archived NAVI MVS run without rerunning or retiming reconstruction."""
import argparse
import hashlib
import json
from pathlib import Path

import trimesh

from navi_mvs_ground_truth import evaluate_scene, save


def validate_run_coverage(report, manifest):
    if set(report['scenes']) != set(manifest['scenes']):
        raise ValueError('Benchmark scene coverage differs from the GT manifest')
    keys = ['colite_' + profile for profile in report['settings']['profiles']] + ['colmap']
    for name, entry in report['scenes'].items():
        if entry['images'] != manifest['scenes'][name] or len(entry['runs']) != report['settings']['repeats']:
            raise ValueError('Incomplete image/repeat coverage: ' + name)
        for run in entry['runs']:
            for key in keys:
                for stage in ('patch_match', 'fusion'):
                    if run['stages'].get(key + '_' + stage, {}).get('returncode') != 0:
                        raise ValueError('Incomplete reconstruction stage: ' + name + '/' + key + '/' + stage)


def evaluate(root, ground_truth):
    root, ground_truth = Path(root), Path(ground_truth)
    report = json.loads((root / 'report.json').read_text())
    manifest_path = ground_truth / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if not manifest['complete'] or manifest['missing']:
        raise ValueError('Ground-truth acquisition incomplete')
    validate_run_coverage(report, manifest)
    for relative, expected in manifest['files'].items():
        path = ground_truth / relative
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected['sha256']:
            raise ValueError('Ground-truth hash mismatch: ' + relative)
    mesh_path = ground_truth / '3d_scan' / (manifest['object_id'] + '.obj')
    mesh = trimesh.load_mesh(mesh_path, process=False, skip_materials=True)
    if not len(mesh.faces):
        raise ValueError('Empty NAVI scan')
    report['scan_sha256'] = hashlib.sha256(mesh_path.read_bytes()).hexdigest()
    report['gt_manifest_sha256'] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    for scene_name, entry in report['scenes'].items():
        destination = root / scene_name
        reference = json.loads((destination / 'input/reference.json').read_text())
        for repeat in entry['runs']:
            runs = {}
            for key in [*['colite_' + profile for profile in report['settings']['profiles']], 'colmap']:
                work = destination / f'repeat_{repeat["repeat"]}' / key
                colite = key.startswith('colite_')
                historical_native = colite and report['settings'].get('dense_map_layout') != 'colmap_phases'
                runs[key] = (work / 'stereo/depth_maps', 'colite' if historical_native else 'colmap',
                             '.bin' if historical_native else '.geometric.bin',
                             work / 'dense/fused.ply' if colite else work / 'fused.ply')
            quality = evaluate_scene(ground_truth / scene_name, reference, runs, mesh,
                                     destination / f'repeat_{repeat["repeat"]}/ground_truth_quality.json')
            repeat['quality'] = {key: value for key, value in quality.items() if key != 'per_image'}
            save(root / 'report.json', report)
            print('EVALUATED', scene_name, repeat['repeat'], flush=True)
    report['complete'] = True
    save(root / 'report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark-root', type=Path, required=True)
    parser.add_argument('--ground-truth-object', type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.benchmark_root, args.ground_truth_object)


if __name__ == '__main__':
    main()
