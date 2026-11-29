#!/usr/bin/env python3
"""Evaluate frontend reference-epipolar consistency and registration support.

NAVI's annotated pinhole camera is an imperfect reference. These distances are
diagnostic proxies, not descriptor precision/recall or exact match labels.
Reference data is read only after reconstruction and never fed to either engine.
"""
import argparse
from contextlib import closing
from collections import defaultdict
import json
from pathlib import Path
import sqlite3

import numpy as np

from _project_paths import add_release_scripts

add_release_scripts()
from analyze_sfm_geometric_merges import read_model
from navi_sfm_benchmark import save

# Match TwoViewGeometry::HasUsableCorrespondences: watermark and rig-only
# configurations do not participate in the supported single-camera mapper.
RECONSTRUCTION_CONFIGS = (2, 3, 4, 5, 6, 8)


def fundamental(first, second):
    r1, r2 = np.asarray(first['rotation']), np.asarray(second['rotation'])
    t1, t2 = np.asarray(first['translation']), np.asarray(second['translation'])
    r, t = r2 @ r1.T, t2-r2 @ r1.T @ t1
    if np.linalg.norm(t) <= 1e-12:
        return None
    cross = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    def intrinsic(record):
        return np.array([[record['focal'], 0, record['width']//2],
                         [0, record['focal'], record['height']//2], [0, 0, 1]])
    f = np.linalg.inv(intrinsic(second)).T @ cross @ r @ np.linalg.inv(intrinsic(first))
    return f / np.linalg.norm(f)


def sampson_distance(f, first, second):
    a, b = np.column_stack((first, np.ones(len(first)))), np.column_stack((second, np.ones(len(second))))
    fa, ftb = a @ f.T, b @ f
    numerator = np.abs(np.sum(b*fa, axis=1))
    denominator = np.sqrt(np.sum(fa[:, :2]**2, axis=1)+np.sum(ftb[:, :2]**2, axis=1))
    return np.divide(numerator, denominator, out=np.full(len(first), np.inf), where=denominator > 1e-15)


def workspace_frontend(workspace):
    from colite_workspace_features import read_feature
    names = {int(f[0]): f[2] for line in (workspace/'images.tsv').read_text().splitlines()
             if line and not line.startswith('#') for f in [line.split('\t')]}
    xy = {}
    for image_id in names:
        xy[image_id] = read_feature(workspace/'features'/f'{image_id}.bin')['keypoints'][:, :2].copy()
    pairs = {}
    for stage in ['raw', 'verified']:
        grouped = defaultdict(list)
        for line in (workspace/'matches'/f'{stage}_matches.tsv').read_text().splitlines():
            if not line or line.startswith('#'):
                continue
            fields = line.split()
            if stage == 'verified' and int(fields[2]) not in RECONSTRUCTION_CONFIGS:
                continue
            a, b, ia, ib = int(fields[0]), int(fields[1]), int(fields[-2]), int(fields[-1])
            if ia < 0 or ib < 0:
                continue  # Empty-pair sentinel rows.
            grouped[(a,b)].append((ia,ib))
        pairs[stage] = {key: np.asarray(value, dtype=int) for key, value in grouped.items()}
    return names, xy, pairs


def database_frontend(database):
    with closing(sqlite3.connect(Path(database).resolve().as_uri() + '?mode=ro', uri=True)) as db:
        names = dict(db.execute('SELECT image_id,name FROM images'))
        xy = {image_id: np.frombuffer(data or b'', '<f4').reshape(rows, cols)[:, :2].copy()
              for image_id, rows, cols, data in db.execute('SELECT image_id,rows,cols,data FROM keypoints')}
        pairs = {}
        for stage, table in [('raw','matches'), ('verified','two_view_geometries')]:
            suffix = ' AND config IN (' + ','.join(map(str, RECONSTRUCTION_CONFIGS)) + ')' if stage == 'verified' else ''
            pairs[stage] = {}
            for pair_id, rows, cols, blob in db.execute(f'SELECT pair_id,rows,cols,data FROM {table} WHERE rows>0'+suffix):
                second = pair_id % 2147483647
                first = (pair_id-second)//2147483647
                pairs[stage][(first,second)] = np.frombuffer(blob, '<u4').reshape(rows,cols).astype(int)
    return names, xy, pairs


def summarize(errors):
    errors = np.asarray(errors)
    finite = errors[np.isfinite(errors)]
    return dict(matches=len(errors), finite_errors=len(finite),
                median_px=float(np.median(finite)) if len(finite) else None,
                fraction_within_px={str(t): float(np.count_nonzero(errors<=t)/len(errors)) if len(errors) else None
                                    for t in [2,4,8,16]})


def analyze(frontend, reference, model):
    names, xy, stages = frontend
    _, images, points = read_model(model) if model is not None else ({}, {}, {})
    if not set(images).issubset(names):
        raise ValueError('Model and frontend image IDs disagree')
    owners = {(image,idx): point for point, (_,track) in points.items() for image,idx in track}
    truth = reference['images']
    profiles = {image_id: dict(name=name, features=len(xy[image_id]), registered=image_id in images,
                verified_neighbors=0, registered_neighbors=0, correspondences_to_registered=0,
                reference_consistent8_to_registered=0) for image_id,name in names.items()}
    visible = defaultdict(set)
    result = dict(stages={}, images=[])
    for stage, pairs in stages.items():
        errors_all, pair_reports = [], []
        for (a,b), matches in sorted(pairs.items()):
            if np.any(matches[:,0]>=len(xy[a])) or np.any(matches[:,1]>=len(xy[b])) or np.any(matches<0):
                raise ValueError('Out-of-range match index')
            f = fundamental(truth[names[a]], truth[names[b]])
            if f is None:
                continue
            error = sampson_distance(f, xy[a][matches[:,0]], xy[b][matches[:,1]])
            errors_all.extend(error.tolist())
            pair_reports.append(dict(first=names[a],second=names[b],**summarize(error)))
            if stage != 'verified' or len(matches)<15:
                continue
            for target, neighbor, ti, ni in [(a,b,matches[:,0],matches[:,1]), (b,a,matches[:,1],matches[:,0])]:
                profile = profiles[target]
                profile['verified_neighbors'] += 1
                if neighbor not in images:
                    continue
                profile['registered_neighbors'] += 1
                profile['correspondences_to_registered'] += len(matches)
                profile['reference_consistent8_to_registered'] += int(np.count_nonzero(error<=8))
                for target_idx, neighbor_idx in zip(ti,ni):
                    if (neighbor,int(neighbor_idx)) in owners:
                        visible[target].add(int(target_idx))
        result['stages'][stage] = dict(**summarize(errors_all), pairs=pair_reports)
    for image_id, profile in profiles.items():
        profile['visible_2d_with_existing_3d'] = len(visible[image_id])
        result['images'].append(profile)
    result['images'].sort(key=lambda item:item['name'])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark-root',type=Path,required=True)
    parser.add_argument('--prepared-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    report = json.loads((args.benchmark_root/'report.json').read_text())
    result = dict(reference_role='evaluation only; annotated pinhole epipolar consistency is not exact match ground truth', scenes={})
    for trial in report['trials']:
        if trial['repeat'] != 1:
            continue
        scene, engine = trial['scene'], trial['engine']
        folder = args.benchmark_root/scene/'repeat_1'/engine
        frontend = database_frontend(folder/'database.db') if engine=='colmap' else workspace_frontend(folder/'workspace')
        model = Path(trial['exported_models'][0]['path']) if trial['exported_models'] else None
        reference = json.loads((args.prepared_root/scene/'reference/reference.json').read_text())
        result['scenes'].setdefault(scene,{})[engine] = analyze(frontend,reference,model)
    save(args.output,result)


if __name__=='__main__':
    main()
