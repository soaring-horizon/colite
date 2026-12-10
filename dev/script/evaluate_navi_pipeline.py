#!/usr/bin/env python3
"""Evaluate estimated-camera SfM/MVS in NAVI coordinates, without ICP.

The default alignment is a positive Sim(3) fitted to camera centers. An explicit
diagnostic mode uses camera orientations for its single global rotation, then
fits scale and translation to centers. Neither mode fits the object surface.
GT foreground surface samples are projected into each estimated dense camera;
depth errors include the reconstruction's pose/intrinsic errors. Missing views
remain in the recall denominator. This differs from fixed-camera pixel tests.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from compare_patch_match_outputs import quantiles, read_colmap
from navi_sfm_benchmark import rotation, angle
from navi_mvs_ground_truth import (records_for, read_truth, read_cloud, cloud_metrics,
    sample_mesh, visible_samples, closest_distances, save)


def camera_alignment(source, target):
    """Map estimated world points to GT world: s * points @ R.T + t."""
    source, target = np.asarray(source, float), np.asarray(target, float)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3 or len(source) < 3:
        raise ValueError('At least three corresponding camera centers are required')
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError('Non-finite camera centers')
    x, y = source - source.mean(0), target - target.mean(0)
    u, singular, vt = np.linalg.svd(x.T @ y)
    if singular[0] <= 0 or singular[1] <= singular[0] * 1e-12:
        raise ValueError('Camera-center alignment is degenerate')
    correction = np.diag([1., 1., np.linalg.det(vt.T @ u.T)])
    r = vt.T @ correction @ u.T
    scale = float(np.sum(singular * np.diag(correction)) / np.sum(x * x))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid similarity scale')
    t = target.mean(0) - scale * r @ source.mean(0)
    residuals = np.linalg.norm(scale * source @ r.T + t - target, axis=1)
    return dict(scale=scale, rotation=r, translation=t, center_errors=residuals)


def pose_alignment(source, target, source_rotations, target_rotations):
    """Use camera orientation correspondences to constrain the world rotation.

    World-to-camera rotations satisfy R_gt * R_world = R_est. The proper polar
    mean of R_gt.T * R_est estimates one global R_world. Centers still determine
    the positive scale and translation; no per-camera or surface fit is made.
    This also works with collinear centers, where center-only rotation is not
    identifiable. It is an explicitly separate diagnostic, not an auto fallback.
    """
    source, target = np.asarray(source, float), np.asarray(target, float)
    rotations = [np.asarray(values, float) for values in (source_rotations, target_rotations)]
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3 or len(source) < 2:
        raise ValueError('At least two corresponding camera poses are required')
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError('Non-finite camera centers')
    for values in rotations:
        if (values.shape != (len(source), 3, 3) or not np.isfinite(values).all() or
                not np.allclose(values @ values.transpose(0, 2, 1), np.eye(3), rtol=0, atol=1e-6) or
                np.any(np.linalg.det(values) <= 0)):
            raise ValueError('Expected corresponding proper camera rotations')
    relative = rotations[1].transpose(0, 2, 1) @ rotations[0]
    u, _, vt = np.linalg.svd(relative.sum(0))
    r = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
    x, y = source - source.mean(0), target - target.mean(0)
    variance = float(np.sum(x * x))
    if variance <= 0: raise ValueError('Camera centers have no baseline')
    scale = float(np.sum((x @ r.T) * y) / variance)
    if not np.isfinite(scale) or scale <= 0: raise ValueError('Invalid similarity scale')
    t = target.mean(0) - scale * r @ source.mean(0)
    errors = np.linalg.norm(scale * source @ r.T + t - target, axis=1)
    return dict(scale=scale, rotation=r, translation=t, center_errors=errors)


def alignment_diagnostics(transform, source, target, source_rotations, target_rotations):
    source, target = np.asarray(source, float), np.asarray(target, float)
    baseline = float(np.max(np.linalg.norm(target[:, None] - target[None, :], axis=-1)))
    errors = [angle((a @ transform['rotation'].T) @ b.T)
              for a, b in zip(source_rotations, target_rotations)]
    return dict(common_cameras=len(source), common_gt_baseline=baseline,
        center_singular_values={name: np.linalg.svd(values-values.mean(0), compute_uv=False).tolist()
                                for name, values in [('estimated', source), ('GT', target)]},
        center_rmse_over_common_baseline=float(np.sqrt(np.mean(transform['center_errors']**2)) / baseline),
        camera_rotation_error_deg=quantiles(errors))


def dense_model(path):
    cameras, images = {}, {}
    with (Path(path) / 'cameras.txt').open() as stream:
        for line in stream:
            if not line.strip() or line.startswith('#'): continue
            row = line.split()
            model, width, height = row[1], int(row[2]), int(row[3])
            p = np.asarray(row[4:], float)
            if model == 'PINHOLE' and len(p) == 4:
                k = p
            elif model == 'SIMPLE_PINHOLE' and len(p) == 3:
                k = p[[0, 0, 1, 2]]
            else:
                raise ValueError('Dense evaluation requires an undistorted pinhole camera')
            if width <= 0 or height <= 0 or not np.isfinite(k).all() or np.any(k[:2] <= 0):
                raise ValueError('Invalid dense camera')
            cameras[int(row[0])] = dict(width=width, height=height, intrinsics=k)
    with (Path(path) / 'images.txt').open() as stream:
        while True:
            line = stream.readline()
            if not line: break
            if not line.strip() or line.startswith('#'): continue
            row = line.split(maxsplit=9)
            if len(row) != 10: raise ValueError('Invalid dense image record')
            name = row[9].strip()
            if name in images: raise ValueError('Duplicate dense image name')
            r, t = rotation([float(v) for v in row[1:5]]), np.asarray(row[5:8], float)
            if not np.isfinite(t).all(): raise ValueError('Non-finite image translation')
            images[name] = dict(cameras[int(row[8])], rotation=r, translation=t, center=-r.T @ t)
            if stream.readline() == '': raise ValueError('Truncated dense image observations')
    return images


def surface_points(record, depth):
    h, w = depth.shape
    oh, ow = record['image_size']
    # read_truth selects these exact original pixels. Back-project their actual
    # coordinates, rather than pretending the selected depths lie on a resized
    # camera grid (which shifts the surface by up to half a sampling interval).
    rows = np.minimum(((np.arange(h) + .5) * oh / h).astype(int), oh - 1)
    cols = np.minimum(((np.arange(w) + .5) * ow / w).astype(int), ow - 1)
    xs, ys = np.meshgrid(cols, rows)
    focal = float(record['camera']['focal_length'])
    local = np.stack([(xs - ow // 2) / focal,
                      (ys - oh // 2) / focal, np.ones_like(xs)], axis=-1) * depth[..., None]
    return (local - np.asarray(record['camera']['t'])) @ rotation(record['camera']['q'])


def reprojected_errors(points_gt, valid, camera, prediction, alignment):
    """Relative camera-Z errors at each valid GT surface sample, NaN if absent."""
    if points_gt.shape != valid.shape + (3,): raise ValueError('GT points/mask shape mismatch')
    result = np.full(valid.shape, np.nan)
    if camera is None or prediction is None:
        return result
    if prediction.ndim != 2: raise ValueError('Expected a scalar depth map')
    indices = np.flatnonzero(valid)
    points = points_gt.reshape(-1, 3)[indices]
    estimated = (points - alignment['translation']) @ alignment['rotation'] / alignment['scale']
    local = estimated @ camera['rotation'].T + camera['translation']
    fx, fy, cx, cy = camera['intrinsics']
    with np.errstate(divide='ignore', invalid='ignore'):
        xy = local[:, :2] / local[:, 2:] * [fx, fy] + [cx, cy]
    xy *= [prediction.shape[1] / camera['width'], prediction.shape[0] / camera['height']]
    candidates = np.isfinite(xy).all(1) & (local[:, 2] > 0)
    selected = np.flatnonzero(candidates)
    # Round only bounded coordinates to avoid float-to-int overflow for bad poses.
    bounded = (xy[selected] >= -.5).all(1) & (xy[selected] < [prediction.shape[1] - .5, prediction.shape[0] - .5]).all(1)
    selected = selected[bounded]
    pixel = np.floor(xy[selected] + .5).astype(np.int64)
    sampled = prediction[pixel[:, 1], pixel[:, 0]]
    usable = np.isfinite(sampled) & (sampled > 0)
    selected, sampled = selected[usable], sampled[usable]
    result.ravel()[indices[selected]] = np.abs(sampled - local[selected, 2]) / local[selected, 2]
    return result


def summarize(errors, valid):
    covered = valid & np.isfinite(errors)
    values = errors[covered]
    count = int(valid.sum())
    return dict(gt_samples=count, supported_samples=len(values),
                coverage=len(values) / count if count else None,
                recall={str(t): int(np.count_nonzero(values <= t)) / count if count else None
                        for t in (.01, .02, .05)}, relative_error=quantiles(values))


def evaluate(scene, runs, mesh_path, output, max_eval_size=800, alignment_policy='camera_centers'):
    """runs: name -> dense_text, workspace, fused; reconstruction already finished."""
    import trimesh
    if not runs: raise ValueError('At least one reconstructed run is required')
    if max_eval_size <= 0: raise ValueError('max_eval_size must be positive')
    if alignment_policy not in ('camera_centers', 'camera_poses'): raise ValueError('Unknown alignment policy')
    records = records_for(scene)
    by_name = {r['filename']: r for r in records}
    mesh = trimesh.load(mesh_path, force='mesh', process=False)
    diagonal = float(np.linalg.norm(mesh.extents))
    models, transforms, diagnostics = {}, {}, {}
    for engine, run in runs.items():
        models[engine] = dense_model(run['dense_text'])
        names = sorted(set(models[engine]) & by_name.keys())
        source = [models[engine][n]['center'] for n in names]
        target = [-rotation(by_name[n]['camera']['q']).T @ by_name[n]['camera']['t'] for n in names]
        source_rotations = [models[engine][n]['rotation'] for n in names]
        target_rotations = [rotation(by_name[n]['camera']['q']) for n in names]
        transforms[engine] = (camera_alignment(source, target) if alignment_policy == 'camera_centers' else
                             pose_alignment(source, target, source_rotations, target_rotations))
        diagnostics[engine] = alignment_diagnostics(transforms[engine], source, target, source_rotations, target_rotations)
    per_image, collected = [], {engine: {} for engine in runs}
    shapes, reference, closure_points = {}, {}, []
    for record in records:
        name = record['filename']
        h, w = record['image_size']
        factor = min(1., max_eval_size / max(h, w))
        shape = max(1, round(h * factor)), max(1, round(w * factor))
        shapes[name] = shape
        reference[name] = dict(annotation=record)
        truth, valid = read_truth(scene, record, shape)
        points = surface_points(record, truth)
        interior = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8),
                            borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        candidates = np.flatnonzero(interior)
        if len(candidates):
            chosen = np.random.default_rng(42).choice(candidates, min(128, len(candidates)), replace=False)
            closure_points.append(points.reshape(-1, 3)[chosen])
        errors = {}
        for engine, run in runs.items():
            camera = models[engine].get(name)
            prediction = None
            if camera is not None:
                path = Path(run['workspace']) / 'stereo/depth_maps' / (name + '.geometric.bin')
                if not path.is_file(): raise FileNotFoundError('Registered view missing depth: ' + str(path))
                prediction = read_colmap(path)
            errors[engine] = reprojected_errors(points, valid, camera, prediction, transforms[engine])
        common = valid & np.logical_and.reduce([np.isfinite(e) for e in errors.values()])
        item = dict(name=name, engines={})
        for engine, values in errors.items():
            item['engines'][engine] = {}
            for region, mask in [('foreground', valid), ('interior', interior), ('common', common)]:
                item['engines'][engine][region] = summarize(values, mask)
                parts = collected[engine].setdefault(region, [[], 0])
                parts[0].append(values[mask & np.isfinite(values)])
                parts[1] += int(mask.sum())
        per_image.append(item)
    if not closure_points: raise ValueError('No GT closure samples')
    closure = closest_distances(mesh, np.concatenate(closure_points)) / diagonal
    if np.quantile(closure, .95) > .005: raise ValueError('NAVI depth/camera/scan closure failed')
    visible = visible_samples(sample_mesh(mesh), scene, reference, shapes)
    description = ('positive camera-center Sim(3)' if alignment_policy == 'camera_centers' else
                   'proper mean camera-orientation rotation; positive center-fitted scale and translation')
    result = dict(gt_only_used_for_evaluation=True, alignment=description + '; no ICP or depth scale fit', alignment_policy=alignment_policy,
        depth_policy='GT surface reprojection into estimated cameras; missing registered maps error, missing views reduce recall',
        evaluation_max_size=max_eval_size, reconstruction_size='read from each dense model; not limited by evaluation grid',
        gt_closure=quantiles(closure), per_image=per_image, engines={})
    for engine, regions in collected.items():
        transform = transforms[engine]
        value = result['engines'][engine] = dict(alignment={k: v.tolist() if isinstance(v, np.ndarray) else v
            for k, v in transform.items()}, registered_images=len(models[engine]), alignment_diagnostics=diagnostics[engine])
        for region, (arrays, denominator) in regions.items():
            samples = np.concatenate(arrays)
            value[region] = dict(gt_samples=denominator, supported_samples=len(samples),
                coverage=len(samples) / denominator if denominator else None,
                relative_error=quantiles(samples),
                recall={str(t): int(np.count_nonzero(samples <= t)) / denominator if denominator else None for t in (.01, .02, .05)})
        points = read_cloud(runs[engine]['fused'])
        points = transform['scale'] * points @ transform['rotation'].T + transform['translation']
        value['cloud'] = cloud_metrics(mesh, points, visible)
    save(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', required=True, type=Path, help='GT scene with annotations/depth/masks; evaluator only')
    parser.add_argument('--runs', required=True, type=Path, help='JSON name -> dense_text/workspace/fused')
    parser.add_argument('--mesh', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--max-eval-size', type=int, default=800)
    parser.add_argument('--alignment', choices=['camera_centers', 'camera_poses'], default='camera_centers',
                        help='Keep camera_centers for the primary benchmark; camera_poses is a separate diagnostic')
    args = parser.parse_args()
    if args.max_eval_size <= 0: parser.error('max-eval-size must be positive')
    evaluate(args.scene, json.loads(args.runs.read_text()), args.mesh, args.output, args.max_eval_size, args.alignment)


if __name__ == '__main__':
    main()
