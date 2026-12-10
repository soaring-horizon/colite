#!/usr/bin/env python3
"""Independent NAVI scan/depth evaluation for fixed-camera MVS experiments.

NAVI PNG stores disparity: depth = (65535 * 10) / encoded, zero is invalid.
All geometry remains in NAVI scan coordinates. No ICP or depth rescaling is
allowed. The scan/depth/masks are evaluator inputs, never stereo inputs.
"""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from compare_patch_match_outputs import read_colite, read_colmap, quantiles
from navi_sfm_benchmark import rotation


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def vector(value, count):
    result = np.asarray(value.split() if isinstance(value, str) else value, dtype=float)
    if result.shape != (count,) or not np.isfinite(result).all():
        raise ValueError('Invalid annotation vector')
    return result


def records_for(scene):
    records = json.loads((Path(scene) / 'annotations.json').read_text())
    if not records or not Path(scene).name.startswith('multiview-'):
        raise ValueError('A complete static multiview scene is required')
    seen = set()
    for record in records:
        name = record['filename']
        if Path(name).name != name or '\\' in name or ':' in name or name in seen:
            raise ValueError('Unsafe or duplicate annotation filename')
        seen.add(name)
        record['camera']['q'] = vector(record['camera']['q'], 4).tolist()
        record['camera']['t'] = vector(record['camera']['t'], 3).tolist()
    return records


def read_truth(scene, record, shape=None):
    stem = Path(record['filename']).stem + '.png'
    encoded = cv2.imread(str(Path(scene) / 'depth' / stem), cv2.IMREAD_UNCHANGED)
    mask = cv2.imread(str(Path(scene) / 'masks' / stem), cv2.IMREAD_GRAYSCALE)
    if encoded is None or encoded.dtype != np.uint16 or encoded.ndim != 2:
        raise ValueError('Missing/invalid uint16 NAVI depth: ' + stem)
    if mask is None or mask.shape != encoded.shape or list(encoded.shape) != record['image_size']:
        raise ValueError('NAVI mask/depth/annotation dimensions disagree: ' + stem)
    if shape is not None and tuple(shape) != encoded.shape:
        # Select the source sample at the target pixel center. Never interpolate
        # through invalid/background depth or across the object silhouette.
        rows = np.minimum(((np.arange(shape[0]) + .5) * encoded.shape[0] / shape[0]).astype(int), encoded.shape[0] - 1)
        cols = np.minimum(((np.arange(shape[1]) + .5) * encoded.shape[1] / shape[1]).astype(int), encoded.shape[1] - 1)
        encoded = encoded[rows[:, None], cols]
        mask = mask[rows[:, None], cols]
    valid = (encoded > 0) & (mask > 0)
    if record.get('occluded', False):
        valid[:] = False  # Rendered scan depth is not an occlusion sensor.
    depth = np.zeros(encoded.shape, dtype=np.float32)
    np.divide(655350.0, encoded, out=depth, where=valid)
    return depth, valid


def depth_metrics(prediction, truth, valid):
    if prediction.shape != truth.shape or valid.shape != truth.shape:
        raise ValueError('Depth shape mismatch')
    predicted = np.isfinite(prediction) & (prediction > 0)
    support = valid & predicted
    errors = np.abs(prediction[support] - truth[support]) / truth[support]
    count, covered = int(valid.sum()), int(support.sum())
    return dict(gt_pixels=count, predicted_gt_pixels=covered,
                coverage=covered / count if count else None,
                relative_error=quantiles(errors),
                recall={str(t): int(np.count_nonzero(errors <= t)) / count if count else None
                        for t in (.01, .02, .05)}), errors


def aggregate_metrics(items, errors):
    count = sum(item['gt_pixels'] for item in items)
    covered = sum(item['predicted_gt_pixels'] for item in items)
    return dict(gt_pixels=count, predicted_gt_pixels=covered,
                coverage=covered / count if count else None,
                relative_error=quantiles(np.concatenate(errors) if errors else np.empty(0)),
                recall={str(t): sum((item['recall'][str(t)] or 0) * item['gt_pixels']
                                    for item in items) / count if count else None
                        for t in (.01, .02, .05)})


def prepare_reference(source, destination, max_size=1600):
    """Write EXIF-oriented RGB and a pose-only model, without loading GT geometry."""
    from PIL import Image, ImageOps
    source, destination = Path(source), Path(destination)
    records = records_for(source)
    images, model = destination / 'images', destination / 'model'
    images.mkdir(parents=True, exist_ok=False)
    model.mkdir()
    cameras, poses, metadata = [], [], {}
    for index, record in enumerate(records, 1):
        name = record['filename']
        with Image.open(source / 'images' / name) as raw:
            image = ImageOps.exif_transpose(raw).convert('RGB')
            h, w = record['image_size']
            if image.size != (w, h):
                raise ValueError('EXIF/annotation size mismatch: ' + name)
            factor = min(1., max_size / max(w, h))
            nw, nh = round(w * factor), round(h * factor)
            image = image.resize((nw, nh), Image.Resampling.LANCZOS)
            target_name = Path(name).stem + '.png'
            image.save(images / target_name)
        focal = float(record['camera']['focal_length'])
        if not np.isfinite(focal) or focal <= 0:
            raise ValueError('Invalid annotation focal length')
        k = [focal * nw / w, focal * nh / h, (w // 2) * nw / w, (h // 2) * nh / h]
        cameras.append(f'{index} PINHOLE {nw} {nh} ' + ' '.join(format(v, '.17g') for v in k) + '\n')
        q = vector(record['camera']['q'], 4)
        q /= np.linalg.norm(q)
        rotation(q)  # Validate quaternion before writing COLMAP records.
        values = [*q, *record['camera']['t']]
        poses.append(f'{index} ' + ' '.join(format(v, '.17g') for v in values) + f' {index} {target_name}\n\n')
        metadata[target_name] = dict(annotation=record, image_size=[nh, nw], intrinsics=k)
    (model / 'cameras.txt').write_text(''.join(cameras))
    (model / 'images.txt').write_text(''.join(poses))
    (model / 'points3D.txt').write_text('# No GT geometry supplied to reconstruction\n')
    save(destination / 'reference.json', metadata)
    return metadata


def verify_fixed_poses(model, reference):
    from navi_sfm_benchmark import read_poses
    poses = read_poses(Path(model))
    cameras = {}
    for line in (Path(model) / 'cameras.txt').read_text().splitlines():
        if line.strip() and not line.startswith('#'):
            fields = line.split()
            if fields[1] != 'PINHOLE':
                raise ValueError('Expected a PINHOLE annotation camera')
            cameras[int(fields[0])] = (int(fields[2]), int(fields[3]), np.array(fields[4:], dtype=float))
    lines = [line for line in (Path(model) / 'images.txt').read_text().splitlines() if not line.startswith('#')]
    for line in lines[::2]:
        fields = line.split(maxsplit=9)
        record = reference[fields[9]]['annotation']
        width, height, intrinsics = cameras[int(fields[8])]
        h, w = record['image_size']
        focal = record['camera']['focal_length']
        expected = [focal * width / w, focal * height / h, (w // 2) * width / w, (h // 2) * height / h]
        if not np.allclose(intrinsics, expected, atol=1e-8, rtol=0):
            raise ValueError('Annotation intrinsics changed: ' + fields[9])
    if set(poses) != set(reference):
        raise ValueError('Triangulation changed the registered image set')
    for name, metadata in reference.items():
        camera = metadata['annotation']['camera']
        r, t = rotation(camera['q']), vector(camera['t'], 3)
        actual_r, actual_c = poses[name]
        if not np.allclose(r, actual_r, atol=1e-10, rtol=0) or not np.allclose(-r.T @ t, actual_c, atol=1e-8, rtol=0):
            raise ValueError('Triangulation changed an annotation camera: ' + name)


def write_visibility_prior(source_model, output):
    """Project image-triangulated sparse points into known camera frustums.

    This is an MVS visibility/depth-range prior, not a measured feature track
    model. It allows known cameras without feature tracks to participate. No
    scan, depth PNG or mask is accessed. Original sparse measurements are kept.
    """
    source_model, output = Path(source_model), Path(output)
    output.mkdir(exist_ok=False)
    cameras = {}
    for line in (source_model / 'cameras.txt').read_text().splitlines():
        if line.strip() and not line.startswith('#'):
            fields = line.split()
            if fields[1] != 'PINHOLE':
                raise ValueError('Visibility prior requires PINHOLE cameras')
            cameras[int(fields[0])] = (int(fields[2]), int(fields[3]), np.array(fields[4:], float))
    raw_points = [line.split()[:8] for line in (source_model / 'points3D.txt').read_text().splitlines()
                  if line.strip() and not line.startswith('#')]
    if not raw_points:
        raise ValueError('Image-only triangulation yielded no sparse geometry')
    xyz = np.array([row[1:4] for row in raw_points], float)
    lines = [line for line in (source_model / 'images.txt').read_text().splitlines() if not line.startswith('#')]
    views, support = [], np.zeros(len(xyz), dtype=int)
    for header in lines[::2]:
        fields = header.split(maxsplit=9)
        r, t = rotation(np.array(fields[1:5], float)), np.array(fields[5:8], float)
        width, height, k = cameras[int(fields[8])]
        camera_points = xyz @ r.T + t
        with np.errstate(divide='ignore', invalid='ignore'):
            xy = camera_points[:, :2] / camera_points[:, 2:] * k[:2] + k[2:]
        valid = (camera_points[:, 2] > 0) & np.isfinite(xy).all(axis=1) & \
                (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
        support += valid
        views.append((int(fields[0]), header, xy, valid))
    tracks, image_lines = [[] for _ in raw_points], []
    counts = {}
    for image_id, header, xy, valid in views:
        selected = np.flatnonzero(valid & (support >= 2))
        if not len(selected):
            raise ValueError('No image-derived sparse point in a known camera frustum')
        observations = []
        for index, point in enumerate(selected):
            tracks[point].extend([image_id, index])
            observations.extend([format(xy[point, 0], '.17g'), format(xy[point, 1], '.17g'), raw_points[point][0]])
        image_lines.extend([header, ' '.join(observations)])
        counts[header.split(maxsplit=9)[9]] = len(selected)
    (output / 'cameras.txt').write_bytes((source_model / 'cameras.txt').read_bytes())
    (output / 'images.txt').write_text('\n'.join(image_lines) + '\n')
    (output / 'points3D.txt').write_text('\n'.join(
        ' '.join([*row, *map(str, track)]) for row, track in zip(raw_points, tracks) if track) + '\n')
    provenance = dict(kind='MVS frustum-projected image-triangulated sparse prior',
                      measured_feature_tracks=False, gt_geometry_used=False,
                      original_sparse_points=len(raw_points), retained_sparse_points=int((support >= 2).sum()),
                      projected_support_per_image=counts)
    save(output / 'prior_provenance.json', provenance)
    return provenance


def read_cloud(path):
    """Read xyz from COLMAP/Colite binary-little-endian or ASCII PLY."""
    types = {'float': '<f4', 'float32': '<f4', 'double': '<f8', 'float64': '<f8',
             'uchar': 'u1', 'uint8': 'u1', 'char': 'i1', 'int': '<i4', 'uint': '<u4'}
    with Path(path).open('rb') as stream:
        if stream.readline().strip() != b'ply':
            raise ValueError('Not a PLY point cloud')
        count, properties, vertex, fmt = None, [], False, None
        for _ in range(100):
            line = stream.readline().decode().strip().split()
            if line[:1] == ['format']:
                fmt = line[1]
            elif line[:1] == ['element']:
                vertex = line[1] == 'vertex'
                if vertex:
                    count = int(line[2])
            elif line[:1] == ['property'] and vertex:
                properties.append((line[2], types[line[1]]))
            elif line == ['end_header']:
                break
        if count is None or count < 0:
            raise ValueError('Invalid PLY vertex count')
        if count == 0:
            return np.empty((0, 3))
        if fmt == 'binary_little_endian':
            values = np.fromfile(stream, dtype=np.dtype(properties), count=count)
            if len(values) != count:
                raise ValueError('Truncated PLY')
            points = np.column_stack([values[key] for key in ('x', 'y', 'z')])
        elif fmt == 'ascii':
            values = np.loadtxt(stream, max_rows=count, ndmin=2)
            points = values[:, [next(i for i, item in enumerate(properties) if item[0] == key)
                                for key in ('x', 'y', 'z')]]
        else:
            raise ValueError('Unsupported PLY format')
    if not np.isfinite(points).all():
        raise ValueError('Non-finite cloud point')
    return points.astype(float)


def closest_distances(mesh, points, batch_size=1000):
    import trimesh
    if not len(points):
        return np.empty(0)
    result = []
    for start in range(0, len(points), batch_size):
        result.append(trimesh.proximity.closest_point(mesh, points[start:start + batch_size])[1])
    return np.concatenate(result)


def sample_mesh(mesh, count=100000, seed=42):
    rng = np.random.default_rng(seed)
    triangles = mesh.triangles
    areas = mesh.area_faces
    selected = rng.choice(len(triangles), count, p=areas / areas.sum())
    bary = rng.random((count, 2))
    root = np.sqrt(bary[:, 0])
    weights = np.column_stack([1 - root, root * (1 - bary[:, 1]), root * bary[:, 1]])
    return (triangles[selected] * weights[:, :, None]).sum(axis=1)


def visible_samples(points, gt_scene, reference, shapes):
    visible = np.zeros(len(points), dtype=bool)
    for name, metadata in reference.items():
        shape = shapes[name]
        record = metadata['annotation']
        depth, valid = read_truth(gt_scene, record, shape)
        camera = record['camera']
        cam = points @ rotation(camera['q']).T + camera['t']
        h, w = record['image_size']
        fx, fy = camera['focal_length'] * shape[1] / w, camera['focal_length'] * shape[0] / h
        with np.errstate(divide='ignore', invalid='ignore'):
            xy = cam[:, :2] / cam[:, 2:] * [fx, fy] + [(w // 2) * shape[1] / w, (h // 2) * shape[0] / h]
        candidates = (cam[:, 2] > 0) & np.isfinite(xy).all(axis=1) & ~visible
        indices = np.flatnonzero(candidates)
        pixel = np.floor(xy[indices] + .5).astype(int)
        inside = (pixel[:, 0] >= 0) & (pixel[:, 0] < shape[1]) & (pixel[:, 1] >= 0) & (pixel[:, 1] < shape[0])
        indices, pixel = indices[inside], pixel[inside]
        z = depth[pixel[:, 1], pixel[:, 0]]
        # Two encoding quanta or one pixel footprint, whichever is larger.
        tolerance = np.maximum(2 * z * z / 655350., z / min(fx, fy))
        seen = valid[pixel[:, 1], pixel[:, 0]] & (np.abs(cam[indices, 2] - z) <= tolerance)
        visible[indices[seen]] = True
    return points[visible]


def cloud_metrics(mesh, points, visible, seed=42, max_samples=100000):
    from scipy.spatial import cKDTree
    low, high = mesh.bounds
    diagonal = float(np.linalg.norm(high - low))
    margin = .1 * diagonal
    roi = ((points >= low - margin) & (points <= high + margin)).all(axis=1)
    selected = points[roi]
    if len(selected) > max_samples:
        selected = selected[np.random.default_rng(seed).choice(len(selected), max_samples, replace=False)]
    accuracy = closest_distances(mesh, selected)
    completeness = cKDTree(points[roi]).query(visible, workers=1)[0] if roi.any() else np.full(len(visible), np.inf)
    result = dict(points=len(points), roi_points=int(roi.sum()), accuracy_samples=len(selected),
                  visible_scan_samples=len(visible), scan_diagonal=diagonal,
                  roi='fixed scan AABB expanded by 10% of scan diagonal in every axis; outside points reported',
                  distance_units='native NAVI scan units; no millimeter claim',
                  accuracy_normalized=quantiles(accuracy / diagonal),
                  completeness_normalized=quantiles(completeness[np.isfinite(completeness)] / diagonal),
                  scores={})
    for threshold in (.005, .01, .02):
        precision = float(np.mean(accuracy <= threshold * diagonal)) if len(accuracy) else 0.
        recall = float(np.mean(completeness <= threshold * diagonal)) if len(visible) else 0.
        result['scores'][str(threshold)] = dict(precision=precision, recall=recall,
            fscore=2 * precision * recall / (precision + recall) if precision + recall else 0.)
    return result


def evaluate_scene(gt_scene, reference, runs, mesh, output):
    """runs maps engine/profile -> (depth_dir, format, suffix, fused_ply)."""
    collected = {key: {region: ([], []) for region in ('foreground', 'interior', 'common')}
                 for key in runs}
    per_image, validation_points = [], []
    shapes_by_name = {}
    for name, metadata in reference.items():
        predictions = {}
        for key, (folder, fmt, suffix, _) in runs.items():
            path = Path(folder) / (name + suffix)
            predictions[key] = read_colite(path)[0] if fmt == 'colite' else read_colmap(path)
        shapes = {value.shape for value in predictions.values()}
        if len(shapes) != 1:
            raise ValueError('Engines produced different map dimensions')
        shape = next(iter(shapes))
        shapes_by_name[name] = shape
        record = metadata['annotation']
        if record.get('occluded', False):
            per_image.append(dict(name=name, excluded='occluded annotation'))
            continue
        truth, valid = read_truth(gt_scene, record, shape)
        if not valid.any():
            raise ValueError('No evaluable GT foreground: ' + name)
        interior = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8),
                             borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        common = valid & np.logical_and.reduce([np.isfinite(value) & (value > 0) for value in predictions.values()])
        item = dict(name=name, engines={})
        for key, value in predictions.items():
            item['engines'][key] = {}
            for region, mask in [('foreground', valid), ('interior', interior), ('common', common)]:
                metrics, errors = depth_metrics(value, truth, mask)
                collected[key][region][0].append(metrics)
                collected[key][region][1].append(errors)
                item['engines'][key][region] = metrics
        per_image.append(item)
        # Independent closure: deproject sampled PNG depth and measure distance
        # to the scan using the annotated cameras, without any stereo result.
        candidates = np.flatnonzero(interior)
        chosen = np.random.default_rng(42).choice(candidates, min(128, len(candidates)), replace=False)
        rows, cols = np.unravel_index(chosen, shape)
        h, w = record['image_size']
        focal = record['camera']['focal_length']
        xy = np.column_stack([(cols - (w // 2) * shape[1] / w) / (focal * shape[1] / w),
                              (rows - (h // 2) * shape[0] / h) / (focal * shape[0] / h), np.ones(len(rows))])
        cam = xy * truth[rows, cols, None]
        validation_points.append((cam - record['camera']['t']) @ rotation(record['camera']['q']))
    diagonal = np.linalg.norm(mesh.extents)
    if not validation_points:
        raise ValueError('No non-occluded GT samples available')
    closure = closest_distances(mesh, np.concatenate(validation_points)) / diagonal
    if np.quantile(closure, .95) > .005:
        raise ValueError('NAVI depth/scan/camera closure failed: verify scale, axes and pixel layout')
    visible = visible_samples(sample_mesh(mesh), gt_scene, reference, shapes_by_name)
    if not len(visible):
        raise ValueError('No visible scan surface')
    result = dict(geometry_ground_truth=True, camera_mode='fixed NAVI annotation',
                  gt_only_used_for_evaluation=True, ground_truth_closure=quantiles(closure),
                  mask_policy='all GT foreground plus separate one-pixel-eroded interior; occluded annotations excluded',
                  depth_resampling='nearest source sample at target pixel center; no invalid-depth interpolation',
                  engines={}, per_image=per_image)
    for key, regions in collected.items():
        result['engines'][key] = {region: aggregate_metrics(*parts) for region, parts in regions.items()}
        result['engines'][key]['cloud'] = cloud_metrics(mesh, read_cloud(runs[key][3]), visible)
    save(output, result)
    return result
