"""Estimated-camera GT evaluation must respect scale, poses and missing views."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
try:
    import numpy as np
    import cv2
except ImportError:
    raise SystemExit(77)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'dev/script'))
from evaluate_navi_pipeline import camera_alignment, pose_alignment, dense_model, surface_points, reprojected_errors, summarize, evaluate


class NaviPipelineEvaluationTest(unittest.TestCase):
    def setUp(self):
        self.record = dict(image_size=[3, 4], camera=dict(q=[1, 0, 0, 0], t=[0, 0, 0], focal_length=2))
        self.valid = np.ones((3, 4), bool)
        self.points = surface_points(self.record, np.full((3, 4), 10.))
        self.camera = dict(width=4, height=3, intrinsics=np.array([2, 2, 2, 1]),
                           rotation=np.eye(3), translation=np.zeros(3))
        self.identity = dict(scale=1., rotation=np.eye(3), translation=np.zeros(3))

    def test_camera_only_similarity_recovers_scale_rotation_translation(self):
        source = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3.]])
        rotation = cv2.Rodrigues(np.array([.1, -.2, .3]))[0]
        target = 3.7 * source @ rotation.T + [10, -20, 4]
        result = camera_alignment(source, target)
        self.assertAlmostEqual(result['scale'], 3.7)
        np.testing.assert_allclose(result['rotation'], rotation, atol=1e-14)
        np.testing.assert_allclose(result['translation'], [10, -20, 4], atol=1e-14)
        self.assertLess(max(result['center_errors']), 1e-13)
        reflected = source.copy()
        reflected[:, 0] *= -1
        proper = camera_alignment(source, reflected)
        self.assertGreater(np.linalg.det(proper['rotation']), .999)
        self.assertGreater(max(proper['center_errors']), .1)

    def test_degenerate_or_nonfinite_camera_alignment_is_rejected(self):
        for values in [np.zeros((2, 3)), np.zeros((3, 3)), np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]]),
                       np.full((3, 3), np.nan)]:
            with self.assertRaises(ValueError): camera_alignment(values, values)

    def test_pose_alignment_recovers_collinear_gauge_from_orientations(self):
        source = np.array([[0., 0, 0], [1., 0, 0], [3., 0, 0]])
        world = cv2.Rodrigues(np.array([.4, -.2, .1]))[0]
        target = 2.7 * source @ world.T + [10, -2, 7]
        gt = np.array([cv2.Rodrigues(np.array([i * .1, 0., -.2]))[0] for i in range(3)])
        estimated = gt @ world
        with self.assertRaises(ValueError): camera_alignment(source, target)
        aligned = pose_alignment(source, target, estimated, gt)
        self.assertAlmostEqual(aligned['scale'], 2.7)
        np.testing.assert_allclose(aligned['rotation'], world, atol=1e-14)
        np.testing.assert_allclose(aligned['translation'], [10, -2, 7], atol=1e-14)
        self.assertLess(max(aligned['center_errors']), 1e-13)
        # This is a single global rotation: it cannot erase individual pose errors.
        perturbed = estimated.copy()
        perturbed[0] = cv2.Rodrigues(np.array([.1, 0., 0.]))[0] @ perturbed[0]
        aligned = pose_alignment(source, target, perturbed, gt)
        residual = np.linalg.norm(perturbed @ aligned['rotation'].T - gt, axis=(1, 2))
        self.assertGreater(max(residual), .01)

    def test_pose_alignment_rejects_invalid_rotations_and_unobservable_scale(self):
        centers = np.array([[0., 0, 0], [1., 0, 0], [2., 0, 0]])
        rotations = np.repeat(np.eye(3)[None], 3, axis=0)
        for bad in [rotations[:2], np.full_like(rotations, np.nan), rotations * 2,
                    rotations * np.array([-1, 1, 1])]:
            with self.assertRaises(ValueError): pose_alignment(centers, centers, bad, rotations)
        with self.assertRaises(ValueError): pose_alignment(centers * 0, centers, rotations, rotations)
        with self.assertRaises(ValueError): pose_alignment(centers, -centers, rotations, rotations)

    def test_identity_and_rescaled_depth_grid_give_zero_error(self):
        for shape in [(3, 4), (6, 8)]:
            errors = reprojected_errors(self.points, self.valid, self.camera, np.full(shape, 10.), self.identity)
            np.testing.assert_allclose(errors, 0, atol=1e-14)
            self.assertEqual(summarize(errors, self.valid)['recall']['0.01'], 1.)

    def test_reduced_gt_grid_uses_original_sample_coordinates(self):
        record = dict(image_size=[7, 11], camera=dict(q=[1, 0, 0, 0], t=[0, 0, 0], focal_length=5))
        depths = np.array([[10., 11., 12., 13.], [14., 15., 16., 17.]])
        points = surface_points(record, depths)
        projected = points[..., :2] / points[..., 2:] * 5 + [5, 3]
        xs, ys = np.meshgrid([1, 4, 6, 9], [1, 5])
        np.testing.assert_allclose(projected, np.stack([xs, ys], axis=-1), atol=1e-14)
        # A sloped depth field catches sampling offsets that a constant plane hides.
        prediction = np.zeros((7, 11))
        prediction[ys, xs] = depths
        camera = dict(self.camera, width=11, height=7, intrinsics=np.array([5, 5, 5, 3]))
        errors = reprojected_errors(points, np.ones(depths.shape, bool), camera, prediction, self.identity)
        np.testing.assert_allclose(errors, 0, atol=1e-14)

    def test_world_similarity_preserves_camera_depth_units_without_depth_fit(self):
        r = cv2.Rodrigues(np.array([.1, .2, -.1]))[0]
        shift = np.array([2., -1., 5.])
        alignment = dict(scale=3., rotation=r, translation=shift)
        camera = dict(self.camera, rotation=r, translation=shift / 3)
        errors = reprojected_errors(self.points, self.valid, camera, np.full((3, 4), 10 / 3), alignment)
        np.testing.assert_allclose(errors, 0, atol=1e-14)
        biased = reprojected_errors(self.points, self.valid, camera, np.full((3, 4), 11 / 3), alignment)
        np.testing.assert_allclose(biased, .1, atol=1e-14)
        self.assertEqual(summarize(biased, self.valid)['recall']['0.05'], 0.)
        np.testing.assert_array_equal(alignment['translation'], shift)

    def test_missing_view_and_out_of_frustum_stay_in_recall_denominator(self):
        missing = reprojected_errors(self.points, self.valid, None, None, self.identity)
        summary = summarize(missing, self.valid)
        self.assertEqual((summary['gt_samples'], summary['supported_samples']), (12, 0))
        self.assertEqual(summary['recall']['0.01'], 0.)
        outside = dict(self.camera, intrinsics=np.array([2, 2, 1e20, 1e20]))
        self.assertTrue(np.isnan(reprojected_errors(self.points, self.valid, outside, np.ones((3, 4)), self.identity)).all())
        with self.assertRaises(ValueError):
            reprojected_errors(self.points[:-1], self.valid, self.camera, np.ones((3, 4)), self.identity)

    def test_invalid_depth_and_gt_mask_are_not_counted_as_supported(self):
        valid = self.valid.copy()
        valid[0, 0] = False
        prediction = np.full((3, 4), 10.)
        prediction[1, 0] = 0
        prediction[1, 1] = np.nan
        errors = reprojected_errors(self.points, valid, self.camera, prediction, self.identity)
        summary = summarize(errors, valid)
        self.assertEqual((summary['gt_samples'], summary['supported_samples']), (11, 9))
        self.assertAlmostEqual(summary['recall']['0.01'], 9 / 11)

    def test_dense_text_reader_requires_undistorted_intrinsics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'cameras.txt').write_text('1 PINHOLE 4 3 2 2 2 1\n')
            (root / 'images.txt').write_text('1 1 0 0 0 0 0 0 1 image.jpg\n\n')
            loaded = dense_model(root)['image.jpg']
            np.testing.assert_array_equal(loaded['center'], [0, 0, 0])
            (root / 'cameras.txt').write_text('1 SIMPLE_RADIAL 4 3 2 2 1 .1\n')
            with self.assertRaises(ValueError): dense_model(root)

    def test_complete_evaluator_keeps_missing_views_and_requires_registered_maps(self):
        try:
            import trimesh
            import rtree
            import scipy
        except ImportError:
            self.skipTest('Scan evaluation requires trimesh, rtree and scipy')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene, model, workspace = root / 'multiview-fixture', root / 'model', root / 'workspace'
            (scene / 'depth').mkdir(parents=True)
            (scene / 'masks').mkdir()
            model.mkdir()
            maps = workspace / 'stereo/depth_maps'
            maps.mkdir(parents=True)
            records, poses = [], []
            for i, center in enumerate(([0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0])):
                name = str(i) + '.png'
                translation = (-np.asarray(center)).tolist()
                records.append(dict(filename=name, image_size=[3, 4],
                    camera=dict(q=[1, 0, 0, 0], t=translation, focal_length=2)))
                cv2.imwrite(str(scene / 'depth' / name), np.full((3, 4), 65535, np.uint16))
                cv2.imwrite(str(scene / 'masks' / name), np.full((3, 4), 255, np.uint8))
                if i == 3: continue  # Deliberately unregistered, still in total recall.
                poses.append(f'{i + 1} 1 0 0 0 ' + ' '.join(map(str, translation)) + f' 1 {name}\n\n')
                (maps / (name + '.geometric.bin')).write_bytes(
                    b'4&3&1&' + np.full((3, 4), 10., dtype='<f4').tobytes(order='F'))
            (scene / 'annotations.json').write_text(json.dumps(records))
            (model / 'cameras.txt').write_text('1 PINHOLE 4 3 2 2 2 1\n')
            (model / 'images.txt').write_text(''.join(poses))
            mesh = trimesh.Trimesh(vertices=[[-30, -30, 10], [30, -30, 10], [30, 30, 10], [-30, 30, 10]],
                                    faces=[[0, 1, 2], [0, 2, 3]], process=False)
            mesh_path = root / 'scan.obj'
            mesh.export(mesh_path)
            fused = root / 'fused.ply'
            fused.write_text('ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\n'
                             'property float y\nproperty float z\nend_header\n0 0 10\n')
            runs = {'test': dict(dense_text=str(model), workspace=str(workspace), fused=str(fused))}
            for policy in ['camera_centers', 'camera_poses']:
                result = evaluate(scene, runs, mesh_path, root / 'result.json', max_eval_size=800, alignment_policy=policy)
                metrics = result['engines']['test']
                self.assertEqual(result['alignment_policy'], policy)
                self.assertEqual(metrics['registered_images'], 3)
                self.assertEqual(metrics['foreground']['gt_samples'], 48)
                self.assertEqual(metrics['foreground']['supported_samples'], 36)
                self.assertEqual(metrics['foreground']['recall']['0.01'], .75)
                self.assertEqual(metrics['cloud']['scores']['0.005']['precision'], 1.)
                self.assertEqual(metrics['alignment_diagnostics']['common_cameras'], 3)
                self.assertTrue(json.loads((root / 'result.json').read_text())['gt_only_used_for_evaluation'])
            (maps / '0.png.geometric.bin').unlink()
            with self.assertRaisesRegex(FileNotFoundError, 'Registered view missing depth'):
                evaluate(scene, runs, mesh_path, root / 'missing.json', max_eval_size=800)


if __name__ == '__main__':
    unittest.main()
