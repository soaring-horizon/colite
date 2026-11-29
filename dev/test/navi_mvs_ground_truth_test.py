import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

for package in ('numpy', 'scipy', 'cv2', 'PIL', 'trimesh', 'rtree'):
    if importlib.util.find_spec(package) is None:
        sys.exit(77)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'dev/script'))
import cv2
import numpy as np
import trimesh
import navi_mvs_ground_truth as gt
from evaluate_navi_mvs import validate_run_coverage
from fetch_navi_mvs_ground_truth import safe_parts


class NaviMvsGroundTruthTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def truth(self, values, mask=None):
        for kind in ('depth', 'masks'):
            (self.root / kind).mkdir(exist_ok=True)
        cv2.imwrite(str(self.root / 'depth/000.png'), np.array(values, dtype=np.uint16))
        cv2.imwrite(str(self.root / 'masks/000.png'),
                    np.full(np.shape(values), 255, np.uint8) if mask is None else np.array(mask, np.uint8))
        return dict(filename='000.jpg', image_size=list(np.shape(values)), occluded=False)

    def test_official_inverse_depth_scale_and_invalid_mask(self):
        record = self.truth([[65535, 32767, 0]], [[255, 255, 255]])
        depth, valid = gt.read_truth(self.root, record)
        self.assertEqual(depth[0, 0], 10)
        self.assertAlmostEqual(depth[0, 1], 20.000305, places=4)
        self.assertEqual(depth[0, 2], 0)
        np.testing.assert_equal(valid, [[True, True, False]])

    def test_mask_and_occlusion_exclude_unobservable_ground_truth(self):
        record = self.truth([[65535, 65535]], [[0, 255]])
        _, valid = gt.read_truth(self.root, record)
        np.testing.assert_equal(valid, [[False, True]])
        record['occluded'] = True
        self.assertFalse(gt.read_truth(self.root, record)[1].any())

    def test_nearest_resize_does_not_mix_background(self):
        record = self.truth([[65535, 0], [65535, 0]])
        depth, valid = gt.read_truth(self.root, record, (1, 1))
        self.assertFalse(valid.any())
        self.assertEqual(depth[0, 0], 0)

    def test_bad_truth_dimensions_rejected(self):
        record = self.truth([[65535]])
        record['image_size'] = [2, 2]
        with self.assertRaises(ValueError):
            gt.read_truth(self.root, record)

    def test_missing_predictions_reduce_recall(self):
        metrics, errors = gt.depth_metrics(np.array([[10., 0., 20., np.nan]]),
            np.full((1, 4), 10.), np.ones((1, 4), bool))
        self.assertEqual(metrics['coverage'], .5)
        self.assertEqual(metrics['recall']['0.01'], .25)
        np.testing.assert_equal(errors, [0, 1])

    def test_incomplete_scenes_and_failed_stages_cannot_pass_evaluation(self):
        manifest = dict(scenes={'scene': 2})
        report = dict(scenes={}, settings=dict(profiles=['ncc'], repeats=1))
        with self.assertRaisesRegex(ValueError, 'scene coverage'):
            validate_run_coverage(report, manifest)
        report['scenes']['scene'] = dict(images=2, runs=[dict(stages={})])
        with self.assertRaisesRegex(ValueError, 'Incomplete reconstruction'):
            validate_run_coverage(report, manifest)
        report['scenes']['scene']['runs'][0]['stages'] = {
            engine + '_' + stage: dict(returncode=0)
            for engine in ('colite_ncc', 'colmap') for stage in ('patch_match', 'fusion')}
        validate_run_coverage(report, manifest)

    def test_empty_predictions_report_zero_coverage_without_nan(self):
        metrics, errors = gt.depth_metrics(np.zeros((2, 2)), np.ones((2, 2)), np.ones((2, 2), bool))
        self.assertEqual(metrics['coverage'], 0)
        self.assertEqual(metrics['relative_error'], {'count': 0})
        gt.save(self.root / 'empty.json', metrics)

    def test_aggregate_weights_by_all_ground_truth_pixels(self):
        a, ea = gt.depth_metrics(np.ones((1, 1)), np.ones((1, 1)), np.ones((1, 1), bool))
        b, eb = gt.depth_metrics(np.zeros((1, 3)), np.ones((1, 3)), np.ones((1, 3), bool))
        total = gt.aggregate_metrics([a, b], [ea, eb])
        self.assertEqual(total['coverage'], .25)
        self.assertEqual(total['recall']['0.01'], .25)

    def test_cloud_precision_is_exact_point_to_triangle_distance(self):
        mesh = trimesh.Trimesh(vertices=[[0, 0, 0], [2, 0, 0], [0, 2, 0]], faces=[[0, 1, 2]], process=False)
        distances = gt.closest_distances(mesh, np.array([[.5, .5, .1], [.5, .5, 0]]))
        np.testing.assert_allclose(distances, [.1, 0], atol=1e-10)
        result = gt.cloud_metrics(mesh, np.array([[.5, .5, 0], [.5, .5, .1], [99., 99, 99]]),
                                  np.array([[.5, .5, 0]]))
        self.assertEqual(result['roi_points'], 2)
        self.assertEqual(result['scores']['0.005']['precision'], .5)
        self.assertEqual(result['scores']['0.005']['recall'], 1)

    def test_empty_cloud_is_not_perfect_reconstruction(self):
        mesh = trimesh.creation.box()
        result = gt.cloud_metrics(mesh, np.empty((0, 3)), np.array([[0., 0., .5]]))
        self.assertEqual(result['scores']['0.01']['fscore'], 0)
        gt.save(self.root / 'empty_cloud.json', result)

    def test_pose_string_values_and_unsafe_paths(self):
        np.testing.assert_equal(gt.vector('1 2 3', 3), [1, 2, 3])
        with self.assertRaises(ValueError):
            gt.vector('nan 2 3', 3)
        for path in ('navi_v1.5/obj/../evil', 'navi_v1.5/obj/C:evil', 'navi_v1.5/obj/a\\b'):
            with self.assertRaises(ValueError):
                safe_parts(path)

    def test_visibility_prior_supports_camera_without_measured_tracks(self):
        source = self.root / 'sparse'
        source.mkdir()
        (source / 'cameras.txt').write_text('1 PINHOLE 4 4 2 2 2 2\n')
        (source / 'images.txt').write_text(
            '1 1 0 0 0 0 0 0 1 a.png\n2 2 1\n'
            '2 1 0 0 0 .2 0 0 1 b.png\n2.1 2 1\n'
            '3 1 0 0 0 .4 0 0 1 c.png\n\n')
        (source / 'points3D.txt').write_text(
            '1 0 0 3 255 255 255 .1 1 0 2 0\n'
            '2 0 0 -3 255 255 255 .1 1 1 2 1\n')
        report = gt.write_visibility_prior(source, self.root / 'prior')
        self.assertFalse(report['measured_feature_tracks'])
        self.assertFalse(report['gt_geometry_used'])
        self.assertEqual(report['retained_sparse_points'], 1)
        self.assertEqual(report['projected_support_per_image']['c.png'], 1)
        fields = (self.root / 'prior/points3D.txt').read_text().split()
        self.assertEqual(fields[8:], ['1', '0', '2', '0', '3', '0'])

    def test_exif_orientation_and_fixed_intrinsics(self):
        import json
        from PIL import Image
        scene = self.root / 'multiview-00-camera'
        (scene / 'images').mkdir(parents=True)
        image = Image.new('RGB', (6, 4))
        exif = image.getexif()
        exif[274] = 6
        image.save(scene / 'images/000.jpg', exif=exif)
        record = dict(filename='000.jpg', image_size=[6, 4], camera=dict(q='1 0 0 0', t='0 0 10', focal_length=8))
        (scene / 'annotations.json').write_text(json.dumps([record]))
        destination = self.root / 'prepared'
        reference = gt.prepare_reference(scene, destination, max_size=3)
        gt.verify_fixed_poses(destination / 'model', reference)
        with Image.open(destination / 'images/000.png') as result:
            self.assertEqual(result.size, (2, 3))
        self.assertEqual(reference['000.png']['intrinsics'], [4., 4., 1., 1.5])
        cameras = destination / 'model/cameras.txt'
        cameras.write_text(cameras.read_text().replace('4 4 1 1.5', '5 4 1 1.5'))
        with self.assertRaisesRegex(ValueError, 'intrinsics changed'):
            gt.verify_fixed_poses(destination / 'model', reference)


if __name__ == '__main__':
    unittest.main()
