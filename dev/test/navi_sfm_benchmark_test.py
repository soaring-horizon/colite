import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    raise SystemExit(77)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'dev/script'))
from benchmark_sfm import workspace_stats
spec = importlib.util.spec_from_file_location("navi_benchmark", ROOT / "dev/script/navi_sfm_benchmark.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class NaviEvaluationTest(unittest.TestCase):
    def test_empty_pair_sentinels_do_not_inflate_verified_geometry_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            (workspace / 'features').mkdir()
            (workspace / 'matches').mkdir()
            (workspace / 'images.tsv').write_text('# images\n1 a.jpg\n2 b.jpg\n3 c.jpg\n')
            rows = ''.join(f'1 2 {i} {i}\n' for i in range(15))
            rows += ''.join(f'1 3 {i} {i}\n' for i in range(14)) + '2 3 -1 -1\n'
            for name in ['raw_matches', 'verified_matches']:
                (workspace / 'matches' / (name + '.tsv')).write_text(rows)
            (workspace / 'matches/summary.txt').write_text('verified_inliers 999\nverified_pairs 3\n')
            result = workspace_stats(workspace)
            self.assertEqual(result['verified_matches_pairs'], 3)
            self.assertEqual(result['verified_matches_nonempty_pairs'], 2)
            self.assertEqual(result['verified_inliers'], 29)
            self.assertEqual(result['verified_pairs'], 1)

    def test_missing_txt_model_is_not_silently_treated_as_success(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                module.read_poses(Path(directory))
            self.assertEqual(module.read_poses(Path(directory), allow_missing=True), {})

    def truth(self):
        centers = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, .2]]
        return {"images": {f"{idx}.jpg": {"rotation": np.eye(3).tolist(), "center": center}
                           for idx, center in enumerate(centers)}}

    def candidate(self, reference):
        r = module.rotation([np.cos(.3), 0, 0, np.sin(.3)])
        t = np.array([3, -4, 2])
        return {name: (np.asarray(record["rotation"]) @ r,
                       (np.asarray(record["center"])-t) @ r / 2.5)
                for name, record in reference["images"].items()}

    def test_similarity_gauge_does_not_change_pose_accuracy(self):
        reference = self.truth()
        report = module.evaluate(reference, self.candidate(reference))
        self.assertTrue(report["alignment_valid"])
        self.assertLess(report["center_rmse_over_diameter"], 1e-12)
        self.assertLess(report["mean_rotation_error_deg"], 1e-5)
        self.assertAlmostEqual(report["similarity_scale"], 2.5)
        self.assertEqual(report["pair_accuracy"]["5"], 1)

    def test_missing_images_count_as_failed_pairs(self):
        reference = self.truth()
        candidate = self.candidate(reference)
        del candidate["3.jpg"]
        report = module.evaluate(reference, candidate)
        self.assertEqual(report["registered_images"], 3)
        self.assertEqual(report["expected_pairs"], 6)
        self.assertEqual(report["evaluated_pairs"], 3)
        self.assertEqual(report["pair_accuracy"]["5"], .5)

    def test_optional_strict_thresholds_distinguish_small_pose_errors(self):
        reference = self.truth()
        candidate = self.candidate(reference)
        r, center = candidate["0.jpg"]
        candidate["0.jpg"] = (module.rotation([np.cos(np.radians(1)), 0, 0,
                                               np.sin(np.radians(1))]) @ r, center)
        report = module.evaluate(reference, candidate, thresholds=(1, 2, 5, 10, 20))
        self.assertLess(report["pair_accuracy"]["1"], report["pair_accuracy"]["5"])
        self.assertEqual(report["pair_accuracy"]["5"], 1)

    def test_collinear_alignment_is_reported_invalid(self):
        reference = self.truth()
        for idx, record in enumerate(reference["images"].values()):
            record["center"] = [idx, 0, 0]
        self.assertFalse(module.evaluate(reference, self.candidate(reference))["alignment_valid"])

    def test_camera_coordinate_flip_is_detected(self):
        reference = self.truth()
        candidate = self.candidate(reference)
        rotation, center = candidate["0.jpg"]
        candidate["0.jpg"] = (np.diag([1, -1, -1]) @ rotation, center)
        self.assertLess(module.evaluate(reference, candidate)["pair_accuracy"]["5"], 1)

    def test_prepare_preserves_exif_and_keeps_reference_separate(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow is optional for pose evaluation")
        with tempfile.TemporaryDirectory() as directory:
            scene = Path(directory) / "multiview-00-test"
            (scene / "images").mkdir(parents=True)
            records = []
            for idx in range(3):
                image = Image.new("RGB", (12, 8))
                exif = image.getexif()
                exif[274] = 6
                image.save(scene / "images" / f"{idx}.jpg", exif=exif)
                records.append({"filename": f"{idx}.jpg", "image_size": [12, 8],
                                "camera": {"q": [1, 0, 0, 0], "t": [idx, 0, 5], "focal_length": 10}})
            (scene / "annotations.json").write_text(json.dumps(records))
            output = Path(directory) / "prepared"
            reference = module.prepare(scene, output)
            self.assertEqual(len(list((output / "images").iterdir())), 3)
            self.assertFalse((output / "images" / "annotations.json").exists())
            self.assertEqual(reference["images"]["1.jpg"]["center"], [-1, 0, -5])
            poses = module.read_poses(output / "reference")
            self.assertEqual(set(poses), {"0.jpg", "1.jpg", "2.jpg"})
            r, center = poses["1.jpg"]
            # Official positive-depth projection, without an OpenGL y/z flip.
            camera_point = r @ (np.zeros(3)-center)
            np.testing.assert_allclose(10*camera_point[:2]/camera_point[2] + [4, 6], [6, 6])

    def test_prepare_accepts_one_video_and_retains_occluded_frames(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow is required for image preparation")
        with tempfile.TemporaryDirectory() as directory:
            scene = Path(directory) / "video_multiobject-00-test-clip"
            (scene / "images").mkdir(parents=True)
            records = []
            for idx in range(3):
                Image.new("RGB", (12, 8)).save(scene / "images" / f"{idx}.jpg")
                records.append(dict(filename=f"{idx}.jpg", image_size=[8, 12],
                    scene_name=scene.name, video_id="clip", occluded=idx == 1,
                    camera=dict(q=[1, 0, 0, 0], t=[idx, 0, 5], focal_length=10,
                                camera_model="test")))
            (scene / "annotations.json").write_text(json.dumps(records))
            result = module.prepare(scene, Path(directory) / "prepared")
            self.assertEqual(result["capture_type"], "video")
            self.assertEqual(result["occluded_images"], 1)
            self.assertEqual(len(result["images"]), 3)
            records[-1]["video_id"] = "different_clip"
            (scene / "annotations.json").write_text(json.dumps(records))
            rejected = Path(directory) / "rejected"
            with self.assertRaisesRegex(ValueError, "one annotated video"):
                module.prepare(scene, rejected)
            self.assertFalse(rejected.exists())


if __name__ == "__main__":
    unittest.main()
