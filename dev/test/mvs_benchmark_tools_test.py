import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    sys.exit(77)


def load(name):
    path = Path(__file__).resolve().parents[2] / "dev/script" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = load("benchmark_mvs_colmap")
quality = load("compare_patch_match_outputs")


class MvsBenchmarkToolsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_depth_conversion_preserves_float_payload(self):
        source, target = self.root / "source", self.root / "target"
        values = np.array([0, 3, np.nan, 7, np.inf, -1], dtype="<f4")
        source.write_bytes(b"COLITE_DEPTH_MAP_BINARY 1\n3 2 1 7\n" + values.tobytes())
        bench.convert_map(source, target, False)
        np.testing.assert_equal(quality.read_colmap(target), values.reshape(2, 3))

    def test_normals_are_written_in_separate_colmap_channel_planes(self):
        source, target = self.root / "source", self.root / "target"
        values = np.arange(18, dtype="<f4").reshape(6, 3)
        source.write_bytes(b"COLITE_NORMAL_MAP_BINARY 1\n3 2\n" + values.tobytes())
        bench.convert_map(source, target, True)
        raw = target.read_bytes()
        self.assertTrue(raw.startswith(b"3&2&3&"))
        np.testing.assert_array_equal(np.frombuffer(raw[6:], dtype="<f4"), values.T.ravel())

    def test_truncated_map_is_rejected(self):
        source = self.root / "source"
        source.write_bytes(b"COLITE_DEPTH_MAP_BINARY 1\n3 2 1 7\n" + b"\x00" * 4)
        with self.assertRaisesRegex(ValueError, "dimensions"):
            bench.convert_map(source, self.root / "target", False)

    def test_current_colite_reader_accepts_standard_depth_without_conversion(self):
        path = self.root / "view.geometric.bin"
        values = np.array([0, 3, 7, 6], dtype="<f4").reshape(2, 2)
        path.write_bytes(b"2&2&1&" + values.tobytes())
        loaded, minimum, maximum = quality.read_colite(path)
        np.testing.assert_array_equal(loaded, values)
        self.assertEqual((minimum, maximum), (3, 7))

    def fixture(self):
        (self.root / "cameras.txt").write_text("1 PINHOLE 4 4 1 1 2 2\n")
        (self.root / "points3D.txt").write_text("1 0 0 3 255 255 255 0\n")
        (self.root / "images.txt").write_text(
            "1 1 0 0 0 0 0 0 1 view one.jpg\n2 2 1 -30 0 1\n")
        values = np.array([3, 0, 3, 6], dtype="<f4")
        (self.root / "view one.jpg.bin").write_bytes(
            b"COLITE_DEPTH_MAP_BINARY 1\n2 2 1 7\n" + values.tobytes())
        (self.root / "view one.jpg.geometric.bin").write_bytes(b"2&2&1&" + values.tobytes())
        return ["compare", "--colite_depth_dir", str(self.root), "--colmap_depth_dir", str(self.root),
                "--colmap_suffix", "geometric", "--model_path", str(self.root),
                "--output", str(self.root / "quality.json")]

    def test_common_support_and_outside_sparse_samples(self):
        with patch.object(sys, "argv", self.fixture()), patch("builtins.print"):
            quality.main()
        result = json.loads((self.root / "quality.json").read_text())
        self.assertEqual(result["num_images"], 1)
        self.assertEqual(result["valid_ratio"]["colite"], 0.75)
        self.assertEqual(result["sparse_samples"], 1)
        self.assertEqual(result["sparse_samples_outside_image"], 1)
        self.assertEqual(result["common_sparse_point_relative_depth_error"]["colite"]["median"], 1)
        self.assertFalse(result["geometry_ground_truth"])

    def test_missing_images_do_not_silently_pass(self):
        args = self.fixture()
        (self.root / "view one.jpg.geometric.bin").unlink()
        with patch.object(sys, "argv", args), self.assertRaises(FileNotFoundError):
            quality.main()


if __name__ == "__main__":
    unittest.main()
