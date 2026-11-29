from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "dev/script"))
from evaluate_sfm_resource_targets import evaluate


def report():
    trials = []
    for engine in ("colite", "colmap"):
        for repeat in (1, 2, 3):
            trials.append(dict(engine=engine, repeat=repeat, registered_images=127,
                               pipeline_returncode=0, stages={
                stage: dict(returncode=0, wall_seconds=10, resources={
                    "Maximum resident set size (kbytes)": "102400"})
                for stage in ("extract", "match", "mapper")}))
    return dict(image_count=127, trials=trials)


class SfmResourceTargetsTest(unittest.TestCase):
    def test_inclusive_boundary_uses_median_of_process_peaks(self):
        value = report()
        for index, peak in enumerate((102400, 153600, 204800)):
            value["trials"][index]["stages"]["match"]["resources"][
                "Maximum resident set size (kbytes)"] = str(peak)
        result = evaluate(value)
        self.assertTrue(result["accepted"])
        self.assertEqual(result["stages"]["match"]["memory_ratio"], 1.5)
        self.assertEqual(result["stages"]["match"]["colite"]["worst_peak_rss_mib"], 200)

    def test_overall_speed_cannot_hide_one_slow_stage(self):
        value = report()
        for row in value["trials"][:3]:
            row["stages"]["match"]["wall_seconds"] = 11
            row["stages"]["mapper"]["wall_seconds"] = 5
        result = evaluate(value)
        self.assertTrue(result["stages"]["pipeline"]["time_pass"])
        self.assertFalse(result["stages"]["match"]["time_pass"])
        self.assertFalse(result["accepted"])

    def test_incomplete_coverage_fails_even_with_fast_low_memory_runs(self):
        value = report()
        value["trials"][0]["registered_images"] = 126
        self.assertFalse(evaluate(value)["accepted"])

    def test_failed_missing_duplicate_and_nonfinite_measurements_are_rejected(self):
        changes = (
            lambda v: v["trials"][0].update(pipeline_returncode=1),
            lambda v: v["trials"].pop(),
            lambda v: v["trials"][0].update(repeat=2),
            lambda v: v["trials"][0]["stages"]["match"].update(wall_seconds=float("nan")),
            lambda v: v["trials"][0]["stages"]["mapper"]["resources"].clear(),
        )
        for change in changes:
            value = report()
            change(value)
            with self.assertRaises((ValueError, KeyError)):
                evaluate(value)


if __name__ == "__main__":
    unittest.main()
