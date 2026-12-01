"""Guard pooled ablation statistics without executing any model or environment."""
import unittest

from src.analysis.ablation_summary_20261029 import METHOD, check_values, pooled_metrics


def saved_records(completions):
    records = []
    for index, completed in enumerate(completions):
        records.append({"method_id": METHOD, "metrics": {
            "generated": 10, "completed": completed, "expired": 10 - completed,
            "truncated": 0, "total_energy_j": float(index + 1),
            "cpu_energy_j": (index + 1) * .6, "tx_energy_j": (index + 1) * .4,
            "total_reward": float(completed),
            "completed_task_e2e_delay_s": float(index + 1) if completed else None,
        }})
    return records


class PooledAblationMetricsTests(unittest.TestCase):
    def test_energy_ratio_and_completed_weighted_delay(self):
        result = pooled_metrics(saved_records([1, 2, 0, 4, 3]))
        self.assertEqual(result["completed"], 10)
        self.assertEqual(result["generated"], 50)
        self.assertAlmostEqual(result["completion_ratio"], .2)
        self.assertAlmostEqual(result["total_energy_j"], 15)
        self.assertAlmostEqual(result["energy_per_completed_task_j"], 1.5)
        self.assertAlmostEqual(result["completed_task_weighted_e2e_delay_s"], 3.6)

    def test_zero_completion_retains_undefined_ratios(self):
        result = pooled_metrics(saved_records([0] * 5))
        self.assertEqual(result["completion_ratio"], 0)
        self.assertEqual(result["total_energy_j"], 15)
        self.assertIsNone(result["energy_per_completed_task_j"])
        self.assertIsNone(result["completed_task_weighted_e2e_delay_s"])

    def test_broken_task_or_energy_conservation_is_rejected(self):
        for field in ("generated", "total_energy_j"):
            with self.subTest(field=field):
                records = saved_records([1] * 5)
                records[0]["metrics"][field] += 1
                with self.assertRaisesRegex(ValueError, "conservation failed"):
                    pooled_metrics(records)

    def test_incomplete_scene_coverage_and_mismatched_receipt_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "five saved"):
            pooled_metrics(saved_records([1] * 4))
        actual = pooled_metrics(saved_records([1] * 5))
        expected = dict(actual, completed=6)
        with self.assertRaisesRegex(ValueError, "completed"):
            check_values(actual, expected, "test receipt")


if __name__ == "__main__":
    unittest.main()
