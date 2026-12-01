"""Exercise isolation of CPU ranking and the upper eligibility bound."""

from collections import Counter
from pathlib import Path
import sys
import unittest

from test_cpu_edf_factorial import Proposal, case

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "diagnostics"))
import cpu_edf_mechanisms as experiment


class EDFMechanismTest(unittest.TestCase):
    def select(self, arm, context, scores=None, proposal=Proposal(3, 1.0)):
        scores = [0, 1] * 4 if scores is None else scores
        data = case(context, [True, True] * 4, scores)
        counts = Counter()
        action, _ = experiment.choose_queue(arm, proposal, *data, 1.0, (10, 11, 12, 13), counts)
        return action, counts

    def test_same_candidates_change_only_the_order(self):
        context = [(3, 7, 1), (9, 10, 1), (1, 15, 1), (4, 25, 1)]
        llf, probe = self.select(experiment.MATCHED_LLF, context)
        edf, _ = self.select(experiment.NONNEGATIVE, context)
        self.assertEqual((llf.cpu_queue, edf.cpu_queue), (1, 0))
        self.assertEqual(probe["differs_from_window_edf"], 1)

    def test_lower_boundary_remains_and_upper_boundary_is_removed(self):
        for margin in (-1, 0, 10, 11):
            with self.subTest(margin=margin):
                context = [(15, 15 + margin, 1), (3, 1, 1), (19, 40, 1), (4, 45, 1)]
                action, probe = self.select(experiment.NONNEGATIVE, context)
                self.assertEqual(action.cpu_queue, 0 if margin >= 0 else 2)
                self.assertEqual(probe["above_ten_alternative_selected"], int(margin in (-1, 11)))

    def test_ranking_uses_peak_margin_and_preserves_actor_frequency(self):
        context = [(8, 10, 1), (5, 7, 1), (1, 17, 1), (4, 25, 1)]
        action, _ = self.select(experiment.MATCHED_LLF, context, scores=[1, 0] * 3 + [0, 1])
        self.assertEqual(action, Proposal(1, 0.5))

    def test_original_candidate_and_idle_are_preserved(self):
        context = [(3, 7, 1), (9, 10, 1), (1, 15, 1), (7, 5, 1)]
        for arm in experiment.ARMS:
            action, _ = self.select(arm, context)
            self.assertEqual(action, Proposal(3, 1))
            action, counts = self.select(arm, context, proposal=Proposal(-1, 0))
            self.assertEqual(action, Proposal(-1, 0))
            self.assertEqual(counts["nonidle"], 0)


if __name__ == "__main__":
    unittest.main()
