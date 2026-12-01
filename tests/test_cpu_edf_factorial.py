"""Check that the two switches have isolated meanings and match existing EDF policies."""

from dataclasses import dataclass
from itertools import product
from pathlib import Path
from random import Random
import sys
from types import SimpleNamespace
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "diagnostics"))
import cpu_edf_factorial as experiment


@dataclass(frozen=True)
class Proposal:
    cpu_queue: int
    cpu_frequency: float


def case(context, legal, scores, local=0):
    def legal_action(action):
        return action.cpu_queue == -1 or legal[2 * action.cpu_queue + int(action.cpu_frequency == 1.0)]

    mask = SimpleNamespace(uav_id=local, cpu_idle_action=-1, cpu_queue_domain=(-1, 0, 1, 2, 3),
                           cpu_queue_mask=(True, *(any(legal[i:i + 2]) for i in range(0, 8, 2))),
                           cpu_frequency_domain=(0, 0.5, 1.0), cpu_deadline_context=context,
                           is_legal=legal_action)
    return mask, [0, *scores], [True, *legal]


class EDFFactorialTest(unittest.TestCase):
    def test_independent_switches(self):
        # Remote 1 was selected. Local 0 is earlier with 12 slots of margin;
        # remote 2 is earlier with 3 slots of margin.
        data = case([(5, 17, 1), (10, 25, 1), (11, 14, 1), (1, 1, 1)], [True] * 6 + [False] * 2,
                    [0, 1] * 4)
        proposal = Proposal(1, 1.0)
        ids = (10, 11, 12, 13)
        expected = {experiment.BOTH: 1, experiment.LOCAL: 0, experiment.MARGIN: 2, experiment.NEITHER: 2}
        for arm, (restrict, margin) in experiment.FLAGS.items():
            action, _ = experiment.choose_queue(proposal, *data, 1.0, ids, None,
                                                local_only=restrict, margin_only=margin)
            self.assertEqual(action.cpu_queue, expected[arm])

    def test_existing_policies_match_on_and_off(self):
        rng = Random(76022)
        table = experiment.coverage.AllowAllEstimates()
        for local, bits in product(range(4), product((False, True), repeat=4)):
            for _ in range(10):
                context = [(rng.randint(1, 18), rng.randint(1, 18), 1) for _ in range(4)]
                legal = [flag and rng.choice([False, True]) for flag in bits for _ in range(2)]
                data = case(context, legal, [rng.random() for _ in range(8)], local)
                atoms = experiment.frozen.matched.FIXED.best_atoms(*data)
                ids = rng.sample(range(20), 4)
                for proposal in [Proposal(-1, 0), *(Proposal(source, value[1]) for source, value in atoms.items())]:
                    model, *_ = experiment.frozen.matched.choose_queue(proposal, *data, 1.0, ids, table)
                    direct, *_ = experiment.broad.choose_queue("edf", proposal, *data, 1.0, ids)
                    both, *_ = experiment.choose_queue(proposal, *data, 1.0, ids, None,
                                                       local_only=True, margin_only=True)
                    neither, *_ = experiment.choose_queue(proposal, *data, 1.0, ids, None,
                                                          local_only=False, margin_only=False)
                    self.assertEqual(both, model)
                    self.assertEqual(neither, direct)

    def test_margin_boundaries_include_zero_and_ten(self):
        for margin in (-1, 0, 10, 11):
            data = case([(15, 15 + margin, 1), (14, 28, 1), (1, 28, 1), (1, 28, 1)],
                        [True, True] * 4, [0, 1] * 4)
            action, _ = experiment.choose_queue(Proposal(1, 1), *data, 1.0, (10, 11, 12, 13), None,
                                                local_only=True, margin_only=True)
            self.assertEqual(action.cpu_queue, 0 if margin in (0, 10) else 1)


if __name__ == "__main__":
    unittest.main()
