import unittest

from src.dynamic_programming import DynamicProgrammingSolver
from src.mdp import MarkovDecisionProcess


class DynamicProgrammingSolverTest(unittest.TestCase):
    def setUp(self):
        self.mdp = MarkovDecisionProcess.from_json("examples/sample_mdp.json")

    def test_value_iteration_returns_policy_for_every_state(self):
        solver = DynamicProgrammingSolver(self.mdp)
        values, policy = solver.value_iteration()

        self.assertEqual(set(values), set(self.mdp.states))
        self.assertEqual(set(policy), set(self.mdp.states))

    def test_value_iteration_and_policy_iteration_agree(self):
        vi_solver = DynamicProgrammingSolver(self.mdp)
        pi_solver = DynamicProgrammingSolver(self.mdp)

        vi_values, vi_policy = vi_solver.value_iteration()
        pi_values, pi_policy = pi_solver.policy_iteration()

        self.assertEqual(vi_policy, pi_policy)
        for state in self.mdp.states:
            self.assertAlmostEqual(vi_values[state], pi_values[state], places=3)

    def test_invalid_transition_probabilities_raise_error(self):
        broken = MarkovDecisionProcess(
            states=("0", "1"),
            actions_by_state={"0": ("move",), "1": ("move",)},
            transition_probabilities={
                "0": {"move": {"0": 0.7, "1": 0.7}},
                "1": {"move": {"0": 0.0, "1": 1.0}},
            },
            rewards={
                "0": {"move": {"0": 0, "1": 1}},
                "1": {"move": {"0": 0, "1": 1}},
            },
            gamma=0.9,
        )

        with self.assertRaises(ValueError):
            broken.validate()


if __name__ == "__main__":
    unittest.main()
