from __future__ import annotations

import argparse
import json
from pathlib import Path

from .dynamic_programming import DynamicProgrammingSolver
from .mdp import MarkovDecisionProcess


def rounded_values(values: dict[str, float], digits: int = 4) -> dict[str, float]:
    return {state: round(value, digits) for state, value in values.items()}


def deterministic_policy(policy: dict[str, dict[str, float]]) -> dict[str, str]:
    return {
        state: max(action_probs, key=action_probs.get)
        for state, action_probs in policy.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Solve a finite MDP with value iteration and policy iteration.")
    parser.add_argument("--config", default="examples/sample_mdp.json", help="Path to an MDP JSON file.")
    args = parser.parse_args()

    mdp = MarkovDecisionProcess.from_json(Path(args.config))

    vi_solver = DynamicProgrammingSolver(mdp)
    vi_values, vi_policy = vi_solver.value_iteration()

    pi_solver = DynamicProgrammingSolver(mdp)
    pi_values, pi_policy = pi_solver.policy_iteration()

    output = {
        "value_iteration": {
            "values": rounded_values(vi_values),
            "policy": deterministic_policy(vi_policy),
            "iterations": len(vi_solver.value_history) - 1,
        },
        "policy_iteration": {
            "values": rounded_values(pi_values),
            "policy": deterministic_policy(pi_policy),
            "value_updates": len(pi_solver.value_history),
        },
    }

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
