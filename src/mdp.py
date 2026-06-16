from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MarkovDecisionProcess:
    states: tuple[str, ...]
    actions_by_state: dict[str, tuple[str, ...]]
    transition_probabilities: dict[str, dict[str, dict[str, float]]]
    rewards: dict[str, dict[str, dict[str, float]]]
    gamma: float

    @classmethod
    def from_json(cls, config_path: str | Path) -> "MarkovDecisionProcess":
        data = json.loads(Path(config_path).read_text(encoding="utf-8"))
        transitions = data["transition_probabilities"]
        rewards = data["rewards"]
        states = tuple(transitions.keys())
        actions_by_state = {
            state: tuple(actions.keys())
            for state, actions in transitions.items()
        }
        mdp = cls(
            states=states,
            actions_by_state=actions_by_state,
            transition_probabilities=transitions,
            rewards=rewards,
            gamma=float(data["gamma"]),
        )
        mdp.validate()
        return mdp

    def actions(self, state: str) -> tuple[str, ...]:
        return self.actions_by_state[state]

    def transitions(self, state: str, action: str) -> tuple[tuple[str, float], ...]:
        probabilities = self.transition_probabilities[state][action]
        return tuple((next_state, float(probabilities[next_state])) for next_state in self.states)

    def reward(self, state: str, action: str, next_state: str) -> float:
        return float(self.rewards[state][action][next_state])

    def validate(self) -> None:
        if not 0 <= self.gamma < 1:
            raise ValueError("gamma must be in the range [0, 1).")

        for state in self.states:
            if state not in self.rewards:
                raise ValueError(f"Missing reward definition for state {state}.")

            for action in self.actions(state):
                probabilities = self.transition_probabilities[state][action]
                probability_sum = sum(float(probabilities.get(next_state, 0.0)) for next_state in self.states)

                if not math.isclose(probability_sum, 1.0, rel_tol=1e-9, abs_tol=1e-9):
                    raise ValueError(f"Transition probabilities for ({state}, {action}) must sum to 1.")

                if action not in self.rewards[state]:
                    raise ValueError(f"Missing reward definition for ({state}, {action}).")

                for next_state in self.states:
                    if next_state not in probabilities:
                        raise ValueError(f"Missing transition probability for ({state}, {action}, {next_state}).")
                    if next_state not in self.rewards[state][action]:
                        raise ValueError(f"Missing reward for ({state}, {action}, {next_state}).")
