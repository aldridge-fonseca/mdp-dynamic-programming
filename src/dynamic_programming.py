from __future__ import annotations

from dataclasses import dataclass, field

from .mdp import MarkovDecisionProcess


Policy = dict[str, dict[str, float]]
ValueTable = dict[str, float]
QTable = dict[str, dict[str, float]]


@dataclass
class DynamicProgrammingSolver:
    mdp: MarkovDecisionProcess
    convergence_threshold: float = 1e-6
    value_history: list[ValueTable] = field(default_factory=list)

    def initial_values(self) -> ValueTable:
        return {state: 0.0 for state in self.mdp.states}

    def random_policy(self) -> Policy:
        policy: Policy = {}
        for state in self.mdp.states:
            actions = self.mdp.actions(state)
            probability = 1.0 / len(actions)
            policy[state] = {action: probability for action in actions}
        return policy

    def compute_q_from_values(self, values: ValueTable) -> QTable:
        q_values: QTable = {}
        for state in self.mdp.states:
            q_values[state] = {}
            for action in self.mdp.actions(state):
                q_values[state][action] = sum(
                    probability * (
                        self.mdp.reward(state, action, next_state)
                        + self.mdp.gamma * values[next_state]
                    )
                    for next_state, probability in self.mdp.transitions(state, action)
                )
        return q_values

    def greedy_policy(self, values: ValueTable) -> Policy:
        q_values = self.compute_q_from_values(values)
        policy: Policy = {}
        for state in self.mdp.states:
            best_action = max(q_values[state], key=q_values[state].get)
            policy[state] = {
                action: 1.0 if action == best_action else 0.0
                for action in self.mdp.actions(state)
            }
        return policy

    def has_converged(self, old_values: ValueTable, new_values: ValueTable) -> bool:
        return all(
            abs(new_values[state] - old_values[state]) <= self.convergence_threshold
            for state in self.mdp.states
        )

    def value_iteration(self) -> tuple[ValueTable, Policy]:
        values = self.initial_values()
        self.value_history = [values.copy()]

        while True:
            old_values = values.copy()
            q_values = self.compute_q_from_values(old_values)
            values = {
                state: max(q_values[state].values())
                for state in self.mdp.states
            }
            self.value_history.append(values.copy())

            if self.has_converged(old_values, values):
                return values, self.greedy_policy(values)

    def evaluate_policy(self, policy: Policy) -> ValueTable:
        values = self.initial_values()

        while True:
            old_values = values.copy()
            values = {}

            for state in self.mdp.states:
                values[state] = sum(
                    action_probability
                    * sum(
                        transition_probability
                        * (
                            self.mdp.reward(state, action, next_state)
                            + self.mdp.gamma * old_values[next_state]
                        )
                        for next_state, transition_probability in self.mdp.transitions(state, action)
                    )
                    for action, action_probability in policy[state].items()
                )

            self.value_history.append(values.copy())

            if self.has_converged(old_values, values):
                return values

    def policy_iteration(self) -> tuple[ValueTable, Policy]:
        policy = self.random_policy()
        self.value_history = []

        while True:
            values = self.evaluate_policy(policy)
            improved_policy = self.greedy_policy(values)

            if improved_policy == policy:
                return values, policy

            policy = improved_policy
