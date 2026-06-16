# MDP dynamic programming

A small Python project for solving finite Markov Decision Processes with value iteration and policy iteration.

The project loads an MDP from JSON, checks the transition probabilities, computes state values, and returns the greedy policy found by each dynamic programming method. It uses only the Python standard library.

## What it does

- Loads states, actions, rewards, transition probabilities, and discount factor from a JSON file.
- Validates that each state-action transition distribution sums to 1.
- Computes optimal state values with value iteration.
- Computes a policy through iterative policy evaluation and policy improvement.
- Prints both methods in a compact JSON format so the results are easy to compare.

## Project structure

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── examples/
│   └── sample_mdp.json
├── src/
│   ├── mdp.py
│   ├── dynamic_programming.py
│   └── run_solver.py
└── tests/
    └── test_dynamic_programming.py
```

## MDP file format

The solver expects a JSON file with three top-level fields:

- `gamma`: discount factor between 0 and 1.
- `transition_probabilities`: probability of each successor state for every state-action pair.
- `rewards`: reward for each state, action, and successor state.

A small example is included in `examples/sample_mdp.json`.

## How to run it

Create a virtual environment if you want to keep the project isolated:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Run the solver with the included sample MDP:

```bash
python -m src.run_solver --config examples/sample_mdp.json
```

Run the tests:

```bash
python -m unittest discover -s tests -v
```

## Example output

The output reports the final value table, deterministic greedy policy, and iteration count for each method.

```json
{
  "value_iteration": {
    "values": {
      "0": -6.6813,
      "1": -9.1896,
      "2": -11.0966
    },
    "policy": {
      "0": "right",
      "1": "left",
      "2": "right"
    },
    "iterations": 316
  }
}
```

## Key files

- `src/mdp.py`: defines the MDP data model and validates JSON input.
- `src/dynamic_programming.py`: implements value iteration, policy evaluation, and policy iteration.
- `src/run_solver.py`: runs both solvers and prints a JSON summary.
- `examples/sample_mdp.json`: provides a small MDP that can be used immediately.

## Reference

The implementation follows the standard Bellman expectation and Bellman optimality updates used for finite Markov Decision Processes.
