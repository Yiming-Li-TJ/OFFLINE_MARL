"""Canonical D4RL transition loading shared by all GRU stages."""

from typing import Dict

import numpy as np


def load_d4rl_transitions(env_name: str) -> Dict[str, np.ndarray]:
    """Return one consistently ordered qlearning transition table."""
    import d4rl
    import gym

    env = gym.make(env_name)
    try:
        dataset = d4rl.qlearning_dataset(env)
    finally:
        env.close()

    n = len(dataset["observations"])
    terminals = dataset.get("terminals", np.zeros(n, dtype=np.float32))
    timeouts = dataset.get("timeouts", np.zeros(n, dtype=np.float32))
    return {
        "observations": dataset["observations"].astype(np.float32),
        "actions": dataset["actions"].astype(np.float32),
        "next_observations": dataset["next_observations"].astype(np.float32),
        "rewards": dataset["rewards"].reshape(-1, 1).astype(np.float32),
        "terminals": terminals.reshape(-1, 1).astype(np.float32),
        "timeouts": timeouts.reshape(-1, 1).astype(np.float32),
    }
