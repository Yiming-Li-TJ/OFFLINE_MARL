"""Gym registration hook for the retained D4RL Hopper policy pipeline."""


GYM_ENVIRONMENTS = ()


def register_environments():
    """D4RL performs the environment registration; no custom envs are needed."""
    return GYM_ENVIRONMENTS
