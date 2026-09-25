"""Hopper-random policy experiment using a jointly refined latent WM."""

from .hopper_random_base import params as base_params
from copy import deepcopy


params = deepcopy(base_params)
params.update({
    'exp_name': 'hopper_random_refined',
    'pipeline': {
        'wm_mode': 'refined',
        'gpu': '-1',
        'gru_args': {'epochs': 100},
        'base_dynamics_args': {'epochs': 100},
        'base_obs_args': {'epochs': 100},
        # Dataset identifiers only; the launcher resolves all NPZ paths.
        'refinement_datasets': [
            'random-v2', 'medium-v2', 'expert-v2', 'full-replay-v2',
        ],
        'refined_args': {
            'n_rounds': 50,
            'epochs_per_round': 1,
            'dynamics_pil_weight': 1.0,
            'obs_pil_weight': 1.0,
        },
    },
})
