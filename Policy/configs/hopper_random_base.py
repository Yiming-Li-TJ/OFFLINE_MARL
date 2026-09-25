"""Hopper-random policy experiment using an automatically trained Base WM."""

from copy import deepcopy

from .base import mopo_params


params = deepcopy(mopo_params)
params.update({
    'domain': 'hopper',
    'task': 'random-v2',
    'exp_name': 'hopper_random_base',
    'pipeline': {
        'wm_mode': 'base',
        'gpu': '-1',
        'gru_args': {'epochs': 100},
        'base_dynamics_args': {'epochs': 100},
        'base_obs_args': {'epochs': 100},
    },
})

params['kwargs'].update({
    'pool_load_max_size': 1000000,
    'real_ratio': 0.5,
    'rollout_length': 1,
    'n_agents': 3,
    'action_scheme': '3x1',
    'action_aggregation': 'concatenate',
    'use_pomdp': True,
    'use_latent_critic': True,
    'latent_dim': 64,
    'use_latent_wm_rollout': True,
    'latent_rollout_model_type': 'torch_bnn_observation',
    'latent_rollout_device': 'cpu',
    'lr': 3e-4,
})
