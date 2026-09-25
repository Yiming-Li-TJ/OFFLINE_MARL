import os

import numpy as np
import torch

from mopo.models.latent_base_dynamics import (
    build_transition_bnn_from_config,
    denormalize_outputs,
    normalize_inputs,
)
from mopo.models.latent_base_obs import build_observation_bnn_from_config


def _normalizer_array(normalizer, key, fallback_shape):
    if key not in normalizer:
        if key.endswith('std'):
            return np.ones((fallback_shape,), dtype=np.float32)
        return np.zeros((fallback_shape,), dtype=np.float32)
    return np.asarray(normalizer[key], dtype=np.float32)


class LatentWMEnv:
    """Rollout helper using a PyTorch ensemble dynamics BNN plus z->obs model."""

    def __init__(
            self,
            dynamics_model_path,
            observation_model_path,
            static_fns,
            device='cpu',
    ):
        if not os.path.exists(dynamics_model_path):
            raise FileNotFoundError(
                'Dynamics model not found: {}'.format(dynamics_model_path))
        if not os.path.exists(observation_model_path):
            raise FileNotFoundError(
                'Observation model not found: {}'.format(observation_model_path))

        self.dynamics_model_path = dynamics_model_path
        self.observation_model_path = observation_model_path
        self.static_fns = static_fns
        self.device = torch.device(device)

        transition_payload = torch.load(dynamics_model_path, map_location=self.device)
        self.transition_config = transition_payload['config']
        self.transition_model = build_transition_bnn_from_config(
            self.transition_config).to(self.device)
        self.transition_model.load_state_dict(
            transition_payload['model_state_dict'])
        self.transition_model.eval()
        self.transition_input_normalizer = transition_payload.get(
            'normalizer', {}).get('input', {})
        self.transition_target_normalizer = transition_payload.get(
            'normalizer', {}).get('target', {})
        self.elite_indices = transition_payload.get('elite_indices', None)
        if self.elite_indices is None:
            num_elites = int(self.transition_config.get('num_elites', 1))
            num_networks = int(self.transition_config['num_networks'])
            self.elite_indices = list(range(min(num_elites, num_networks)))
        self.elite_indices = np.asarray(self.elite_indices, dtype=np.int64)

        obs_payload = torch.load(observation_model_path, map_location=self.device)
        obs_config = obs_payload['config']
        self.z_dim = int(obs_config['z_dim'])
        self.obs_dim = int(obs_config['obs_dim'])
        self.obs_model = build_observation_bnn_from_config(obs_config).to(self.device)
        self.obs_model.load_state_dict(obs_payload['model_state_dict'])
        self.obs_model.eval()
        self.obs_normalizer = obs_payload.get('normalizer', {})
        default_obs_elites = list(range(min(
            int(obs_config.get('num_elites', 1)),
            int(obs_config.get('num_networks', 1)))))
        self.obs_elite_indices = np.asarray(
            obs_payload.get('elite_indices', default_obs_elites),
            dtype=np.int64)

        if int(self.transition_config['z_dim']) != self.z_dim:
            raise ValueError(
                'Transition z_dim {} does not match observation z_dim {}'.format(
                    self.transition_config['z_dim'], self.z_dim))
        self.action_dim = int(self.transition_config['act_dim'])

        print('[ LatentWMEnv ] Loaded dynamics model:',
              dynamics_model_path)
        print('[ LatentWMEnv ] Loaded observation model:',
              observation_model_path)
        print('[ LatentWMEnv ] z_dim={} obs_dim={} '
              'action_dim={} elites={} device={}'.format(
                  self.z_dim, self.obs_dim, self.action_dim,
                  self.elite_indices.tolist(), self.device))

    def _normalize_z(self, z):
        mean = _normalizer_array(self.obs_normalizer, 'z_mean', z.shape[-1])
        std = _normalizer_array(self.obs_normalizer, 'z_std', z.shape[-1])
        return (z - mean) / std

    def _denormalize_obs(self, obs):
        mean = _normalizer_array(self.obs_normalizer, 'obs_mean', obs.shape[-1])
        std = _normalizer_array(self.obs_normalizer, 'obs_std', obs.shape[-1])
        return obs * std + mean

    def decode_obs(self, z):
        single = z.ndim == 1
        if single:
            z = z[None]
        z_norm = self._normalize_z(z.astype(np.float32)).astype(np.float32)
        with torch.no_grad():
            z_t = torch.from_numpy(z_norm).to(self.device)
            means, _ = self.obs_model.predict(z_t, factored=True)
            obs = means[self.obs_elite_indices].mean(dim=0).cpu().numpy().astype(np.float32)
        obs = self._denormalize_obs(obs).astype(np.float32)
        return obs[0] if single else obs

    def step(self, z, act, deterministic=False):
        single = z.ndim == 1
        if single:
            z = z[None]
            act = act[None]

        z = z.astype(np.float32)
        act = act.astype(np.float32)
        inputs = np.concatenate([z, act], axis=-1).astype(np.float32)
        if inputs.shape[-1] != int(self.transition_config['input_dim']):
            raise ValueError(
                'Transition input dim mismatch: got {}, expected {}'.format(
                    inputs.shape[-1], self.transition_config['input_dim']))

        inputs_norm = normalize_inputs(
            inputs, self.transition_input_normalizer).astype(np.float32)
        with torch.no_grad():
            inputs_t = torch.from_numpy(inputs_norm).to(self.device)
            means_t, vars_t = self.transition_model.predict(
                inputs_t, factored=True)
            means = means_t.cpu().numpy().astype(np.float32)
            variances = vars_t.cpu().numpy().astype(np.float32)

        means, variances = denormalize_outputs(
            means, variances, self.transition_target_normalizer)
        means = means[self.elite_indices]
        variances = variances[self.elite_indices]
        stds = np.sqrt(np.maximum(variances, 1e-12))

        if deterministic:
            samples = np.mean(means, axis=0)
        else:
            ensemble_samples = means + np.random.normal(
                size=means.shape).astype(np.float32) * stds
            model_inds = np.random.randint(
                low=0, high=len(self.elite_indices), size=len(z))
            batch_inds = np.arange(len(z))
            samples = ensemble_samples[model_inds, batch_inds]

        rewards = samples[:, :1].astype(np.float32)
        delta_z = samples[:, 1:].astype(np.float32)
        next_z = (z + delta_z).astype(np.float32)
        obs = self.decode_obs(z).astype(np.float32)
        next_obs = self.decode_obs(next_z).astype(np.float32)
        terminals = self.static_fns.termination_fn(obs, act, next_obs)
        info = {
            'observations': obs,
            'next_observations': next_obs,
        }

        if single:
            return next_z[0], rewards[0], terminals[0], {
                key: value[0] if isinstance(value, np.ndarray) else value
                for key, value in info.items()
            }
        return next_z, rewards, terminals, info
