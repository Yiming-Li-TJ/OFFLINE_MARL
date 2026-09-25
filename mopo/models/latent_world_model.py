"""
Latent world model components for CTDE PO-MA-MOPO experiments.

The model learns a global recurrent latent state:

    z_t = E(o_t, a_{t-1}, z_{t-1})

and auxiliary dynamics heads:

    o_{t+1} = D(z_t, a_t)
    z_{t+1} = T_z(z_t, a_t)
    r_t     = T_r(z_t, a_t)

Stage 2 can use the cached z_t as the centralized critic state while keeping
each actor decentralized on local observations.
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


class LatentWorldModelConfig:
    def __init__(
            self,
            obs_dim: int,
            act_dim: int,
            z_dim: int = 64,
            hidden_dim: int = 256,
            encoder_hidden_dim: Optional[int] = None,
            lambda_z: float = 1.0,
            lambda_reward: float = 1.0,
            lambda_recon: float = 1.0,
            normalize_inputs: bool = True,
    ):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.z_dim = z_dim
        self.hidden_dim = hidden_dim
        self.encoder_hidden_dim = encoder_hidden_dim
        self.lambda_z = lambda_z
        self.lambda_reward = lambda_reward
        self.lambda_recon = lambda_recon
        self.normalize_inputs = normalize_inputs

    def to_dict(self) -> Dict:
        return {
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "z_dim": self.z_dim,
            "hidden_dim": self.hidden_dim,
            "encoder_hidden_dim": self.encoder_hidden_dim,
            "lambda_z": self.lambda_z,
            "lambda_reward": self.lambda_reward,
            "lambda_recon": self.lambda_recon,
            "normalize_inputs": self.normalize_inputs,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "LatentWorldModelConfig":
        return cls(**data)


class MLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int, num_layers: int = 2):
        super().__init__()
        layers = []
        last_dim = input_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(last_dim, hidden_dim))
            layers.append(nn.ReLU())
            last_dim = hidden_dim
        layers.append(nn.Linear(last_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LatentEncoder(nn.Module):
    """GRUCell encoder for global latent states."""

    def __init__(self, obs_dim: int, act_dim: int, z_dim: int, hidden_dim: Optional[int] = None):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.z_dim = z_dim
        self.hidden_dim = hidden_dim or z_dim

        self.input_proj = nn.Sequential(
            nn.Linear(obs_dim + act_dim, self.hidden_dim),
            nn.ReLU(),
        )
        self.gru = nn.GRUCell(self.hidden_dim, z_dim)

    def forward_step(
            self,
            obs_t: torch.Tensor,
            prev_action_t: torch.Tensor,
            prev_z_t: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([obs_t, prev_action_t], dim=-1)
        x = self.input_proj(x)
        return self.gru(x, prev_z_t)

    def forward_sequence(
            self,
            observations: torch.Tensor,
            prev_actions: torch.Tensor,
            initial_z: Optional[torch.Tensor] = None,
            mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode a batch of trajectories.

        Args:
            observations: [B, T, obs_dim]
            prev_actions: [B, T, act_dim], normally a_{t-1}; first step is zeros.
            initial_z: [B, z_dim], optional.
            mask: [B, T] with 1 for valid timesteps. Padded timesteps keep h.

        Returns:
            latents: [B, T, z_dim]
        """
        batch_size, horizon, _ = observations.shape
        if initial_z is None:
            z = observations.new_zeros(batch_size, self.z_dim)
        else:
            z = initial_z

        latents = []
        for t in range(horizon):
            next_z = self.forward_step(observations[:, t], prev_actions[:, t], z)
            if mask is not None:
                valid = mask[:, t].unsqueeze(-1)
                next_z = valid * next_z + (1.0 - valid) * z
            z = next_z
            latents.append(z)

        return torch.stack(latents, dim=1)


class ObservationDecoder(nn.Module):
    """Predicts next global observation from latent state and current action."""

    def __init__(self, z_dim: int, act_dim: int, obs_dim: int, hidden_dim: int):
        super().__init__()
        self.net = MLP(z_dim + act_dim, obs_dim, hidden_dim)

    def forward(self, z_t: torch.Tensor, action_t: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z_t, action_t], dim=-1))


class LatentTransitionRewardModel(nn.Module):
    """Predicts next latent state and scalar reward from z_t and a_t."""

    def __init__(self, z_dim: int, act_dim: int, hidden_dim: int):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(z_dim + act_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.z_head = nn.Linear(hidden_dim, z_dim)
        self.reward_head = nn.Linear(hidden_dim, 1)

    def forward(self, z_t: torch.Tensor, action_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.shared(torch.cat([z_t, action_t], dim=-1))
        return self.z_head(h), self.reward_head(h)


class LatentWorldModel(nn.Module):
    def __init__(self, config: LatentWorldModelConfig):
        super().__init__()
        self.config = config
        encoder_hidden = config.encoder_hidden_dim or config.hidden_dim
        self.encoder = LatentEncoder(
            obs_dim=config.obs_dim,
            act_dim=config.act_dim,
            z_dim=config.z_dim,
            hidden_dim=encoder_hidden,
        )
        self.observation_decoder = ObservationDecoder(
            z_dim=config.z_dim,
            act_dim=config.act_dim,
            obs_dim=config.obs_dim,
            hidden_dim=config.hidden_dim,
        )
        self.transition_reward = LatentTransitionRewardModel(
            z_dim=config.z_dim,
            act_dim=config.act_dim,
            hidden_dim=config.hidden_dim,
        )

    def encode_sequence(
            self,
            observations: torch.Tensor,
            prev_actions: torch.Tensor,
            initial_z: Optional[torch.Tensor] = None,
            mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.encoder.forward_sequence(observations, prev_actions, initial_z, mask)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        obs = batch["observations"]
        actions = batch["actions"]
        prev_actions = batch["prev_actions"]
        next_obs = batch["next_observations"]
        mask = batch.get("mask")

        z = self.encode_sequence(obs, prev_actions, mask=mask)

        batch_size, horizon, _ = obs.shape
        z_flat = z.reshape(batch_size * horizon, -1)
        actions_flat = actions.reshape(batch_size * horizon, -1)

        pred_next_obs = self.observation_decoder(z_flat, actions_flat)
        pred_next_z, pred_reward = self.transition_reward(z_flat, actions_flat)

        with torch.no_grad():
            target_next_z_steps = []
            for t in range(horizon):
                next_z_t = self.encoder.forward_step(next_obs[:, t], actions[:, t], z[:, t])
                if mask is not None:
                    valid = mask[:, t].unsqueeze(-1)
                    next_z_t = valid * next_z_t + (1.0 - valid) * z[:, t]
                target_next_z_steps.append(next_z_t)
            target_next_z = torch.stack(target_next_z_steps, dim=1)

        return {
            "z": z,
            "pred_next_obs": pred_next_obs.reshape(batch_size, horizon, -1),
            "pred_next_z": pred_next_z.reshape(batch_size, horizon, -1),
            "target_next_z": target_next_z,
            "pred_reward": pred_reward.reshape(batch_size, horizon, 1),
        }

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        outputs = self.forward(batch)
        mask = batch.get("mask")
        if mask is None:
            mask = torch.ones(batch["observations"].shape[:2], device=batch["observations"].device)
        mask = mask.unsqueeze(-1)
        denom = torch.clamp(mask.sum(), min=1.0)

        obs_error = (outputs["pred_next_obs"] - batch["next_observations"]).pow(2)
        z_error = (outputs["pred_next_z"] - outputs["target_next_z"].detach()).pow(2)
        reward_error = (outputs["pred_reward"] - batch["rewards"]).pow(2)

        obs_loss = (obs_error * mask).sum() / denom
        z_loss = (z_error * mask).sum() / denom
        reward_loss = (reward_error * mask).sum() / denom

        total_loss = (
            self.config.lambda_recon * obs_loss
            + self.config.lambda_z * z_loss
            + self.config.lambda_reward * reward_loss
        )
        metrics = {
            "loss": total_loss.detach(),
            "obs_loss": obs_loss.detach(),
            "z_loss": z_loss.detach(),
            "reward_loss": reward_loss.detach(),
        }
        return total_loss, metrics

    def save_checkpoint(self, path: str, normalizer: Optional[Dict] = None, extra: Optional[Dict] = None) -> None:
        payload = {
            "model_state_dict": self.state_dict(),
            "config": self.config.to_dict(),
            "normalizer": normalizer or {},
            "extra": extra or {},
        }
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(cls, path: str, map_location: Optional[str] = None) -> "LatentWorldModel":
        payload = torch.load(path, map_location=map_location)
        config = LatentWorldModelConfig.from_dict(payload["config"])
        model = cls(config)
        model.load_state_dict(payload["model_state_dict"])
        return model
