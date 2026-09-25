"""
Precompute z_t and z_{t+1} for a D4RL dataset using a trained latent world model.

The output .npz is intended for Stage 2 CTDE training:

    actor_i(local_obs_i) remains unchanged
    critic uses Q(z_t, joint_action_t)

Example:
    python GRU/precompute_latent_states.py \
        --env hopper-medium-v2 \
        --checkpoint GRU/results/model.pt \
        --output GRU/results/latents_full_replay.npz \
        --gpu 0
"""

import argparse
import os
import sys
from typing import Dict, List

import numpy as np
import torch
from tqdm import tqdm

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from mopo.models.latent_world_model import LatentWorldModel, LatentWorldModelConfig
from GRU.d4rl_data import load_d4rl_transitions


GRU_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(GRU_DIR, "results")
DEFAULT_MODEL_PATH = os.path.join(RESULTS_DIR, "model.pt")
DEFAULT_NPZ_PATH = os.path.join(RESULTS_DIR, "latents_full_replay.npz")

def split_index_ranges(data: Dict[str, np.ndarray]) -> List[range]:
    ranges = []
    start = 0
    n = len(data["observations"])
    done_flags = np.logical_or(data["terminals"].squeeze(-1) > 0.5,
                               data["timeouts"].squeeze(-1) > 0.5)
    for idx in range(n):
        if done_flags[idx] or idx == n - 1:
            end = idx + 1
            if end > start:
                ranges.append(range(start, end))
            start = end
    return ranges


def array_from_normalizer(normalizer: Dict, key: str, fallback_shape: int) -> np.ndarray:
    if key not in normalizer:
        if key.endswith("std"):
            return np.ones((fallback_shape,), dtype=np.float32)
        return np.zeros((fallback_shape,), dtype=np.float32)
    return np.asarray(normalizer[key], dtype=np.float32)


def normalize_obs(obs: np.ndarray, normalizer: Dict) -> np.ndarray:
    mean = array_from_normalizer(normalizer, "obs_mean", obs.shape[-1])
    std = array_from_normalizer(normalizer, "obs_std", obs.shape[-1])
    return (obs - mean) / std


def normalize_action(action: np.ndarray, normalizer: Dict) -> np.ndarray:
    mean = array_from_normalizer(normalizer, "act_mean", action.shape[-1])
    std = array_from_normalizer(normalizer, "act_std", action.shape[-1])
    return (action - mean) / std


def load_model(checkpoint_path: str, device: torch.device):
    payload = torch.load(checkpoint_path, map_location=device)
    config = LatentWorldModelConfig.from_dict(payload["config"])
    model = LatentWorldModel(config).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload


def select_device(gpu_arg) -> torch.device:
    if gpu_arg == "-1":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        return torch.device("cpu")

    device = torch.device("cuda")
    try:
        test = torch.zeros(1, device=device)
        _ = test + 1
        torch.cuda.synchronize()
        return device
    except RuntimeError as exc:
        print("\n[Warning] CUDA is visible but unusable in this environment.")
        print("          Falling back to CPU. Original CUDA error:")
        print("          {}".format(exc))
        return torch.device("cpu")


def precompute(args: argparse.Namespace) -> None:
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = select_device(args.gpu)

    model, payload = load_model(args.checkpoint, device)
    normalizer = payload.get("normalizer", {})
    data = load_d4rl_transitions(args.env)
    ranges = split_index_ranges(data)

    n = len(data["observations"])
    z_dim = model.config.z_dim
    latents = np.zeros((n, z_dim), dtype=np.float32)
    next_latents = np.zeros((n, z_dim), dtype=np.float32)

    print("=" * 70)
    print("Precompute Latent States")
    print("=" * 70)
    print("env         :", args.env)
    print("checkpoint  :", args.checkpoint)
    print("transitions :", n)
    print("trajectories:", len(ranges))
    print("z_dim       :", z_dim)
    print("device      :", device)
    print("=" * 70)

    with torch.no_grad():
        progress = tqdm(total=n, desc="transitions", mininterval=1.0)
        for idx_range in ranges:
            prev_z = torch.zeros(1, z_dim, device=device)
            prev_action = np.zeros((1, model.config.act_dim), dtype=np.float32)

            range_start = idx_range.start
            range_stop = idx_range.stop
            for start in range(range_start, range_stop, args.chunk_size):
                end = min(start + args.chunk_size, range_stop)

                obs = normalize_obs(data["observations"][start:end], normalizer)
                action = normalize_action(data["actions"][start:end], normalizer)
                next_obs = normalize_obs(data["next_observations"][start:end], normalizer)

                prev_actions = np.zeros_like(action)
                prev_actions[0:1] = prev_action
                if end - start > 1:
                    prev_actions[1:] = action[:-1]

                obs_t = torch.from_numpy(obs[None, ...]).to(device)
                prev_actions_t = torch.from_numpy(prev_actions[None, ...]).to(device)
                action_t = torch.from_numpy(action).to(device)
                next_obs_t = torch.from_numpy(next_obs).to(device)

                z_seq = model.encoder.forward_sequence(
                    obs_t, prev_actions_t, initial_z=prev_z)
                z_flat = z_seq.squeeze(0)
                next_z_flat = model.encoder.forward_step(
                    next_obs_t, action_t, z_flat)

                latents[start:end] = z_flat.cpu().numpy()
                next_latents[start:end] = next_z_flat.cpu().numpy()

                prev_z = z_flat[-1:].detach()
                prev_action = action[-1:]
                progress.update(end - start)
        progress.close()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    np.savez_compressed(
        args.output,
        z=latents,
        next_z=next_latents,
        observations=data["observations"],
        actions=data["actions"],
        next_observations=data["next_observations"],
        rewards=data["rewards"],
        terminals=data["terminals"],
        timeouts=data["timeouts"],
        env_name=np.asarray(args.env),
        checkpoint_path=np.asarray(args.checkpoint),
    )
    print("Saved:", args.output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Precompute D4RL latent states for CTDE critic training.")
    parser.add_argument("--env", required=True, help="D4RL env name, e.g. hopper-medium-v2")
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_MODEL_PATH,
        help="Trained latent world model .pt (default: GRU/results/model.pt)")
    parser.add_argument(
        "--output",
        default=DEFAULT_NPZ_PATH,
        help="Output .npz path (default: GRU/results/latents_full_replay.npz)")
    parser.add_argument("--gpu", type=str, default=None, help="GPU id, or -1 for CPU")
    parser.add_argument("--chunk-size", type=int, default=4096,
                        help="Number of consecutive transitions to encode per chunk")
    return parser.parse_args()


if __name__ == "__main__":
    precompute(parse_args())
