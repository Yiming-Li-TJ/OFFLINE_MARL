"""
Train a global recurrent latent world model from D4RL trajectories.

Example:
    python GRU/train_latent_world_model.py \
        --env hopper-medium-v2 \
        --save-path GRU/results/model.pt \
        --z-dim 64 \
        --seq-len 32 \
        --epochs 100 \
        --batch-size 256 \
        --gpu 0
"""

import argparse
import os
import sys
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from mopo.models.latent_world_model import LatentWorldModel, LatentWorldModelConfig
from GRU.d4rl_data import load_d4rl_transitions


EPS = 1e-6
GRU_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(GRU_DIR, "results")
DEFAULT_MODEL_PATH = os.path.join(RESULTS_DIR, "model.pt")

def split_trajectories(data: Dict[str, np.ndarray]) -> List[Dict[str, np.ndarray]]:
    trajectories = []
    start = 0
    n = len(data["observations"])
    done_flags = np.logical_or(data["terminals"].squeeze(-1) > 0.5,
                               data["timeouts"].squeeze(-1) > 0.5)

    for idx in range(n):
        if done_flags[idx] or idx == n - 1:
            end = idx + 1
            if end > start:
                trajectories.append({key: value[start:end] for key, value in data.items()})
            start = end
    return trajectories


def compute_normalizer(data: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return {
        "obs_mean": data["observations"].mean(axis=0).astype(np.float32),
        "obs_std": (data["observations"].std(axis=0) + EPS).astype(np.float32),
        "act_mean": data["actions"].mean(axis=0).astype(np.float32),
        "act_std": (data["actions"].std(axis=0) + EPS).astype(np.float32),
        "reward_mean": data["rewards"].mean(axis=0).astype(np.float32),
        "reward_std": (data["rewards"].std(axis=0) + EPS).astype(np.float32),
    }


def normalize_data(data: Dict[str, np.ndarray], normalizer: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    normalized = dict(data)
    normalized["observations"] = (data["observations"] - normalizer["obs_mean"]) / normalizer["obs_std"]
    normalized["next_observations"] = (
        data["next_observations"] - normalizer["obs_mean"]) / normalizer["obs_std"]
    normalized["actions"] = (data["actions"] - normalizer["act_mean"]) / normalizer["act_std"]
    normalized["rewards"] = (data["rewards"] - normalizer["reward_mean"]) / normalizer["reward_std"]
    return normalized


class TrajectorySequenceDataset(Dataset):
    def __init__(self, trajectories: List[Dict[str, np.ndarray]], seq_len: int):
        self.trajectories = trajectories
        self.seq_len = seq_len
        self.index = []
        for traj_id, traj in enumerate(trajectories):
            length = len(traj["observations"])
            if length == 0:
                continue
            for start in range(0, length, seq_len):
                self.index.append((traj_id, start, min(start + seq_len, length)))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, item: int) -> Dict[str, torch.Tensor]:
        traj_id, start, end = self.index[item]
        traj = self.trajectories[traj_id]
        length = end - start

        obs_dim = traj["observations"].shape[-1]
        act_dim = traj["actions"].shape[-1]

        observations = np.zeros((self.seq_len, obs_dim), dtype=np.float32)
        next_observations = np.zeros((self.seq_len, obs_dim), dtype=np.float32)
        actions = np.zeros((self.seq_len, act_dim), dtype=np.float32)
        prev_actions = np.zeros((self.seq_len, act_dim), dtype=np.float32)
        rewards = np.zeros((self.seq_len, 1), dtype=np.float32)
        mask = np.zeros((self.seq_len,), dtype=np.float32)

        observations[:length] = traj["observations"][start:end]
        next_observations[:length] = traj["next_observations"][start:end]
        actions[:length] = traj["actions"][start:end]
        rewards[:length] = traj["rewards"][start:end]
        mask[:length] = 1.0

        if start == 0:
            if length > 1:
                prev_actions[1:length] = traj["actions"][start:end - 1]
        else:
            prev_actions[0] = traj["actions"][start - 1]
            if length > 1:
                prev_actions[1:length] = traj["actions"][start:end - 1]

        return {
            "observations": torch.from_numpy(observations),
            "actions": torch.from_numpy(actions),
            "prev_actions": torch.from_numpy(prev_actions),
            "next_observations": torch.from_numpy(next_observations),
            "rewards": torch.from_numpy(rewards),
            "mask": torch.from_numpy(mask),
        }


def to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def normalizer_to_serializable(normalizer: Dict[str, np.ndarray]) -> Dict[str, List[float]]:
    return {key: value.astype(np.float32).tolist() for key, value in normalizer.items()}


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
        print("          This usually means PyTorch was built for an older CUDA")
        print("          architecture than your GPU, e.g. RTX 4080 sm_89.")
        print("          Falling back to CPU. Original CUDA error:")
        print("          {}".format(exc))
        return torch.device("cpu")


def train(args: argparse.Namespace) -> None:
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = select_device(args.gpu)

    raw_data = load_d4rl_transitions(args.env)
    normalizer = compute_normalizer(raw_data)
    data = normalize_data(raw_data, normalizer) if args.normalize else raw_data
    trajectories = split_trajectories(data)

    obs_dim = raw_data["observations"].shape[-1]
    act_dim = raw_data["actions"].shape[-1]
    config = LatentWorldModelConfig(
        obs_dim=obs_dim,
        act_dim=act_dim,
        z_dim=args.z_dim,
        hidden_dim=args.hidden_dim,
        encoder_hidden_dim=args.encoder_hidden_dim,
        lambda_z=args.lambda_z,
        lambda_reward=args.lambda_reward,
        lambda_recon=args.lambda_recon,
        normalize_inputs=args.normalize,
    )
    model = LatentWorldModel(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    dataset = TrajectorySequenceDataset(trajectories, seq_len=args.seq_len)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, drop_last=False)

    print("=" * 70)
    print("Latent World Model Training")
    print("=" * 70)
    print("env              :", args.env)
    print("trajectories     :", len(trajectories))
    print("sequence batches :", len(dataset))
    print("obs_dim/action   :", obs_dim, act_dim)
    print("z_dim            :", args.z_dim)
    print("device           :", device)
    print("=" * 70)

    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        sums = {"loss": 0.0, "obs_loss": 0.0, "z_loss": 0.0, "reward_loss": 0.0}
        count = 0

        iterator = tqdm(loader, desc=f"epoch {epoch}/{args.epochs}", leave=False)
        for batch in iterator:
            batch = to_device(batch, device)
            optimizer.zero_grad()
            loss, metrics = model.compute_loss(batch)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            batch_size = batch["observations"].shape[0]
            count += batch_size
            for key in sums:
                sums[key] += float(metrics[key].cpu()) * batch_size
            iterator.set_postfix(loss=float(metrics["loss"].cpu()))

        averages = {key: value / max(count, 1) for key, value in sums.items()}
        print(
            "epoch {}/{} | loss {:.6f} | obs {:.6f} | z {:.6f} | reward {:.6f}".format(
                epoch, args.epochs, averages["loss"], averages["obs_loss"],
                averages["z_loss"], averages["reward_loss"]))

        should_save = averages["loss"] < best_loss
        if should_save:
            best_loss = averages["loss"]
            os.makedirs(os.path.dirname(os.path.abspath(args.save_path)), exist_ok=True)
            model.save_checkpoint(
                args.save_path,
                normalizer=normalizer_to_serializable(normalizer),
                extra={
                    "env_name": args.env,
                    "best_loss": best_loss,
                    "epoch": epoch,
                    "seq_len": args.seq_len,
                },
            )
            print("  saved best checkpoint:", args.save_path)

    print("Training complete. Best loss: {:.6f}".format(best_loss))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train global latent world model from D4RL data.")
    parser.add_argument("--env", required=True, help="D4RL env name, e.g. hopper-medium-v2")
    parser.add_argument(
        "--save-path",
        default=DEFAULT_MODEL_PATH,
        help="Output .pt checkpoint path (default: GRU/results/model.pt)")
    parser.add_argument("--z-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--encoder-hidden-dim", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=10.0)
    parser.add_argument("--lambda-recon", type=float, default=1.0)
    parser.add_argument("--lambda-z", type=float, default=1.0)
    parser.add_argument("--lambda-reward", type=float, default=1.0)
    parser.add_argument("--no-normalize", dest="normalize", action="store_false")
    parser.set_defaults(normalize=True)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--gpu", type=str, default=None, help="GPU id, or -1 for CPU")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
