"""Train a probabilistic ensemble decoder mapping latent state z_t to obs_t."""

import argparse
import csv
import json
import os
import sys
from typing import Dict, Tuple

import numpy as np
import torch
from tqdm import trange

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from Base_WM.ensemble_utils import (  # noqa: E402
    differentiable_pil,
    gaussian_nll,
    holdout_metrics,
    resolve_npz_path,
    score_from_metrics,
    select_device,
    to_serializable,
)
from mopo.models.latent_base_obs import EnsembleObservationBNN  # noqa: E402


EPS = 1e-6


def load_npz_z_obs(path: str) -> Tuple[np.ndarray, np.ndarray, str]:
    npz_path = resolve_npz_path(path)
    data = np.load(npz_path)
    missing = [key for key in ("z", "observations") if key not in data]
    if missing:
        raise KeyError("Missing keys {} in {}".format(missing, npz_path))
    z = data["z"].astype(np.float32)
    obs = data["observations"].astype(np.float32)
    if z.ndim != 2 or obs.ndim != 2 or len(z) != len(obs):
        raise ValueError("Invalid z/observations shapes in {}: {} / {}".format(
            npz_path, z.shape, obs.shape))
    return z, obs, npz_path


def compute_obs_normalizer(z: np.ndarray, obs: np.ndarray) -> Dict[str, np.ndarray]:
    return {
        "z_mean": z.mean(axis=0).astype(np.float32),
        "z_std": (z.std(axis=0) + EPS).astype(np.float32),
        "obs_mean": obs.mean(axis=0).astype(np.float32),
        "obs_std": (obs.std(axis=0) + EPS).astype(np.float32),
    }


def obs_normalizer_from_payload(payload, z, obs, recompute=False):
    """Restore an observation normalizer, or compute one from the current data."""
    if recompute:
        print("[ Normalizer ] recomputing observation statistics from merged data")
        return compute_obs_normalizer(z, obs)

    saved = payload.get("normalizer", {})
    required = ("z_mean", "z_std", "obs_mean", "obs_std")
    if all(key in saved for key in required):
        print("[ Normalizer ] using observation checkpoint statistics")
        return {key: np.asarray(saved[key], dtype=np.float32) for key in required}

    print("[ Normalizer ] observation checkpoint incomplete; using merged data")
    return compute_obs_normalizer(z, obs)


def normalize_obs(z, obs, normalizer):
    return (
        ((z - normalizer["z_mean"]) / normalizer["z_std"]).astype(np.float32),
        ((obs - normalizer["obs_mean"]) / normalizer["obs_std"]).astype(np.float32),
    )


def train(args):
    if args.pil_weight < 0 or args.nll_weight < 0 or args.logvar_reg < 0:
        raise ValueError("PIL, NLL, and logvar regularization weights must be non-negative")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = select_device(args.gpu)

    z, obs, npz_path = load_npz_z_obs(args.npz_path)
    normalizer = compute_obs_normalizer(z, obs) if args.normalize else {
        "z_mean": np.zeros(z.shape[1], dtype=np.float32),
        "z_std": np.ones(z.shape[1], dtype=np.float32),
        "obs_mean": np.zeros(obs.shape[1], dtype=np.float32),
        "obs_std": np.ones(obs.shape[1], dtype=np.float32),
    }
    z, obs = normalize_obs(z, obs, normalizer)

    permutation = np.random.permutation(len(z))
    n_holdout = max(1, int(len(z) * args.holdout_ratio))
    holdout_idx, train_idx = permutation[:n_holdout], permutation[n_holdout:]
    train_z = torch.from_numpy(z[train_idx]).to(device)
    train_obs = torch.from_numpy(obs[train_idx]).to(device)
    holdout_z = torch.from_numpy(z[holdout_idx]).to(device)
    holdout_obs = torch.from_numpy(obs[holdout_idx]).to(device)

    model = EnsembleObservationBNN(
        z_dim=z.shape[1], obs_dim=obs.shape[1], hidden_dim=args.hidden_dim,
        num_networks=args.num_networks, num_layers=args.num_layers,
        min_logvar=args.min_logvar, max_logvar=args.max_logvar).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = int(np.ceil(len(train_z) / float(args.batch_size)))
    eval_batch_size = max(args.batch_size, args.eval_batch_size)

    os.makedirs(args.save_dir, exist_ok=True)
    log_path = os.path.join(args.save_dir, args.log_name)
    params_path = os.path.join(args.save_dir, args.params_name)
    config = {
        "model_type": "ensemble_observation_bnn",
        "z_dim": int(z.shape[1]), "obs_dim": int(obs.shape[1]),
        "input_dim": int(z.shape[1]), "output_dim": int(obs.shape[1]),
        "hidden_dim": int(args.hidden_dim), "num_layers": int(args.num_layers),
        "num_networks": int(args.num_networks), "num_elites": int(args.num_elites),
        "min_logvar": float(args.min_logvar), "max_logvar": float(args.max_logvar),
        "normalize": bool(args.normalize),
    }
    with open(params_path, "w") as f:
        json.dump({**vars(args), "npz_path": npz_path, "config": config}, f, indent=2)
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow([
            "epoch", "train_total", "train_pil", "train_nll", "train_logvar_reg",
            "train_mse", "train_predictive_variance",
            "holdout_elite_mse", "holdout_ensemble_mse",
            "holdout_predictive_variance", "holdout_pil", "holdout_nll",
            "selection_metric", "selection_score", "elite_indices", "saved_best"])

    best_score = float("inf")
    best_payload = None
    stale = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = {key: 0.0 for key in (
            "total", "pil", "nll", "logvar_reg", "mse", "variance")}
        progress = trange(steps_per_epoch, desc="obs epoch {}/{}".format(epoch, args.epochs), leave=False)
        for _ in progress:
            bootstrap_idx = torch.randint(
                0, len(train_z),
                (args.num_networks, args.batch_size), device=device)
            aligned_idx = torch.randint(
                0, len(train_z), (args.batch_size,), device=device)
            bootstrap_mean, bootstrap_logvar = model(train_z[bootstrap_idx])
            nll = gaussian_nll(
                bootstrap_mean, bootstrap_logvar,
                train_obs[bootstrap_idx]) / args.num_networks
            aligned_mean, _ = model(train_z[aligned_idx])
            pil, mse, variance = differentiable_pil(
                aligned_mean, train_obs[aligned_idx])
            logvar_reg = args.logvar_reg * (
                model.max_logvar.sum() - model.min_logvar.sum())
            loss = args.pil_weight * pil + args.nll_weight * nll + logvar_reg
            optimizer.zero_grad()
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            values = {
                "total": loss, "pil": pil, "nll": nll,
                "logvar_reg": logvar_reg, "mse": mse, "variance": variance}
            for key, value in values.items():
                running[key] += float(value.detach().cpu())

        metrics = holdout_metrics(
            model, holdout_z, holdout_obs, eval_batch_size, args.num_elites)
        train_metrics = {
            key: value / max(steps_per_epoch, 1) for key, value in running.items()}
        score = score_from_metrics(metrics, args.selection_metric)
        improved = score < best_score
        if improved:
            best_score, stale = score, 0
            elites = metrics["elite_indices"].astype(np.int64).tolist()
            best_payload = {
                "model_state_dict": {
                    key: value.detach().cpu() for key, value in model.state_dict().items()},
                "config": config,
                "normalizer": to_serializable(normalizer),
                "elite_indices": elites,
                "holdout_mse": metrics["holdout_mse"].astype(np.float32).tolist(),
                "extra": {
                    "npz_path": npz_path, "epoch": epoch,
                    "training_objective": "PIL + Gaussian NLL + logvar regularization",
                    "pil_weight": float(args.pil_weight),
                    "nll_weight": float(args.nll_weight),
                    "logvar_reg": float(args.logvar_reg),
                    "best_selection_metric": args.selection_metric,
                    "best_selection_score": float(best_score),
                    "best_holdout_pil": float(metrics["holdout_pil"]),
                },
            }
            torch.save(best_payload, os.path.join(args.save_dir, args.output_name))
        else:
            stale += 1
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch, train_metrics["total"], train_metrics["pil"],
                train_metrics["nll"], train_metrics["logvar_reg"],
                train_metrics["mse"], train_metrics["variance"],
                metrics["holdout_elite_mse"], metrics["holdout_ensemble_mse"],
                metrics["holdout_predictive_variance"], metrics["holdout_pil"],
                metrics["holdout_nll"], args.selection_metric, score,
                " ".join(str(int(i)) for i in metrics["elite_indices"]), int(improved)])
        print("obs epoch {}/{} | train_total {:.6f} | train_pil {:.6f} | train_nll {:.6f} | elite_mse {:.6f} | pil {:.6f} | elites {}".format(
            epoch, args.epochs, train_metrics["total"], train_metrics["pil"],
            train_metrics["nll"], metrics["holdout_elite_mse"],
            metrics["holdout_pil"], metrics["elite_indices"].tolist()))
        if args.max_epochs_since_update > 0 and stale >= args.max_epochs_since_update:
            break
    if best_payload is None:
        raise RuntimeError("No observation checkpoint was produced")


def parse_args():
    parser = argparse.ArgumentParser(description="Train ensemble z -> observation model.")
    parser.add_argument("--npz-path", "--npz_path", required=True)
    parser.add_argument("--save-dir", "--save_dir", required=True)
    parser.add_argument("--output-name", default="observation_model.pt")
    parser.add_argument("--log-name", default="observation_training_log.csv")
    parser.add_argument("--params-name", default="observation_training_params.json")
    parser.add_argument("--num-networks", type=int, default=7)
    parser.add_argument("--num-elites", type=int, default=5)
    parser.add_argument("--hidden-dim", type=int, default=300)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=8192)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--max-epochs-since-update", type=int, default=10)
    parser.add_argument("--holdout-ratio", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=100.0)
    parser.add_argument("--logvar-reg", type=float, default=0.01)
    parser.add_argument("--pil-weight", type=float, default=1.0)
    parser.add_argument("--nll-weight", type=float, default=1.0)
    parser.add_argument("--selection-metric", choices=["elite_mse", "ensemble_mse", "pil"], default="elite_mse")
    parser.add_argument("--min-logvar", type=float, default=-10.0)
    parser.add_argument("--max-logvar", type=float, default=0.5)
    parser.add_argument("--no-normalize", dest="normalize", action="store_false")
    parser.set_defaults(normalize=True)
    parser.add_argument("--gpu", type=str, default="-1")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
