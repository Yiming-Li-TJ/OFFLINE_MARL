"""
Train the base PyTorch ensemble dynamics model from latent replay data.

This trains the base transition ensemble used by latent WM rollouts:

    z_t, action_t -> reward_t, delta_z_t

It saves dynamics_model.pt for the policy pipeline to load.
"""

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

from mopo.models.latent_base_dynamics import EnsembleTransitionBNN  # noqa: E402
from Base_WM.ensemble_utils import (  # noqa: E402
    compute_normalizer,
    differentiable_pil,
    gaussian_nll,
    holdout_metrics,
    normalize,
    resolve_npz_path,
    score_from_metrics,
    select_device,
    to_serializable,
)


def load_latent_npz(path: str) -> Tuple[np.ndarray, np.ndarray, Dict]:
    npz_path = resolve_npz_path(path)
    data = np.load(npz_path)
    required = ["z", "next_z", "actions", "rewards"]
    missing = [key for key in required if key not in data]
    if missing:
        raise KeyError("Missing keys {} in {}".format(missing, npz_path))

    z = data["z"].astype(np.float32)
    next_z = data["next_z"].astype(np.float32)
    actions = data["actions"].astype(np.float32)
    rewards = data["rewards"].astype(np.float32)
    if rewards.ndim == 1:
        rewards = rewards[:, None]

    if z.ndim != 2 or next_z.ndim != 2 or actions.ndim != 2 or rewards.ndim != 2:
        raise ValueError("Expected rank-2 arrays in {}".format(npz_path))
    if z.shape != next_z.shape:
        raise ValueError("z and next_z shapes differ: {} vs {}".format(z.shape, next_z.shape))
    if len(z) != len(actions) or len(z) != len(rewards):
        raise ValueError("Sample count mismatch in {}".format(npz_path))

    inputs = np.concatenate([z, actions], axis=-1).astype(np.float32)
    targets = np.concatenate([rewards, next_z - z], axis=-1).astype(np.float32)
    env_name = "unknown"
    if "env_name" in data and getattr(data["env_name"], "shape", None) == ():
        env_name = str(data["env_name"].item())
    meta = {
        "npz_path": npz_path,
        "env_name": env_name,
        "z_dim": int(z.shape[1]),
        "act_dim": int(actions.shape[1]),
        "input_dim": int(inputs.shape[1]),
        "output_dim": int(targets.shape[1]),
        "num_samples": int(len(inputs)),
    }
    return inputs, targets, meta


def train(args):
    if args.pil_weight < 0 or args.nll_weight < 0 or args.logvar_reg < 0:
        raise ValueError("PIL, NLL, and logvar regularization weights must be non-negative")
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = select_device(args.gpu)

    inputs, targets, meta = load_latent_npz(args.npz_path)
    input_normalizer = compute_normalizer(inputs) if args.normalize_inputs else {
        "mean": np.zeros(inputs.shape[1], dtype=np.float32),
        "std": np.ones(inputs.shape[1], dtype=np.float32),
    }
    target_normalizer = compute_normalizer(targets) if args.normalize_targets else {
        "mean": np.zeros(targets.shape[1], dtype=np.float32),
        "std": np.ones(targets.shape[1], dtype=np.float32),
    }
    inputs = normalize(inputs, input_normalizer)
    targets = normalize(targets, target_normalizer)

    n = len(inputs)
    permutation = np.random.permutation(n)
    n_holdout = max(1, int(n * args.holdout_ratio))
    holdout_idx = permutation[:n_holdout]
    train_idx = permutation[n_holdout:]

    train_inputs = torch.from_numpy(inputs[train_idx]).to(device)
    train_targets = torch.from_numpy(targets[train_idx]).to(device)
    holdout_inputs = torch.from_numpy(inputs[holdout_idx]).to(device)
    holdout_targets = torch.from_numpy(targets[holdout_idx]).to(device)

    model = EnsembleTransitionBNN(
        input_dim=meta["input_dim"],
        output_dim=meta["output_dim"],
        hidden_dim=args.hidden_dim,
        num_networks=args.num_networks,
        num_layers=args.num_layers,
        min_logvar=args.min_logvar,
        max_logvar=args.max_logvar,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print("=" * 70)
    print("PyTorch Latent Transition BNN Training")
    print("=" * 70)
    print("npz        :", meta["npz_path"])
    print("env        :", meta["env_name"])
    print("samples    :", n)
    print("train      :", len(train_idx))
    print("holdout    :", len(holdout_idx))
    print("input_dim  :", meta["input_dim"])
    print("output_dim :", meta["output_dim"])
    print("z_dim      :", meta["z_dim"])
    print("act_dim    :", meta["act_dim"])
    print("networks   :", args.num_networks)
    print("elites     :", args.num_elites)
    print("hidden_dim :", args.hidden_dim)
    print("device     :", device)
    print("=" * 70)

    best_score = float("inf")
    best_payload = None
    epochs_since_update = 0
    steps_per_epoch = int(np.ceil(len(train_inputs) / float(args.batch_size)))
    eval_batch_size = max(args.batch_size, 8192)
    os.makedirs(args.save_dir, exist_ok=True)
    log_path = os.path.join(args.save_dir, "training_log.csv")
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch", "train_total", "train_pil", "train_nll", "train_logvar_reg",
            "train_mse", "train_predictive_variance",
            "holdout_elite_mse", "holdout_ensemble_mse",
            "holdout_predictive_variance", "holdout_pil", "holdout_nll",
            "selection_metric", "selection_score", "elite_indices", "saved_best",
        ])

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = {key: 0.0 for key in (
            "total", "pil", "nll", "logvar_reg", "mse", "variance")}
        progress = trange(steps_per_epoch, desc="epoch {}/{}".format(epoch, args.epochs), leave=False)
        for _ in progress:
            bootstrap_idx = torch.randint(
                low=0,
                high=len(train_inputs),
                size=(args.num_networks, args.batch_size),
                device=device,
            )
            aligned_idx = torch.randint(
                0, len(train_inputs), (args.batch_size,), device=device)
            bootstrap_mean, bootstrap_logvar = model(train_inputs[bootstrap_idx])
            nll = gaussian_nll(
                bootstrap_mean, bootstrap_logvar,
                train_targets[bootstrap_idx]) / args.num_networks
            aligned_mean, _ = model(train_inputs[aligned_idx])
            pil, mse, variance = differentiable_pil(
                aligned_mean, train_targets[aligned_idx])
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
            progress.set_postfix(loss=running["total"] / max(progress.n + 1, 1))

        metrics = holdout_metrics(
            model, holdout_inputs, holdout_targets, eval_batch_size, args.num_elites)
        holdout_mse = metrics["holdout_mse"]
        elite_inds = metrics["elite_indices"]
        train_metrics = {
            key: value / max(steps_per_epoch, 1) for key, value in running.items()}
        score = score_from_metrics(metrics, args.selection_metric)
        print(
            "epoch {}/{} | train_total {:.6f} | train_pil {:.6f} | train_nll {:.6f} | holdout_elite_mse {:.6f} | "
            "ensemble_mse {:.6f} | var {:.6f} | pil {:.6f} | nll {:.6f} | elites {}".format(
                epoch, args.epochs, train_metrics["total"], train_metrics["pil"],
                train_metrics["nll"], metrics["holdout_elite_mse"],
                metrics["holdout_ensemble_mse"], metrics["holdout_predictive_variance"],
                metrics["holdout_pil"], metrics["holdout_nll"], elite_inds.tolist()))

        saved_best = False
        if score < best_score:
            best_score = score
            epochs_since_update = 0
            saved_best = True
            best_payload = {
                "model_state_dict": {
                    key: value.detach().cpu()
                    for key, value in model.state_dict().items()
                },
                "config": {
                    "input_dim": int(meta["input_dim"]),
                    "output_dim": int(meta["output_dim"]),
                    "z_dim": int(meta["z_dim"]),
                    "act_dim": int(meta["act_dim"]),
                    "hidden_dim": int(args.hidden_dim),
                    "num_layers": int(args.num_layers),
                    "num_networks": int(args.num_networks),
                    "num_elites": int(args.num_elites),
                    "normalize_inputs": bool(args.normalize_inputs),
                    "normalize_targets": bool(args.normalize_targets),
                    "min_logvar": float(args.min_logvar),
                    "max_logvar": float(args.max_logvar),
                },
                "normalizer": {
                    "input": to_serializable(input_normalizer),
                    "target": to_serializable(target_normalizer),
                },
                "elite_indices": elite_inds.astype(np.int64).tolist(),
                "holdout_mse": holdout_mse.astype(np.float32).tolist(),
                "extra": {
                    "training_objective": "PIL + Gaussian NLL + logvar regularization",
                    "pil_weight": float(args.pil_weight),
                    "nll_weight": float(args.nll_weight),
                    "logvar_reg": float(args.logvar_reg),
                    "npz_path": meta["npz_path"],
                    "env_name": meta["env_name"],
                    "best_selection_metric": args.selection_metric,
                    "best_selection_score": float(best_score),
                    "best_holdout_elite_mse": float(metrics["holdout_elite_mse"]),
                    "best_holdout_ensemble_mse": float(metrics["holdout_ensemble_mse"]),
                    "best_holdout_predictive_variance": float(metrics["holdout_predictive_variance"]),
                    "best_holdout_pil": float(metrics["holdout_pil"]),
                    "best_holdout_nll": float(metrics["holdout_nll"]),
                    "epoch": int(epoch),
                },
            }
            save_path = os.path.join(args.save_dir, args.output_name)
            torch.save(best_payload, save_path)
            print("  saved best checkpoint:", save_path)
        else:
            epochs_since_update += 1

        with open(log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch,
                "{:.10f}".format(train_metrics["total"]),
                "{:.10f}".format(train_metrics["pil"]),
                "{:.10f}".format(train_metrics["nll"]),
                "{:.10f}".format(train_metrics["logvar_reg"]),
                "{:.10f}".format(train_metrics["mse"]),
                "{:.10f}".format(train_metrics["variance"]),
                "{:.10f}".format(metrics["holdout_elite_mse"]),
                "{:.10f}".format(metrics["holdout_ensemble_mse"]),
                "{:.10f}".format(metrics["holdout_predictive_variance"]),
                "{:.10f}".format(metrics["holdout_pil"]),
                "{:.10f}".format(metrics["holdout_nll"]),
                args.selection_metric,
                "{:.10f}".format(score),
                " ".join(str(int(i)) for i in elite_inds.tolist()),
                int(saved_best),
            ])

        if args.max_epochs_since_update > 0 and epochs_since_update >= args.max_epochs_since_update:
            print("Early stopping after {} epochs without improvement.".format(
                epochs_since_update))
            break

    if best_payload is None:
        raise RuntimeError("No checkpoint was saved.")
    print("Training complete. Best {}: {:.6f}".format(args.selection_metric, best_score))
    print("Checkpoint:", os.path.join(args.save_dir, args.output_name))
    print("Training log:", log_path)

    params_path = os.path.join(args.save_dir, "dynamics_model_params.json")
    params = vars(args).copy()
    params.update(meta)
    with open(params_path, "w") as f:
        json.dump(params, f, indent=2)
    print("Params:", params_path)


def parse_args():
    parser = argparse.ArgumentParser(description="Train PyTorch latent dynamics BNN from latent npz.")
    parser.add_argument("--npz-path", "--npz_path", required=True,
                        help="latents_full_replay.npz or a directory containing it")
    parser.add_argument("--save-dir", "--save_dir", required=True)
    parser.add_argument("--output-name", default="dynamics_model.pt")
    parser.add_argument("--num-networks", "--num_networks", type=int, default=7)
    parser.add_argument("--num-elites", "--num_elites", type=int, default=5)
    parser.add_argument("--hidden-dim", "--hidden_dim", type=int, default=300)
    parser.add_argument("--num-layers", "--num_layers", type=int, default=4)
    parser.add_argument("--batch-size", "--batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--max-epochs-since-update", "--max_epochs_since_update", type=int, default=10)
    parser.add_argument("--holdout-ratio", "--holdout_ratio", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", "--weight_decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", "--grad_clip", type=float, default=100.0)
    parser.add_argument("--logvar-reg", "--logvar_reg", type=float, default=0.01)
    parser.add_argument("--pil-weight", type=float, default=1.0)
    parser.add_argument("--nll-weight", type=float, default=1.0)
    parser.add_argument("--selection-metric", choices=["elite_mse", "ensemble_mse", "pil"],
                        default="elite_mse",
                        help="Metric used for checkpoint selection and early stopping.")
    parser.add_argument("--min-logvar", "--min_logvar", type=float, default=-10.0)
    parser.add_argument("--max-logvar", "--max_logvar", type=float, default=0.5)
    parser.add_argument("--no-normalize-inputs", dest="normalize_inputs", action="store_false")
    parser.add_argument("--no-normalize-targets", dest="normalize_targets", action="store_false")
    parser.set_defaults(normalize_inputs=True, normalize_targets=True)
    parser.add_argument("--gpu", type=str, default="-1")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
