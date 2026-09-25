"""
Jointly refine latent dynamics and observation models while saving every round.

The defaults reproduce the hopper_full_replay 4-npz fine-tuning setup without
overwriting the existing directory. A "round" is a checkpoint interval in the
continuous fine-tuning run; with --n-rounds 50 --epochs-per-round 1 it records
one snapshot per epoch.
"""

import argparse
import csv
import json
import os
import sys
from datetime import datetime

import numpy as np
import torch


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from Base_WM.train_base_obs import (  # noqa: E402
    load_npz_z_obs,
    normalize_obs as normalize_observation,
    obs_normalizer_from_payload as observation_normalizer_from_payload,
)
from Base_WM.ensemble_utils import (  # noqa: E402
    differentiable_pil,
    holdout_metrics as transition_holdout_metrics,
    normalize as normalize_transition,
    normalizer_from_payload as transition_normalizer_from_payload,
    score_from_metrics as transition_score_from_metrics,
    select_device,
    to_serializable as transition_normalizer_to_serializable,
)
from Base_WM.train_base_dynamics import load_latent_npz  # noqa: E402
from mopo.models.latent_base_dynamics import (  # noqa: E402
    build_transition_bnn_from_config,
)
from mopo.models.latent_base_obs import build_observation_bnn_from_config  # noqa: E402


observation_normalizer_to_serializable = transition_normalizer_to_serializable


def resolve_output_root(base_dir):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = "{}_round_snapshots_{}".format(base_dir.rstrip("/"), timestamp)
    os.makedirs(output_root, exist_ok=False)
    return output_root


def prepare_output_root(path):
    if os.path.exists(path) and os.listdir(path):
        raise FileExistsError(
            "Output root already exists and is not empty: {}".format(path))
    os.makedirs(path, exist_ok=True)


def load_transition_state(args, device):
    payload = torch.load(args.dynamics_checkpoint, map_location=device)
    config = payload["config"]
    model = build_transition_bnn_from_config(config).to(device)
    model.load_state_dict(payload["model_state_dict"])

    inputs_list, targets_list, metas = [], [], []
    for path in args.npz_paths:
        inputs, targets, meta = load_latent_npz(path)
        if int(config["input_dim"]) != inputs.shape[1] or int(config["output_dim"]) != targets.shape[1]:
            raise ValueError(
                "Transition dim mismatch for {}: inputs/targets {} / {}, checkpoint expects {} / {}".format(
                    path, inputs.shape[1], targets.shape[1], config["input_dim"], config["output_dim"]))
        inputs_list.append(inputs)
        targets_list.append(targets)
        metas.append(meta)

    inputs = np.concatenate(inputs_list, axis=0).astype(np.float32)
    targets = np.concatenate(targets_list, axis=0).astype(np.float32)
    input_normalizer = transition_normalizer_from_payload(
        payload, "input", inputs, args.recompute_transition_normalizer)
    target_normalizer = transition_normalizer_from_payload(
        payload, "target", targets, args.recompute_transition_normalizer)
    inputs = normalize_transition(inputs, input_normalizer)
    targets = normalize_transition(targets, target_normalizer)

    n = len(inputs)
    permutation = np.random.permutation(n)
    n_holdout = max(1, int(n * args.transition_holdout_ratio))
    holdout_idx = permutation[:n_holdout]
    train_idx = permutation[n_holdout:]

    return {
        "payload": payload,
        "config": config,
        "model": model,
        "train_inputs": torch.from_numpy(inputs[train_idx]).to(device),
        "train_targets": torch.from_numpy(targets[train_idx]).to(device),
        "holdout_inputs": torch.from_numpy(inputs[holdout_idx]).to(device),
        "holdout_targets": torch.from_numpy(targets[holdout_idx]).to(device),
        "input_normalizer": input_normalizer,
        "target_normalizer": target_normalizer,
        "metas": metas,
        "train_elite_indices": payload.get(
            "elite_indices",
            list(range(min(
                int(config["num_elites"]), int(config["num_networks"]))))),
        "train_samples": int(len(train_idx)),
        "holdout_samples": int(len(holdout_idx)),
        "samples": int(n),
    }


def eval_transition(state, args):
    metrics = transition_holdout_metrics(
        state["model"],
        state["holdout_inputs"],
        state["holdout_targets"],
        max(args.transition_batch_size, args.eval_batch_size),
        int(state["config"]["num_elites"]))
    metrics["selection_score"] = transition_score_from_metrics(
        metrics, args.transition_selection_metric)
    return metrics


def save_transition_snapshot(state, path, args, round_i, global_epoch, metrics):
    payload = {
        "model_state_dict": {
            key: value.detach().cpu()
            for key, value in state["model"].state_dict().items()
        },
        "config": dict(state["config"]),
        "normalizer": {
            "input": transition_normalizer_to_serializable(state["input_normalizer"]),
            "target": transition_normalizer_to_serializable(state["target_normalizer"]),
        },
        "elite_indices": metrics["elite_indices"].astype(np.int64).tolist(),
        "holdout_mse": metrics["holdout_mse"].astype(np.float32).tolist(),
        "extra": {
            "source_checkpoint": args.dynamics_checkpoint,
            "npz_paths": [meta["npz_path"] for meta in state["metas"]],
            "env_names": [meta["env_name"] for meta in state["metas"]],
            "round": int(round_i),
            "global_epoch": int(global_epoch),
            "selection_metric": args.transition_selection_metric,
            "selection_score": float(metrics["selection_score"]),
            "holdout_elite_mse": float(metrics["holdout_elite_mse"]),
            "holdout_ensemble_mse": float(metrics["holdout_ensemble_mse"]),
            "holdout_predictive_variance": float(metrics["holdout_predictive_variance"]),
            "holdout_pil": float(metrics["holdout_pil"]),
            "holdout_nll": float(metrics["holdout_nll"]),
            "joint_objective": "dynamics_pil + observation_pil",
            "dynamics_pil_weight": float(args.dynamics_pil_weight),
            "obs_pil_weight": float(args.obs_pil_weight),
            "recompute_normalizer": bool(args.recompute_transition_normalizer),
        },
    }
    torch.save(payload, path)


def load_observation_state(args, device):
    z_parts, obs_parts, resolved_paths = [], [], []
    for path in args.npz_paths:
        z, obs, npz_path = load_npz_z_obs(path)
        z_parts.append(z)
        obs_parts.append(obs)
        resolved_paths.append(npz_path)

    z = np.concatenate(z_parts, axis=0).astype(np.float32)
    obs = np.concatenate(obs_parts, axis=0).astype(np.float32)
    payload = torch.load(args.observation_checkpoint, map_location=device)
    config = payload["config"]
    if int(config["z_dim"]) != z.shape[1] or int(config["obs_dim"]) != obs.shape[1]:
        raise ValueError(
            "Observation dim mismatch: checkpoint z/obs {} / {}, data {} / {}".format(
                config["z_dim"], config["obs_dim"], z.shape[1], obs.shape[1]))

    model = build_observation_bnn_from_config(config).to(device)
    model.load_state_dict(payload["model_state_dict"])
    normalizer = observation_normalizer_from_payload(
        payload, z, obs, args.recompute_observation_normalizer)
    z_norm, obs_norm = normalize_observation(z, obs, normalizer)

    n = len(z_norm)
    permutation = np.random.permutation(n)
    n_holdout = max(1, int(n * args.observation_holdout_ratio))
    holdout_idx = permutation[:n_holdout]
    train_idx = permutation[n_holdout:]

    return {
        "payload": payload,
        "config": config,
        "model": model,
        "train_z": torch.from_numpy(z_norm[train_idx]).to(device),
        "train_obs": torch.from_numpy(obs_norm[train_idx]).to(device),
        "holdout_z": torch.from_numpy(z_norm[holdout_idx]).to(device),
        "holdout_obs": torch.from_numpy(obs_norm[holdout_idx]).to(device),
        "normalizer": normalizer,
        "npz_paths": resolved_paths,
        "train_elite_indices": payload.get(
            "elite_indices",
            list(range(min(
                int(config["num_elites"]), int(config["num_networks"]))))),
        "train_samples": int(len(train_idx)),
        "holdout_samples": int(len(holdout_idx)),
        "samples": int(n),
    }


def train_joint_pil_epoch(transition_state, observation_state, optimizer, args, device):
    """Update both ensembles with one differentiable joint PIL objective."""
    transition_model = transition_state["model"]
    observation_model = observation_state["model"]
    transition_model.train()
    observation_model.train()

    transition_inputs = transition_state["train_inputs"]
    transition_targets = transition_state["train_targets"]
    observation_inputs = observation_state["train_z"]
    observation_targets = observation_state["train_obs"]
    transition_steps = int(np.ceil(
        len(transition_inputs) / float(args.transition_batch_size)))
    observation_steps = int(np.ceil(
        len(observation_inputs) / float(args.observation_batch_size)))
    steps = max(transition_steps, observation_steps)
    totals = {
        "joint_pil": 0.0,
        "transition_pil": 0.0,
        "transition_mse": 0.0,
        "transition_variance": 0.0,
        "observation_pil": 0.0,
        "observation_mse": 0.0,
        "observation_variance": 0.0,
    }

    for _ in range(steps):
        transition_idx = torch.randint(
            0, len(transition_inputs),
            (args.transition_batch_size,), device=device)
        observation_idx = torch.randint(
            0, len(observation_inputs),
            (args.observation_batch_size,), device=device)

        transition_mean, _ = transition_model(
            transition_inputs[transition_idx])
        observation_mean, _ = observation_model(
            observation_inputs[observation_idx])
        transition_pil, transition_mse, transition_variance = differentiable_pil(
            transition_mean, transition_targets[transition_idx],
            transition_state["train_elite_indices"])
        observation_pil, observation_mse, observation_variance = differentiable_pil(
            observation_mean, observation_targets[observation_idx],
            observation_state["train_elite_indices"])
        joint_pil = (
            args.dynamics_pil_weight * transition_pil
            + args.obs_pil_weight * observation_pil)

        optimizer.zero_grad()
        joint_pil.backward()
        if args.transition_grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                transition_model.parameters(), args.transition_grad_clip)
        if args.observation_grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                observation_model.parameters(), args.observation_grad_clip)
        optimizer.step()

        values = {
            "joint_pil": joint_pil,
            "transition_pil": transition_pil,
            "transition_mse": transition_mse,
            "transition_variance": transition_variance,
            "observation_pil": observation_pil,
            "observation_mse": observation_mse,
            "observation_variance": observation_variance,
        }
        for key, value in values.items():
            totals[key] += float(value.detach().cpu())
    return {key: value / max(steps, 1) for key, value in totals.items()}


def eval_observation(state, args):
    metrics = transition_holdout_metrics(
        state["model"], state["holdout_z"], state["holdout_obs"],
        max(args.eval_batch_size, args.observation_batch_size),
        int(state["config"]["num_elites"]))
    metrics["selection_score"] = transition_score_from_metrics(
        metrics, args.observation_selection_metric)
    return metrics


def save_observation_snapshot(state, path, args, round_i, global_epoch, metrics):
    payload = {
        "model_state_dict": {
            key: value.detach().cpu()
            for key, value in state["model"].state_dict().items()
        },
        "config": dict(state["config"]),
        "normalizer": observation_normalizer_to_serializable(state["normalizer"]),
        "elite_indices": metrics["elite_indices"].astype(np.int64).tolist(),
        "holdout_mse": metrics["holdout_mse"].astype(np.float32).tolist(),
        "extra": {
            "source_checkpoint": args.observation_checkpoint,
            "npz_paths": state["npz_paths"],
            "round": int(round_i),
            "global_epoch": int(global_epoch),
            "selection_metric": args.observation_selection_metric,
            "selection_score": float(metrics["selection_score"]),
            "holdout_elite_mse": float(metrics["holdout_elite_mse"]),
            "holdout_ensemble_mse": float(metrics["holdout_ensemble_mse"]),
            "holdout_predictive_variance": float(metrics["holdout_predictive_variance"]),
            "holdout_pil": float(metrics["holdout_pil"]),
            "joint_objective": "dynamics_pil + observation_pil",
            "dynamics_pil_weight": float(args.dynamics_pil_weight),
            "obs_pil_weight": float(args.obs_pil_weight),
            "recompute_normalizer": bool(args.recompute_observation_normalizer),
        },
    }
    torch.save(payload, path)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune latent dynamics+observation WM and save every round.")
    parser.add_argument("--npz-paths", nargs="+", default=[
        "wm/hopper_full_replay/latents_full_replay.npz",
        "wm/hopper_random/latents_full_replay.npz",
        "wm/hopper_expert/latents_full_replay.npz",
        "wm/hopper_medium/latents_full_replay.npz",
    ])
    parser.add_argument("--dynamics-checkpoint", default=
                        "wm/hopper_full_replay/base/dynamics_model.pt")
    parser.add_argument("--observation-checkpoint", default=
                        "wm/hopper_full_replay/latent_bnn_wm_r50_e5/observation_model.pt")
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--output-base", default=
                        "wm/hopper_full_replay/latent_torch_bnn_wm_finetuned_4npz")
    parser.add_argument("--n-rounds", type=int, default=50)
    parser.add_argument("--epochs-per-round", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=str, default="-1")
    parser.add_argument("--eval-batch-size", type=int, default=8192)
    parser.add_argument("--dynamics-pil-weight", type=float, default=1.0)
    parser.add_argument("--obs-pil-weight", type=float, default=1.0)

    parser.add_argument("--transition-batch-size", type=int, default=256)
    parser.add_argument("--transition-holdout-ratio", type=float, default=0.2)
    parser.add_argument("--transition-lr", type=float, default=1e-3)
    parser.add_argument("--transition-weight-decay", type=float, default=0.0)
    parser.add_argument("--transition-grad-clip", type=float, default=100.0)
    parser.add_argument("--transition-selection-metric",
                        choices=["elite_mse", "ensemble_mse", "pil"],
                        default="elite_mse")
    parser.add_argument("--recompute-transition-normalizer", action="store_true")

    parser.add_argument("--observation-batch-size", type=int, default=1024)
    parser.add_argument("--observation-holdout-ratio", type=float, default=0.01)
    parser.add_argument("--observation-lr", type=float, default=3e-4)
    parser.add_argument("--observation-weight-decay", type=float, default=0.0)
    parser.add_argument("--observation-grad-clip", type=float, default=10.0)
    parser.add_argument("--observation-selection-metric",
                        choices=["elite_mse", "ensemble_mse", "pil"],
                        default="elite_mse")
    parser.add_argument("--recompute-observation-normalizer", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.dynamics_pil_weight < 0 or args.obs_pil_weight < 0:
        raise ValueError("PIL weights must be non-negative")
    if args.dynamics_pil_weight == 0 and args.obs_pil_weight == 0:
        raise ValueError("At least one PIL weight must be positive")
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = select_device(args.gpu)
    output_root = args.output_root or resolve_output_root(args.output_base)
    prepare_output_root(output_root)

    transition_state = load_transition_state(args, device)
    observation_state = load_observation_state(args, device)
    joint_optimizer = torch.optim.Adam([
        {
            "params": transition_state["model"].parameters(),
            "lr": args.transition_lr,
            "weight_decay": args.transition_weight_decay,
        },
        {
            "params": observation_state["model"].parameters(),
            "lr": args.observation_lr,
            "weight_decay": args.observation_weight_decay,
        },
    ])

    params = vars(args).copy()
    params["output_root_resolved"] = output_root
    params["device"] = str(device)
    params["transition_samples"] = transition_state["samples"]
    params["transition_train_samples"] = transition_state["train_samples"]
    params["transition_holdout_samples"] = transition_state["holdout_samples"]
    params["observation_samples"] = observation_state["samples"]
    params["observation_train_samples"] = observation_state["train_samples"]
    params["observation_holdout_samples"] = observation_state["holdout_samples"]
    with open(os.path.join(output_root, "round_finetune_params.json"), "w") as f:
        json.dump(params, f, indent=2)

    log_path = os.path.join(output_root, "round_pil_log.csv")
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "round", "global_epoch",
            "joint_train_pil",
            "transition_train_pil", "transition_elite_mse",
            "transition_ensemble_mse", "transition_predictive_variance",
            "transition_pil", "transition_nll", "transition_selection_score",
            "transition_elite_indices",
            "observation_train_pil", "observation_elite_mse",
            "observation_predictive_variance", "observation_pil",
            "observation_selection_score",
            "round_dir",
        ])

    print("=" * 70)
    print("Round-snapshot latent WM fine-tuning")
    print("output_root:", output_root)
    print("rounds     :", args.n_rounds)
    print("epochs/rd  :", args.epochs_per_round)
    print("device     :", device)
    print("=" * 70)

    global_epoch = 0
    for round_i in range(1, args.n_rounds + 1):
        joint_train = None
        for _ in range(args.epochs_per_round):
            global_epoch += 1
            joint_train = train_joint_pil_epoch(
                transition_state, observation_state,
                joint_optimizer, args, device)

        transition_metrics = eval_transition(transition_state, args)
        observation_metrics = eval_observation(observation_state, args)
        transition_state["train_elite_indices"] = transition_metrics[
            "elite_indices"].astype(np.int64).tolist()
        observation_state["train_elite_indices"] = observation_metrics[
            "elite_indices"].astype(np.int64).tolist()
        round_dir = os.path.join(output_root, "round_{:03d}".format(round_i))
        os.makedirs(round_dir, exist_ok=False)
        save_transition_snapshot(
            transition_state,
            os.path.join(round_dir, "dynamics_model.pt"),
            args, round_i, global_epoch, transition_metrics)
        save_observation_snapshot(
            observation_state,
            os.path.join(round_dir, "observation_model.pt"),
            args, round_i, global_epoch, observation_metrics)
        with open(os.path.join(round_dir, "metrics.json"), "w") as f:
            json.dump({
                "round": int(round_i),
                "global_epoch": int(global_epoch),
                "joint_train": joint_train,
                "transition": {
                    key: (value.tolist() if hasattr(value, "tolist") else value)
                    for key, value in transition_metrics.items()
                },
                "observation": {
                    key: (value.tolist() if hasattr(value, "tolist") else value)
                    for key, value in observation_metrics.items()
                },
            }, f, indent=2)

        with open(log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                round_i,
                global_epoch,
                "{:.10f}".format(joint_train["joint_pil"]),
                "{:.10f}".format(joint_train["transition_pil"]),
                "{:.10f}".format(transition_metrics["holdout_elite_mse"]),
                "{:.10f}".format(transition_metrics["holdout_ensemble_mse"]),
                "{:.10f}".format(transition_metrics["holdout_predictive_variance"]),
                "{:.10f}".format(transition_metrics["holdout_pil"]),
                "{:.10f}".format(transition_metrics["holdout_nll"]),
                "{:.10f}".format(transition_metrics["selection_score"]),
                " ".join(str(int(i)) for i in transition_metrics["elite_indices"].tolist()),
                "{:.10f}".format(joint_train["observation_pil"]),
                "{:.10f}".format(observation_metrics["holdout_elite_mse"]),
                "{:.10f}".format(observation_metrics["holdout_predictive_variance"]),
                "{:.10f}".format(observation_metrics["holdout_pil"]),
                "{:.10f}".format(observation_metrics["selection_score"]),
                round_dir,
            ])

        print(
            "round {}/{} | epoch {} | joint_train_pil {:.6f} | transition_pil {:.6f} | observation_pil {:.6f} | saved {}".format(
                round_i, args.n_rounds, global_epoch,
                joint_train["joint_pil"],
                transition_metrics["holdout_pil"],
                observation_metrics["holdout_pil"],
                round_dir))

    print("Done.")
    print("output_root:", output_root)
    print("round log  :", log_path)


if __name__ == "__main__":
    main()



