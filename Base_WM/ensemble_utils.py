"""Shared normalization, device, loss, and evaluation utilities for ensembles."""

import os
from typing import Dict, List

import numpy as np
import torch


EPS = 1e-6


def resolve_npz_path(path: str) -> str:
    if os.path.isdir(path):
        preferred = os.path.join(path, "latents_full_replay.npz")
        if os.path.exists(preferred):
            return preferred
        candidates = [
            os.path.join(path, name) for name in os.listdir(path)
            if name.endswith(".npz")
        ]
        if len(candidates) == 1:
            return candidates[0]
        raise ValueError(
            "Directory must contain latents_full_replay.npz or exactly one .npz: {}"
            .format(path))
    if not path.endswith(".npz"):
        raise ValueError("Expected a .npz file or latent run directory: {}".format(path))
    return path


def compute_normalizer(values: np.ndarray) -> Dict[str, np.ndarray]:
    return {
        "mean": values.mean(axis=0).astype(np.float32),
        "std": (values.std(axis=0) + EPS).astype(np.float32),
    }


def normalize(values: np.ndarray, normalizer: Dict[str, np.ndarray]) -> np.ndarray:
    return ((values - normalizer["mean"]) / normalizer["std"]).astype(np.float32)


def to_serializable(normalizer: Dict[str, np.ndarray]) -> Dict[str, List[float]]:
    return {key: value.astype(np.float32).tolist() for key, value in normalizer.items()}


def select_device(gpu_arg: str) -> torch.device:
    if gpu_arg in (None, "-1", "cpu"):
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    print("[Warning] CUDA requested but unavailable; using CPU.")
    return torch.device("cpu")


def normalizer_from_payload(payload, key, merged, recompute):
    if recompute:
        print("[ Normalizer ] recomputing {} normalizer from merged data".format(key))
        return compute_normalizer(merged)
    saved = payload.get("normalizer", {}).get(key, {})
    if "mean" in saved and "std" in saved:
        print("[ Normalizer ] using checkpoint {} normalizer".format(key))
        return {
            "mean": np.asarray(saved["mean"], dtype=np.float32),
            "std": np.asarray(saved["std"], dtype=np.float32),
        }
    print("[ Normalizer ] checkpoint {} normalizer missing; recomputing".format(key))
    return compute_normalizer(merged)


def gaussian_nll(mean: torch.Tensor, logvar: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    inv_var = torch.exp(-logvar)
    return ((mean - target) ** 2 * inv_var + logvar).mean(dim=(1, 2)).sum()


def differentiable_pil(mean, target, elite_indices=None):
    """Differentiable PIL = ensemble-mean MSE + ensemble disagreement.

    All ensemble members must predict the same aligned batch. ``target`` is
    therefore expected to have shape [batch, output_dim], while ``mean`` has
    shape [ensemble, batch, output_dim]. Elite indices are treated as a fixed
    selection during a gradient step and can be refreshed after evaluation.
    """
    if elite_indices is not None:
        elite_indices = torch.as_tensor(
            elite_indices, dtype=torch.long, device=mean.device)
        mean = mean.index_select(0, elite_indices)
    prediction = mean.mean(dim=0)
    mse = torch.mean((prediction - target) ** 2)
    predictive_variance = torch.var(
        mean, dim=0, unbiased=False).mean()
    return mse + predictive_variance, mse, predictive_variance


def mse_per_network(model, inputs, targets, batch_size):
    model.eval()
    sums = torch.zeros(model.num_networks, device=inputs.device)
    count = 0
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            end = min(start + batch_size, len(inputs))
            mean, _ = model(inputs[start:end])
            target = targets[start:end].unsqueeze(0)
            sums += ((mean - target) ** 2).mean(dim=(1, 2)) * (end - start)
            count += end - start
    return (sums / max(count, 1)).detach().cpu().numpy()


def holdout_metrics(model, inputs, targets, batch_size, num_elites):
    holdout_mse = mse_per_network(model, inputs, targets, batch_size)
    elite_inds = np.argsort(holdout_mse)[:num_elites]
    elite_tensor = torch.as_tensor(elite_inds, dtype=torch.long, device=inputs.device)
    ensemble_sse = variance_sum = nll_sum = 0.0
    count = 0
    model.eval()
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            end = min(start + batch_size, len(inputs))
            mean, logvar = model(inputs[start:end])
            elite_mean = mean.index_select(0, elite_tensor)
            elite_var = torch.exp(logvar.index_select(0, elite_tensor))
            pred = elite_mean.mean(dim=0)
            avg_var = torch.clamp(elite_var.mean(dim=0), min=1e-8)
            target = targets[start:end]
            error = pred - target
            ensemble_sse += float((error ** 2).sum().detach().cpu())
            variance_sum += float(torch.var(
                elite_mean, dim=0, unbiased=False).sum().detach().cpu())
            nll = 0.5 * torch.log(2.0 * torch.tensor(np.pi, device=inputs.device) * avg_var)
            nll += 0.5 * (error ** 2) / avg_var
            nll_sum += float(nll.sum().detach().cpu())
            count += int(np.prod(target.shape))
    ensemble_mse = ensemble_sse / max(count, 1)
    predictive_variance = variance_sum / max(count, 1)
    return {
        "holdout_mse": holdout_mse,
        "elite_indices": elite_inds,
        "holdout_elite_mse": float(np.mean(holdout_mse[elite_inds])),
        "holdout_ensemble_mse": float(ensemble_mse),
        "holdout_predictive_variance": float(predictive_variance),
        "holdout_pil": float(ensemble_mse + predictive_variance),
        "holdout_nll": float(nll_sum / max(count, 1)),
    }


def score_from_metrics(metrics, selection_metric):
    keys = {
        "elite_mse": "holdout_elite_mse",
        "ensemble_mse": "holdout_ensemble_mse",
        "pil": "holdout_pil",
    }
    if selection_metric not in keys:
        raise ValueError("Unknown selection metric: {}".format(selection_metric))
    return float(metrics[keys[selection_metric]])
