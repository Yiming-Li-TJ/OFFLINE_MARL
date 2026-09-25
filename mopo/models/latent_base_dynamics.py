"""Probabilistic ensemble dynamics used by the base latent world model."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def normalizer_array(normalizer, key, fallback_shape):
    if key not in normalizer:
        if key.endswith("std"):
            return np.ones((fallback_shape,), dtype=np.float32)
        return np.zeros((fallback_shape,), dtype=np.float32)
    return np.asarray(normalizer[key], dtype=np.float32)


class EnsembleLinear(nn.Module):
    def __init__(self, ensemble_size, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(ensemble_size, in_features, out_features))
        self.bias = nn.Parameter(torch.empty(ensemble_size, 1, out_features))
        self.reset_parameters()

    def reset_parameters(self):
        for weight in self.weight:
            nn.init.xavier_uniform_(weight)
        nn.init.zeros_(self.bias)

    def forward(self, x):
        return torch.baddbmm(self.bias, x, self.weight)


class EnsembleTransitionBNN(nn.Module):
    def __init__(
            self,
            input_dim,
            output_dim,
            hidden_dim=300,
            num_networks=7,
            num_layers=4,
            min_logvar=-10.0,
            max_logvar=0.5,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_networks = int(num_networks)
        self.num_layers = int(num_layers)

        dims = [self.input_dim] + [self.hidden_dim] * self.num_layers
        self.layers = nn.ModuleList([
            EnsembleLinear(self.num_networks, dims[i], dims[i + 1])
            for i in range(len(dims) - 1)
        ])
        self.out = EnsembleLinear(self.num_networks, self.hidden_dim, self.output_dim * 2)
        self.max_logvar = nn.Parameter(torch.ones(1, self.output_dim) * float(max_logvar))
        self.min_logvar = nn.Parameter(torch.ones(1, self.output_dim) * float(min_logvar))

    def forward(self, x):
        if x.ndim == 2:
            x = x.unsqueeze(0).expand(self.num_networks, -1, -1)
        for layer in self.layers:
            x = F.silu(layer(x))
        out = self.out(x)
        mean, raw_logvar = torch.chunk(out, 2, dim=-1)
        logvar = self.max_logvar - F.softplus(self.max_logvar - raw_logvar)
        logvar = self.min_logvar + F.softplus(logvar - self.min_logvar)
        return mean, logvar

    def predict(self, inputs, factored=True):
        mean, logvar = self.forward(inputs)
        var = torch.exp(logvar)
        if factored:
            return mean, var
        agg_mean = mean.mean(dim=0)
        agg_var = var.mean(dim=0) + ((mean - agg_mean.unsqueeze(0)) ** 2).mean(dim=0)
        return agg_mean, agg_var


def build_transition_bnn_from_config(config):
    return EnsembleTransitionBNN(
        input_dim=int(config["input_dim"]),
        output_dim=int(config["output_dim"]),
        hidden_dim=int(config["hidden_dim"]),
        num_networks=int(config["num_networks"]),
        num_layers=int(config.get("num_layers", 4)),
        min_logvar=float(config.get("min_logvar", -10.0)),
        max_logvar=float(config.get("max_logvar", 0.5)),
    )


def normalize_inputs(inputs, normalizer):
    mean = normalizer_array(normalizer, "mean", inputs.shape[-1])
    std = normalizer_array(normalizer, "std", inputs.shape[-1])
    return ((inputs - mean) / std).astype(np.float32)


def denormalize_outputs(mean, var, normalizer):
    target_mean = normalizer_array(normalizer, "mean", mean.shape[-1])
    target_std = normalizer_array(normalizer, "std", mean.shape[-1])
    denorm_mean = mean * target_std + target_mean
    denorm_var = var * np.square(target_std)
    return denorm_mean.astype(np.float32), denorm_var.astype(np.float32)
