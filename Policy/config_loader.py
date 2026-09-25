"""Load policy configs and inject artifacts produced by run_pipeline.py."""

import importlib
import os


class ConfigMap(dict):
    """Small recursive mapping with the attribute access needed by variants."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key, value):
        self[key] = value

    def toDict(self):
        return {
            key: (value.toDict() if isinstance(value, ConfigMap) else value)
            for key, value in self.items()
        }


def _config_map(value):
    if isinstance(value, dict):
        return ConfigMap({key: _config_map(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_config_map(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_config_map(item) for item in value)
    return value


def get_trainable_class(*args, **kwargs):
    from .train_policy import ExperimentRunner
    return ExperimentRunner


def get_params_from_file(filepath, params_name="params"):
    module = importlib.import_module(filepath)
    return _config_map(getattr(module, params_name))


def get_variant_spec(command_line_args, *args, **kwargs):
    # Reuse the shared Softlearning variant builder; the policy entry point
    # selects the latent POMDP algorithm.
    from examples.development.base import get_variant_spec as build_variant

    params = get_params_from_file(command_line_args.config)
    params.setdefault("kwargs", {})
    injected_paths = {
        "pool_load_path": os.environ.get("MAMOPO_LATENT_NPZ"),
        "latent_cache_path": os.environ.get("MAMOPO_LATENT_NPZ"),
        "latent_dynamics_model_path": os.environ.get(
            "MAMOPO_DYNAMICS_CHECKPOINT"),
        "latent_observation_model_path": os.environ.get(
            "MAMOPO_OBSERVATION_CHECKPOINT"),
    }
    for key, value in injected_paths.items():
        if value:
            params["kwargs"][key] = value

    variant = build_variant(command_line_args, *args, params, **kwargs)
    config_kwargs = params.get("kwargs", {})
    if hasattr(config_kwargs, "toDict"):
        config_kwargs = config_kwargs.toDict()
    variant["algorithm_params"]["kwargs"].update(config_kwargs)
    return variant


def get_parser():
    from examples.utils import get_parser
    return get_parser()
