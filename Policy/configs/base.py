"""Defaults shared by latent multi-agent POMDP policy experiments."""

from copy import deepcopy


base_params = {
    "type": "MOPO",
    "universe": "gym",
    "log_dir": "./ray_mopo/",
    "kwargs": {
        "epoch_length": 1000,
        "train_every_n_steps": 1,
        "n_train_repeat": 1,
        "eval_render_mode": None,
        "eval_n_episodes": 10,
        "eval_deterministic": True,
        "discount": 0.99,
        "tau": 5e-3,
        "reward_scale": 1.0,
        "model_train_freq": 1000,
        "model_retain_epochs": 5,
        "rollout_batch_size": 50000,
        "deterministic": False,
        "real_ratio": 0.05,
        "target_entropy": -3,
        "max_model_t": None,
    },
}

# Kept as the public name expected by experiment configs. Legacy TensorFlow WM
# tuning options are intentionally absent: the pipeline supplies the PyTorch
# latent Dynamics and Observation checkpoints.
mopo_params = deepcopy(base_params)
