"""Load the latent NPZ replay pool used by policy training."""

import os

import numpy as np


def restore_pool(replay_pool, npz_path, max_size=0, save_path=None):
    del save_path
    if not npz_path or not npz_path.endswith(".npz"):
        raise ValueError("Latent POMDP policy training requires an NPZ replay path")
    if not os.path.isfile(npz_path):
        raise FileNotFoundError("Latent replay NPZ not found: {}".format(npz_path))
    restore_pool_npz(replay_pool, npz_path, max_size)
    print("[ Policy ] Replay pool size: {}".format(replay_pool.size))


def restore_pool_npz(replay_pool, npz_path, max_size=0):
    print("[ Policy ] Loading latent replay NPZ: {}".format(npz_path))
    with np.load(npz_path, allow_pickle=False) as npz:
        required = (
            "observations", "actions", "next_observations", "rewards",
            "terminals", "z", "next_z",
        )
        missing = [key for key in required if key not in npz]
        if missing:
            raise KeyError("Latent replay NPZ missing keys: {}".format(missing))

        available = len(npz["observations"])
        limit = min(int(max_size), available) if max_size else available
        data = {
            "observations": npz["observations"][:limit].astype(np.float32),
            "actions": npz["actions"][:limit].astype(np.float32),
            "next_observations": npz["next_observations"][:limit].astype(np.float32),
            "rewards": npz["rewards"][:limit].reshape(-1, 1).astype(np.float32),
            "terminals": npz["terminals"][:limit].reshape(-1, 1).astype(bool),
        }
        if "timeouts" in npz:
            data["terminals"] = np.logical_or(
                data["terminals"],
                npz["timeouts"][:limit].reshape(-1, 1).astype(bool),
            )

    replay_pool.add_samples(data)
    print("[ Policy ] Loaded {} latent replay samples".format(limit))
