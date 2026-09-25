# Bayesian Offline Multi-Agent Reinforcement Learning under Partial Observability

Research implementation for **Bayesian Offline Multi-Agent Reinforcement Learning under Partial Observability**, currently under double-blind review at ICLR 2027.

This project studies fully offline cooperative multi-agent reinforcement learning (MARL) when the true global state is absent from the dataset. It infers a compact latent global state from decentralized observation-action histories, learns a Bayesian world model, refines that model with multi-agent posterior information loss (MPIL), and trains decentralized policies with a centralized latent-state critic.

> **Repository status.** The current release provides end-to-end configurations for the Hopper-random task with either a base or MPIL-refined world model. The paper evaluates Hopper, HalfCheetah, and Walker2d across random, medium, full-replay, and expert D4RL datasets; additional task configurations are not yet included here.

## Method overview

The framework has four main stages:

1. **Latent-state inference.** A GRU summarizes joint observation-action histories into a 64-dimensional latent state, without using the environment's global state.
2. **Bayesian world-model learning.** Probabilistic ensembles model latent transition-reward dynamics and observation dynamics. The default ensemble contains seven models, of which five are selected as elites.
3. **MPIL-guided refinement.** Empirical MPIL measures posterior world-model reliability. The model is warm-started and iteratively refined on additional offline data until the reliability criterion is met or the refinement budget is exhausted.
4. **Offline policy optimization.** Imagined transitions from the learned world model are combined with offline data. Decentralized Gaussian actors are optimized with SAC, while twin centralized critics condition on the inferred latent state and joint action (CTDE).

```mermaid
flowchart LR
    D[Offline D4RL data<br/>local observations, joint actions, rewards]
    G[GRU latent-state inference]
    B[Base Bayesian world model<br/>transition-reward and observation ensembles]
    M{Validation MPIL<br/>below threshold?}
    R[Warm-started world-model refinement]
    I[Posterior imagined rollouts]
    P[CTDE policy learning<br/>decentralized actors + centralized critics]
    E[Offline assessment and deployment]

    D --> G --> B --> M
    M -- No --> R --> M
    M -- Yes --> I --> P --> E
```

MPIL connects model reliability to control performance: the paper proves that policy regret is upper-bounded by a monotone function of MPIL and characterizes how this bound depends on offline dataset size and state-joint-action coverage.

## Code organization

| Path | Role |
| --- | --- |
| `GRU/` | Train the latent-state model and precompute latent transitions from D4RL data. |
| `Base_WM/` | Train the base probabilistic transition-reward and observation ensembles. |
| `Refined_WM/` | Perform warm-started MPIL-guided world-model refinement. |
| `Policy/` | Define experiment configurations and train the latent multi-agent policy. |
| `mopo/` | MOPO components, PyTorch latent world models, and imagined rollout environment. |
| `softlearning/` | TensorFlow SAC/softlearning components used by policy optimization. |
| `run_pipeline.py` | End-to-end launcher that creates/reuses artifacts and starts policy training. |

## Requirements

The project combines a modern PyTorch world-model stack with a legacy TensorFlow softlearning policy stack. You will need:

- Python and a MuJoCo-capable operating-system environment
- D4RL v2 datasets and their compatible Gym/MuJoCo dependencies
- PyTorch, NumPy, and tqdm
- TensorFlow with the TensorFlow 1.x session API, plus a matching TensorFlow Probability version
- Ray Tune, gtimer, and the `serializable` package

This repository does not yet include a pinned environment file. D4RL, Gym, MuJoCo, TensorFlow, TensorFlow Probability, and Ray must be installed in mutually compatible versions. A typical environment bootstrap is:

```bash
conda create -n offline-marl python=3.7
conda activate offline-marl

# Install a mutually compatible D4RL/Gym/MuJoCo stack first.
# Then install the remaining imports used by this repository:
python -m pip install numpy tqdm torch tensorflow tensorflow-probability ray gtimer serializable
```

For GPU training, install the PyTorch/TensorFlow builds matching your CUDA setup and change `pipeline.gpu` in the selected configuration. The committed Hopper configurations default to CPU (`-1`).

## Quick start

Clone the repository and enter its root directory:

```bash
git clone https://github.com/Yiming-Li-TJ/OFFLINE_MARL.git
cd OFFLINE_MARL
```

### Inspect the pipeline without training

```bash
python run_pipeline.py \
  --config Policy.configs.hopper_random_refined \
  --dry-run
```

### Train with the base world model

```bash
python run_pipeline.py \
  --config Policy.configs.hopper_random_base
```

This command trains or reuses:

1. the GRU latent-state model;
2. the precomputed latent D4RL dataset;
3. the base transition-reward ensemble;
4. the base observation ensemble; and
5. the Hopper-random multi-agent policy.

On Linux or WSL, the provided wrapper launches the same configuration:

```bash
bash run_hopper_random_base_mopo.sh
```

### Train with MPIL-guided refinement

```bash
python run_pipeline.py \
  --config Policy.configs.hopper_random_refined
```

The refined configuration initializes from the Hopper-random base model and uses latent datasets from `random`, `medium`, `expert`, and `full-replay` to perform 50 refinement rounds before policy training.

Useful launcher options:

```text
--force          Retrain stages instead of reusing existing checkpoints.
--skip-policy    Build the latent/world-model artifacts without policy training.
--wm-mode        Override the configured mode with base or refined.
--dry-run        Print all resolved commands without running training.
```

## Generated artifacts

The launcher resolves paths relative to the repository root:

```text
GRU/results/<task>/model.pt
GRU/results/<task>/latents_full_replay.npz
wm/<task>/base/dynamics_model.pt
wm/<task>/base/observation_model.pt
wm/<task>/refined/round_<N>/dynamics_model.pt
wm/<task>/refined/round_<N>/observation_model.pt
ray_mopo/
```

Generated checkpoints, datasets, logs, and experiment outputs are excluded from Git by `.gitignore`.

## Paper experiments

The manuscript evaluates partially observable multi-agent variants of Hopper, HalfCheetah, and Walker2d using four D4RL dataset types. Reported values are normalized average returns (mean +/- standard deviation over five random seeds, with ten evaluation episodes per final policy).

| Task | Dataset | Proposed method |
| --- | --- | ---: |
| Hopper | expert | 29.16 +/- 4.48 |
| Hopper | full-replay | **34.72 +/- 4.66** |
| Hopper | medium | **28.63 +/- 3.01** |
| Hopper | random | **31.16 +/- 0.66** |
| HalfCheetah | expert | **19.80 +/- 2.34** |
| HalfCheetah | full-replay | 43.32 +/- 3.51 |
| HalfCheetah | medium | 46.09 +/- 3.40 |
| HalfCheetah | random | **24.38 +/- 0.31** |
| Walker2d | expert | 85.35 +/- 11.44 |
| Walker2d | full-replay | **63.57 +/- 11.93** |
| Walker2d | medium | **29.62 +/- 6.02** |
| Walker2d | random | **2.22 +/- 0.77** |

Bold values denote the best result among the baselines reported in the paper (BC, OMAR, and MOMA-PPO) and the proposed method. The proposed method ranks first in eight of the twelve settings and second in the remaining four. The paper also reports that MPIL-guided refinement improves world-model prediction error and downstream policy returns under the same offline-data budget.

## Reproducibility notes

- No environment transitions are incorporated into world-model or policy updates; simulator interaction is reserved for evaluation.
- The global state is excluded from the offline data. The centralized critic uses the history-derived latent state instead.
- The default latent sequence length is 32 and the latent dimension is 64.
- Base posterior ensembles use seven probabilistic networks with five elites and a 0.2 holdout ratio.
- The paper reports ten epochs per refinement round, while the currently committed Hopper refined config uses one epoch per round for a lighter run. Set `epochs_per_round` to `10` in `Policy/configs/hopper_random_refined.py` for the paper setting.
- Refined checkpoints are warm-started from the preceding ensemble. Existing incomplete refined output must be restarted with `--force`; the launcher archives the previous directory first.
- Fix and report random seeds, dependency versions, MuJoCo/Gym versions, hardware, and the exact configuration when publishing new results.

## Citation

The manuscript is currently under double-blind review, so author information and a final BibTeX entry are intentionally omitted. Please cite the released paper version once it becomes publicly available.

## License

No license file is currently included. Unless a license is added, the repository remains subject to the default copyright restrictions.
