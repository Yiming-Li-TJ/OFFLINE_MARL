# Bayesian Offline Multi-Agent Reinforcement Learning under Partial Observability

Official implementation of **Bayesian Offline Multi-Agent Reinforcement Learning under Partial Observability**, currently under double-blind review at ICLR 2027.

This project studies fully offline cooperative multi-agent reinforcement learning when the true global state is unavailable in the offline dataset. The proposed framework infers a latent global state from decentralized observation-action histories, learns a Bayesian world model, refines the model using Multi-Agent Posterior Information Loss (MPIL), and optimizes decentralized policies with a centralized latent-state critic.

## Framework

<p align="center">
  <img src="assets/framework.png" width="850">
</p>

<p align="center">
  <em>Overview of the proposed Bayesian offline multi-agent reinforcement learning framework.</em>
</p>

The framework consists of four main components:

1. **Latent-state inference**  
   A GRU encodes joint observation-action histories into a compact latent representation of the global state.

2. **Bayesian world-model learning**  
   Probabilistic ensembles model latent transition-reward dynamics and observation dynamics.

3. **MPIL-guided refinement**  
   Multi-Agent Posterior Information Loss (MPIL) characterizes world-model reliability and guides iterative model refinement.

4. **Offline policy optimization**  
   Model-generated transitions are combined with offline data to train decentralized policies with a centralized latent-state critic under CTDE.

The theoretical analysis connects posterior model uncertainty to downstream policy performance by bounding policy regret in terms of MPIL.

## Code Structure

```text
GRU/            Latent-state inference and latent dataset generation
Base_WM/        Base Bayesian world-model training
Refined_WM/     MPIL-guided world-model refinement
Policy/         Policy training and experiment configurations
mopo/           Model-based offline RL components
softlearning/   SAC and policy optimization components
run_pipeline.py End-to-end experiment launcher
```

## Requirements

Main dependencies include:

- Python 3.7
- PyTorch
- TensorFlow
- TensorFlow Probability
- D4RL
- Gym
- MuJoCo
- Ray Tune
- NumPy
- tqdm

The implementation combines a PyTorch-based latent-state and world-model pipeline with a TensorFlow-based policy optimization stack.

## Quick Start

The current repository provides an end-to-end configuration for the Hopper-random task.

### Base world model

```bash
python run_pipeline.py \
  --config Policy.configs.hopper_random_base
```

### MPIL-refined world model

```bash
python run_pipeline.py \
  --config Policy.configs.hopper_random_refined
```

### Dry run

To inspect the experiment pipeline without starting training:

```bash
python run_pipeline.py \
  --config Policy.configs.hopper_random_refined \
  --dry-run
```

## Experimental Notes

- Training is fully offline; environment interaction is used only for evaluation.
- The true global state is excluded from the offline dataset.
- The centralized critic operates on the inferred latent state and joint action.
- The current release provides the Hopper-random configuration.
- Additional environments and dataset settings used in the paper will be released later.

## Citation

The manuscript is currently under double-blind review at ICLR 2027. Citation information will be added after deanonymization.
