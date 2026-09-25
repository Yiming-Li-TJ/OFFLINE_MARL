# Bayesian Offline Multi-Agent Reinforcement Learning under Partial Observability

Official implementation of **Bayesian Offline Multi-Agent Reinforcement Learning under Partial Observability**, currently under double-blind review at ICLR 2027.

We study fully offline cooperative multi-agent reinforcement learning when the global state is unavailable in the offline dataset. The method infers a latent global state from decentralized observation-action histories, learns a Bayesian world model, refines it using multi-agent posterior information loss (MPIL), and optimizes decentralized policies with a centralized latent-state critic.

## Framework

<p align="center">
  <img src="assets/framework.png" width="850">
</p>

The framework consists of four main components:

1. **Latent-state inference** from joint observation-action histories using a GRU.
2. **Bayesian world-model learning** with probabilistic ensembles.
3. **MPIL-guided refinement** of the learned world model.
4. **Offline policy optimization** with decentralized actors and a centralized latent-state critic.

The theoretical analysis connects MPIL to policy performance by bounding policy regret in terms of posterior model uncertainty.

## Code Structure

```text
GRU/          Latent-state inference
Base_WM/      Base Bayesian world model
Refined_WM/   MPIL-guided world-model refinement
Policy/       Policy training and experiment configurations
mopo/         Model-based offline RL components
softlearning/ SAC implementation
run_pipeline.py
