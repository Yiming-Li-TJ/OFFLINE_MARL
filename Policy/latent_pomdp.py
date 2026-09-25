"""Latent-state partially observable multi-agent policy optimization."""

import os
import numpy as np
import tensorflow as tf
from collections import OrderedDict
from numbers import Number
from mopo.algorithms.mopo import MOPO
from mopo.algorithms.mopo import td_target


class PO_MAMOPO(MOPO):

    def __init__(
            self,
            training_environment,
            evaluation_environment,
            policies,
            Qs,
            pool,
            static_fns,

            
            n_agents=3,
            action_decomposition=None,
            action_aggregation='concatenate',
            agent_weights=None,

            **kwargs,
    ):

        self._n_agents = n_agents
        self._action_decomposition = action_decomposition
        self._action_aggregation = action_aggregation
        self._agent_weights = agent_weights or [1.0 / n_agents] * n_agents
        self._use_latent_critic = kwargs.get('use_latent_critic', False)
        self._latent_dim = kwargs.get('latent_dim', None)
        self._latent_cache_path = kwargs.get('latent_cache_path', None)
        self._latent_cache = None
        self._actor_bc_coeff = float(kwargs.get('actor_bc_coeff', 0.0))
        self._fixed_alpha = kwargs.get('fixed_alpha', None)
        self._td3_bc_actor = bool(kwargs.get('td3_bc_actor', False))
        self._actor_q_weight = float(kwargs.get('actor_q_weight', 2.5))
        self._q_target_clip = kwargs.get('q_target_clip', None)
        self._use_latent_wm_rollout = bool(kwargs.get(
            'use_latent_wm_rollout', False))
        self._latent_rollout_model_type = kwargs.get(
            'latent_rollout_model_type', 'torch_bnn_observation')
        self._latent_rollout_device = kwargs.get(
            'latent_rollout_device',
            kwargs.get('latent_precompute_gpu', '-1'))
        self._latent_dynamics_model_path = kwargs.get(
            'latent_dynamics_model_path', None)
        self._latent_observation_model_path = kwargs.get(
            'latent_observation_model_path', None)
        self._latent_rollout_env = None
        if self._actor_bc_coeff > 0.0:
            print('[ PO-MA-MOPO ] Actor BC regularization enabled: coeff={}'.format(
                self._actor_bc_coeff))
        if self._fixed_alpha is not None:
            self._fixed_alpha = float(self._fixed_alpha)
            print('[ PO-MA-MOPO ] Fixed alpha enabled: alpha={}'.format(
                self._fixed_alpha))
        if self._td3_bc_actor:
            print('[ PO-MA-MOPO ] TD3+BC actor enabled: q_weight={}'.format(
                self._actor_q_weight))
        if self._q_target_clip is not None:
            self._q_target_clip = float(self._q_target_clip)
            print('[ PO-MA-MOPO ] Q target clipping enabled: +/-{}'.format(
                self._q_target_clip))
        if not self._use_latent_wm_rollout or not self._use_latent_critic:
            raise ValueError(
                "PO_MAMOPO requires latent critic and latent WM rollout")
        if self._latent_rollout_model_type != 'torch_bnn_observation':
            raise ValueError(
                "Only latent_rollout_model_type='torch_bnn_observation' is supported")
        if not self._latent_dynamics_model_path:
            raise ValueError("latent_dynamics_model_path is required")
        if not self._latent_observation_model_path:
            raise ValueError("latent_observation_model_path is required")
        print('[ PO-MA-MOPO ] Latent WM rollout enabled: '
              'dynamics={}, observation={}, device={}'.format(
                  self._latent_dynamics_model_path,
                  self._latent_observation_model_path,
                  self._latent_rollout_device))

        if self._latent_dim is None:
            raise ValueError("use_latent_critic=True requires latent_dim in kwargs")
        if self._latent_cache_path is None:
            raise ValueError("use_latent_critic=True requires latent_cache_path in kwargs")
        print(f'[ PO-MA-MOPO ] Latent critic enabled: '
              f'z_dim={self._latent_dim}, cache={self._latent_cache_path}')

        
        if action_decomposition is not None:
            assert len(action_decomposition['agents']) == n_agents,\
                f"Decomposition has {len(action_decomposition['agents'])} agents, expected {n_agents}"

            
            all_indices = []
            for agent_cfg in action_decomposition['agents']:
                all_indices.extend(agent_cfg['indices'])

            full_action_dim = training_environment.action_space.shape[0]
            unique_indices = sorted(set(all_indices))
            expected_indices = list(range(full_action_dim))

            assert unique_indices == expected_indices,\
                f"Action indices {unique_indices} don't cover full action space {expected_indices}"

            
            import numpy as np
            full_obs_dim = np.prod(training_environment.active_observation_shape)
            for i, agent_cfg in enumerate(action_decomposition['agents']):
                assert 'obs_indices' in agent_cfg,\
                    f"Agent {i} is missing the required obs_indices field"
                for idx in agent_cfg['obs_indices']:
                    assert 0 <= idx < full_obs_dim, (
                        f"Agent {i} obs_index {idx} is out of bounds "
                        f"(obs_dim={full_obs_dim})")

            print(f'[ PO-MA-MOPO ] Action & obs decomposition validated:')
            for i, agent_cfg in enumerate(action_decomposition['agents']):
                print(f'  Agent {i} ({agent_cfg["name"]}): '
                      f'action_indices={agent_cfg["indices"]} ({len(agent_cfg["indices"])}d) | '
                      f'obs_indices={agent_cfg["obs_indices"]} ({len(agent_cfg["obs_indices"])}d)')
        else:
            print(f'[ PO-MA-MOPO ] Warning: No action_decomposition provided')

        
        assert len(policies) == n_agents, (
            f'policies count ({len(policies)}) does not match n_agents ({n_agents})')

        
        if action_decomposition is not None:
            for i, (policy, agent_cfg) in enumerate(
                    zip(policies, action_decomposition['agents'])):
                expected_obs_dim = len(agent_cfg['obs_indices'])
                
                if hasattr(policy, 'input_shapes'):
                    actual_obs_dim = policy.input_shapes[0][0]
                    assert actual_obs_dim == expected_obs_dim,\
                        (f"Policy {i} input dimension {actual_obs_dim} does not "
                         f"match obs_indices length {expected_obs_dim}; initialize "
                         "the policy with the local observation dimension")

        
        self._policies = policies

        
        policy = policies[0]

        # Initialize the shared offline policy-training state.
        super(PO_MAMOPO, self).__init__(
            training_environment=training_environment,
            evaluation_environment=evaluation_environment,
            policy=policy,
            Qs=Qs,
            pool=pool,
            static_fns=static_fns,
            **kwargs
        )

        
        
        self._policies = policies

        
        if not hasattr(self, '_max_path_length'):
            self._max_path_length = kwargs.get(
                'max_path_length',
                getattr(training_environment, '_max_episode_steps', 1000)
            )
            print(f'[ PO-MA-MOPO ] Set _max_path_length: {self._max_path_length}')

        if not hasattr(self, '_eval_n_episodes'):
            self._eval_n_episodes = kwargs.get('eval_n_episodes', 10)

        if not hasattr(self, '_eval_render_mode'):
            self._eval_render_mode = kwargs.get('eval_render_mode', None)

        print(f'[ PO-MA-MOPO ] Initialized {n_agents} agents, '
              f'aggregation={action_aggregation}')

    # ════════════════════════════════════════════════════════════════════════
    
    # ════════════════════════════════════════════════════════════════════════

    def _get_agent_obs_np(self, obs, agent_id):
        cfg = self._action_decomposition['agents'][agent_id]
        
        return obs[:, cfg['obs_indices']]

    def _get_agent_obs_tf(self, obs_ph, agent_id):
        cfg = self._action_decomposition['agents'][agent_id]
        indices = cfg['obs_indices']
        return tf.gather(obs_ph, indices, axis=1)

    # ════════════════════════════════════════════════════════════════════════
    
    # ════════════════════════════════════════════════════════════════════════

    def _build(self):
        """Build multi-agent policy and critic training ops."""
        self._training_ops = {}

        self._init_global_step()
        self._init_placeholders()

        for agent_id in range(self._n_agents):
            self._init_actor_update(agent_id=agent_id)

        self._init_critic_update()

        print(f'[ PO-MA-MOPO ] Build complete: {self._n_agents} policy networks')

    def _init_placeholders(self):
        super(PO_MAMOPO, self)._init_placeholders()

        if self._use_latent_critic:
            self._latents_ph = tf.placeholder(
                tf.float32,
                shape=(None, int(self._latent_dim)),
                name='latents',
            )
            self._next_latents_ph = tf.placeholder(
                tf.float32,
                shape=(None, int(self._latent_dim)),
                name='next_latents',
            )

    def _critic_obs_ph(self):
        return self._latents_ph

    def _critic_next_obs_ph(self):
        return self._next_latents_ph

    # ════════════════════════════════════════════════════════════════════════
    
    
    # ════════════════════════════════════════════════════════════════════════

    def _init_critic_update(self):
        """Initialize the shared critic on full observation and action."""
        self._alpha = self._alphas[0] if hasattr(self, '_alphas') and 0 in self._alphas else None
        self._init_critic_update_ops()
        print('[ PO-MA-MOPO ] Critic uses full observations and joint actions')

    def _init_critic_update_ops(self):
        Q_target = tf.stop_gradient(self._get_Q_target_ma())

        Q_values = self._Q_values = tuple(
            Q([self._critic_obs_ph(), self._actions_ph])
            for Q in self._Qs)

        Q_losses = self._Q_losses = tuple(
            tf.losses.mean_squared_error(
                labels=Q_target, predictions=Q_value, weights=0.5)
            for Q_value in Q_values)

        self._Q_optimizers = tuple(
            tf.train.AdamOptimizer(
                learning_rate=self._Q_lr,
                name=f'Q_optimizer_{i}')
            for i, Q in enumerate(self._Qs))

        Q_training_ops = tuple(
            tf.contrib.layers.optimize_loss(
                Q_loss,
                self.global_step,
                learning_rate=self._Q_lr,
                optimizer=Q_optimizer,
                variables=Q.trainable_variables,
                increment_global_step=False,
                summaries=(
                    "loss", "gradients", "gradient_norm", "global_gradient_norm"
                ) if self._tf_summaries else ())
            for i, (Q, Q_loss, Q_optimizer)
            in enumerate(zip(self._Qs, Q_losses, self._Q_optimizers)))

        self._training_ops.update({'Q': tf.group(Q_training_ops)})

    # ════════════════════════════════════════════════════════════════════════
    
    
    # ════════════════════════════════════════════════════════════════════════

    def _get_Q_target_ma(self):
        next_actions_per_agent = []
        log_pis_per_agent = []

        for agent_id, policy in enumerate(self._policies):
            
            agent_next_obs = self._get_agent_obs_tf(
                self._next_observations_ph, agent_id)

            agent_actions = policy.actions([agent_next_obs])
            next_actions_per_agent.append(agent_actions)

            agent_log_pis = policy.log_pis([agent_next_obs], agent_actions)
            log_pis_per_agent.append(agent_log_pis)

        
        if self._action_decomposition is not None:
            full_action_dim = sum(
                len(cfg['indices'])
                for cfg in self._action_decomposition['agents']
            )

            batch_size = tf.shape(self._next_observations_ph)[0]
            next_actions = tf.zeros([batch_size, full_action_dim], dtype=tf.float32)

            actions_list = tf.unstack(next_actions, axis=1)

            for agent_id, agent_cfg in enumerate(self._action_decomposition['agents']):
                indices = agent_cfg['indices']
                agent_actions_list = tf.unstack(next_actions_per_agent[agent_id], axis=1)
                for i, idx in enumerate(indices):
                    actions_list[idx] = agent_actions_list[i]

            next_actions = tf.stack(actions_list, axis=1)
        else:
            next_actions = tf.concat(next_actions_per_agent, axis=1)

        next_log_pis = tf.add_n(log_pis_per_agent)

        
        next_Qs_values = tuple(
            Q([self._critic_next_obs_ph(), next_actions])
            for Q in self._Q_targets)

        min_next_Q = tf.reduce_min(next_Qs_values, axis=0)
        if self._td3_bc_actor:
            next_value = min_next_Q
        else:
            next_value = min_next_Q - self._alpha * next_log_pis

        Q_target = td_target(
            reward=self._rewards_ph,
            discount=self._discount,
            next_value=(1 - self._terminals_ph) * next_value)
        if self._q_target_clip is not None:
            Q_target = tf.clip_by_value(
                Q_target, -self._q_target_clip, self._q_target_clip)

        return Q_target

    # ════════════════════════════════════════════════════════════════════════
    
    
    # ════════════════════════════════════════════════════════════════════════

    def _init_actor_update(self, agent_id=0):
        policy = self._policies[agent_id]

        
        agent_obs = self._get_agent_obs_tf(self._observations_ph, agent_id)
        if self._td3_bc_actor and hasattr(policy, 'deterministic_actions_model'):
            agent_actions = policy.deterministic_actions_model([agent_obs])
        else:
            agent_actions = policy.actions([agent_obs])

        # Build the full joint action for the centralized Q.
        if self._action_decomposition is not None:
            full_action_dim = sum(
                len(cfg['indices'])
                for cfg in self._action_decomposition['agents']
            )

            batch_size = tf.shape(self._observations_ph)[0]
            full_actions = tf.zeros([batch_size, full_action_dim], dtype=tf.float32)
            actions_list = tf.unstack(full_actions, axis=1)

            for other_id, other_policy in enumerate(self._policies):
                other_obs = self._get_agent_obs_tf(self._observations_ph, other_id)
                if other_id == agent_id:
                    other_actions = agent_actions
                else:
                    if self._td3_bc_actor and hasattr(other_policy, 'deterministic_actions_model'):
                        other_actions = other_policy.deterministic_actions_model([other_obs])
                    else:
                        other_actions = other_policy.actions([other_obs])
                    other_actions = tf.stop_gradient(
                        other_actions)

                indices = self._action_decomposition['agents'][other_id]['indices']
                updates_list = tf.unstack(other_actions, axis=1)
                for i, idx in enumerate(indices):
                    actions_list[idx] = updates_list[i]

            full_actions_for_q = tf.stack(actions_list, axis=1)
        else:
            full_actions_for_q = agent_actions

        log_pis = None if self._td3_bc_actor else policy.log_pis([agent_obs], agent_actions)

        log_alpha = None
        if self._fixed_alpha is not None:
            alpha = tf.constant(self._fixed_alpha, dtype=tf.float32)
        else:
            
            log_alpha = tf.get_variable(
                f'log_alpha_agent_{agent_id}',
                dtype=tf.float32,
                initializer=0.0)
            alpha = tf.exp(log_alpha)

        # Alpha loss
        if (not self._td3_bc_actor
                and self._fixed_alpha is None
                and isinstance(self._target_entropy, Number)):
            alpha_loss = -tf.reduce_mean(
                log_alpha * tf.stop_gradient(log_pis + self._target_entropy))

            alpha_optimizer = tf.train.AdamOptimizer(
                self._policy_lr, name=f'alpha_optimizer_agent_{agent_id}')
            alpha_train_op = alpha_optimizer.minimize(
                loss=alpha_loss, var_list=[log_alpha])

            self._training_ops[f'temperature_alpha_agent_{agent_id}'] = alpha_train_op

            if not hasattr(self, '_alpha_optimizers'):
                self._alpha_optimizers = {}
            self._alpha_optimizers[agent_id] = alpha_optimizer

        
        if self._action_prior == 'normal':
            agent_action_dim = len(self._action_decomposition['agents'][agent_id]['indices'])
            policy_prior = tf.contrib.distributions.MultivariateNormalDiag(
                loc=tf.zeros(agent_action_dim),
                scale_diag=tf.ones(agent_action_dim))
            policy_prior_log_probs = policy_prior.log_prob(agent_actions)
        elif self._action_prior == 'uniform':
            policy_prior_log_probs = 0.0

        
        Q_log_targets = tuple(
            Q([self._critic_obs_ph(), full_actions_for_q])
            for Q in self._Qs)
        min_Q_log_target = tf.reduce_min(Q_log_targets, axis=0)

        if self._td3_bc_actor:
            q_scale = tf.stop_gradient(tf.reduce_mean(tf.abs(min_Q_log_target))) + 1e-6
            policy_loss = -self._actor_q_weight * tf.reduce_mean(min_Q_log_target / q_scale)
        else:
            if self._reparameterize:
                policy_kl_losses = (
                        alpha * log_pis
                        - min_Q_log_target
                        - policy_prior_log_probs)
            else:
                raise NotImplementedError
            policy_loss = tf.reduce_mean(policy_kl_losses)
        if self._actor_bc_coeff > 0.0:
            if self._action_decomposition is not None:
                expert_indices = self._action_decomposition['agents'][agent_id]['indices']
                expert_actions = tf.gather(self._actions_ph, expert_indices, axis=1)
            else:
                expert_actions = self._actions_ph
            bc_loss = tf.reduce_mean(tf.square(agent_actions - expert_actions))
            policy_loss = policy_loss + self._actor_bc_coeff * bc_loss

        policy_optimizer = tf.train.AdamOptimizer(
            learning_rate=self._policy_lr,
            name=f"policy_optimizer_agent_{agent_id}")

        policy_train_op = tf.contrib.layers.optimize_loss(
            policy_loss,
            self.global_step,
            learning_rate=self._policy_lr,
            optimizer=policy_optimizer,
            variables=policy.trainable_variables,
            increment_global_step=False,
            summaries=(
                "loss", "gradients", "gradient_norm", "global_gradient_norm"
            ) if self._tf_summaries else ())

        self._training_ops[f'policy_train_op_agent_{agent_id}'] = policy_train_op

        if not hasattr(self, '_policy_optimizers'):
            self._policy_optimizers = {}
        self._policy_optimizers[agent_id] = policy_optimizer

        if not hasattr(self, '_alphas'):
            self._alphas = {}
            self._log_alphas = {}
        self._alphas[agent_id] = alpha
        if log_alpha is not None:
            self._log_alphas[agent_id] = log_alpha

    # ════════════════════════════════════════════════════════════════════════
    
    # ════════════════════════════════════════════════════════════════════════

    def _aggregate_actions(self, actions_per_agent):
        batch_size = actions_per_agent[0].shape[0]

        if self._action_aggregation == 'concatenate':
            if self._action_decomposition is None:
                return np.concatenate(actions_per_agent, axis=1)
            else:
                full_action_dim = sum(
                    len(cfg['indices'])
                    for cfg in self._action_decomposition['agents']
                )
                aggregated = np.zeros((batch_size, full_action_dim), dtype=np.float32)
                for agent_id, agent_cfg in enumerate(self._action_decomposition['agents']):
                    aggregated[:, agent_cfg['indices']] = actions_per_agent[agent_id]
                return aggregated

        elif self._action_aggregation == 'mean':
            return np.mean(actions_per_agent, axis=0)

        elif self._action_aggregation == 'weighted':
            return np.sum([
                w * actions
                for w, actions in zip(self._agent_weights, actions_per_agent)
            ], axis=0)

        else:
            raise ValueError(f"Unknown aggregation method: {self._action_aggregation}")

    def _latent_model_pool_fields(self):
        return {
            'latents': {
                'shape': (int(self._latent_dim),),
                'dtype': 'float32',
            },
            'next_latents': {
                'shape': (int(self._latent_dim),),
                'dtype': 'float32',
            },
        }

    def _reallocate_model_pool(self):
        from softlearning.replay_pools.simple_replay_pool import SimpleReplayPool

        obs_space = self._pool._observation_space
        act_space = self._pool._action_space
        rollouts_per_epoch = max(
            1, self._rollout_batch_size * self._epoch_length /
            self._model_train_freq)
        model_steps_per_epoch = int(self._rollout_length * rollouts_per_epoch)
        new_pool_size = self._model_retain_epochs * model_steps_per_epoch
        extra_fields = self._latent_model_pool_fields()

        if not hasattr(self, '_model_pool'):
            print('[ PO-MA-MOPO ] Initializing latent model pool with size {:.2e}'.format(
                new_pool_size))
            self._model_pool = SimpleReplayPool(
                obs_space, act_space, new_pool_size,
                extra_fields_attrs=extra_fields)
        elif self._model_pool._max_size != new_pool_size:
            print('[ PO-MA-MOPO ] Updating latent model pool | {:.2e} --> {:.2e}'.format(
                self._model_pool._max_size, new_pool_size))
            samples = self._model_pool.return_all_samples()
            new_pool = SimpleReplayPool(
                obs_space, act_space, new_pool_size,
                extra_fields_attrs=extra_fields)
            new_pool.add_samples(samples)
            assert self._model_pool.size == new_pool.size
            self._model_pool = new_pool

    def _load_latent_rollout_env(self):
        if self._latent_rollout_env is not None:
            return self._latent_rollout_env

        device = 'cpu'
        if self._latent_rollout_device not in (None, '-1', 'cpu'):
            device = 'cuda'

        from mopo.models.latent_wm_env import LatentWMEnv
        self._latent_rollout_env = LatentWMEnv(
            dynamics_model_path=self._latent_dynamics_model_path,
            observation_model_path=self._latent_observation_model_path,
            static_fns=self._static_fns,
            device=device)
        if self._latent_rollout_env.z_dim != int(self._latent_dim):
            raise ValueError(
                "Latent rollout z_dim {} does not match latent_dim {}".format(
                    self._latent_rollout_env.z_dim, self._latent_dim))
        return self._latent_rollout_env

    def _rollout_latent_wm_model(self, rollout_batch_size, **kwargs):
        print('[ PO-MA-MOPO Latent Rollout ] Starting | Agents: {} | Epoch: {} | '
              'Rollout length: {} | Batch size: {}'.format(
            self._n_agents, self._epoch, self._rollout_length,
            rollout_batch_size))

        indices = self._pool.random_indices(rollout_batch_size)
        batch = self._pool.batch_by_indices(indices)
        batch = self._attach_latents_to_batch(batch, indices)

        obs = batch['observations']
        z = batch['latents']
        latent_env = self._load_latent_rollout_env()
        steps_added = []

        for i in range(self._rollout_length):
            if not self._rollout_random:
                actions_per_agent = []
                for agent_id, policy in enumerate(self._policies):
                    agent_obs = self._get_agent_obs_np(obs, agent_id)
                    agent_actions = policy.actions_np(agent_obs)
                    actions_per_agent.append(agent_actions)
                act = self._aggregate_actions(actions_per_agent)
            else:
                act = np.random.uniform(
                    low=-1, high=1,
                    size=(len(obs), self._action_shape[0]))

            next_z, rew, term, info = latent_env.step(
                z, act, deterministic=kwargs.get('deterministic', False))
            next_obs = info['next_observations']
            steps_added.append(len(obs))

            samples = {
                'observations': obs,
                'actions': act,
                'next_observations': next_obs,
                'rewards': rew,
                'terminals': term,
                'latents': z,
                'next_latents': next_z,
            }
            self._model_pool.add_samples(samples)

            nonterm_mask = ~term.squeeze(-1)
            if nonterm_mask.sum() == 0:
                print('[ PO-MA-MOPO Latent Rollout ] Breaking early: {} | {} / {}'.format(
                    i, nonterm_mask.sum(), nonterm_mask.shape))
                break

            obs = next_obs[nonterm_mask]
            z = next_z[nonterm_mask]

        mean_rollout_length = sum(steps_added) / rollout_batch_size
        rollout_stats = {'mean_rollout_length': mean_rollout_length}
        print('[ PO-MA-MOPO Latent Rollout ] Added: {:.1e} | Model pool: {:.1e} '
              '(max {:.1e}) | Length: {:.2f}'.format(
            sum(steps_added), self._model_pool.size,
            self._model_pool._max_size, mean_rollout_length))
        return rollout_stats

    # ════════════════════════════════════════════════════════════════════════
    
    

    def _rollout_model(self, rollout_batch_size, **kwargs):
        return self._rollout_latent_wm_model(rollout_batch_size, **kwargs)

    # ════════════════════════════════════════════════════════════════════════
    
    # ════════════════════════════════════════════════════════════════════════

    def _evaluation_paths(self, *args, **kwargs):
        from softlearning.samplers.utils import rollouts

        action_decomposition = self._action_decomposition

        class MultiAgentPolicy:
            def __init__(self, policies, action_decomposition):
                self.policies = policies
                self.action_decomposition = action_decomposition

            def actions_np(self, observations):
                
                if isinstance(observations, list):
                    observations = np.array(observations)
                if observations.ndim == 3 and observations.shape[0] == 1:
                    observations = observations[0]
                elif observations.ndim == 1:
                    observations = observations[None, :]

                actions_per_agent = []
                for agent_id, policy in enumerate(self.policies):
                    cfg = self.action_decomposition['agents'][agent_id]
                    
                    agent_obs = observations[:, cfg['obs_indices']]
                    agent_actions = policy.actions_np(agent_obs)
                    actions_per_agent.append(agent_actions)

                
                if self.action_decomposition is not None:
                    full_action_dim = sum(
                        len(cfg['indices'])
                        for cfg in self.action_decomposition['agents']
                    )
                    batch_size = observations.shape[0]
                    aggregated = np.zeros((batch_size, full_action_dim), dtype=np.float32)
                    for agent_id, agent_cfg in enumerate(self.action_decomposition['agents']):
                        aggregated[:, agent_cfg['indices']] = actions_per_agent[agent_id]
                    return aggregated
                else:
                    return np.concatenate(actions_per_agent, axis=1)

            def reset(self):
                for policy in self.policies:
                    if hasattr(policy, 'reset'):
                        policy.reset()

        wrapped_policy = MultiAgentPolicy(self._policies, action_decomposition)

        if self._eval_n_episodes == 0:
            return []

        max_path_length = getattr(
            self, '_max_path_length',
            getattr(self._evaluation_environment, '_max_episode_steps', 1000)
        )

        paths = rollouts(
            self._eval_n_episodes,
            self._evaluation_environment,
            wrapped_policy,
            max_path_length,
            render_mode=self._eval_render_mode)

        return paths

    # ════════════════════════════════════════════════════════════════════════
    
    # ════════════════════════════════════════════════════════════════════════

    def _load_latent_cache(self):
        if self._latent_cache is not None:
            return self._latent_cache

        if not os.path.exists(self._latent_cache_path):
            raise FileNotFoundError(
                "Latent cache not found: {}. Generate it with "
                    "GRU/precompute_latent_states.py first.".format(
                    self._latent_cache_path))

        cache = np.load(self._latent_cache_path)
        if 'z' not in cache or 'next_z' not in cache:
            raise KeyError(
                "Latent cache must contain 'z' and 'next_z' arrays: {}".format(
                    self._latent_cache_path))

        z = cache['z'].astype(np.float32)
        next_z = cache['next_z'].astype(np.float32)
        if z.ndim != 2 or next_z.ndim != 2:
            raise ValueError(
                "Latent cache arrays must be rank-2, got z={} next_z={}".format(
                    z.shape, next_z.shape))
        if z.shape != next_z.shape:
            raise ValueError(
                "Latent cache z and next_z shapes differ: {} vs {}".format(
                    z.shape, next_z.shape))
        if z.shape[1] != int(self._latent_dim):
            raise ValueError(
                "Latent cache dim {} does not match latent_dim {}".format(
                    z.shape[1], self._latent_dim))

        self._latent_cache = {'z': z, 'next_z': next_z}
        print('[ PO-MA-MOPO ] Loaded latent cache: {} | shape={}'.format(
            self._latent_cache_path, z.shape))
        return self._latent_cache

    def _attach_latents_to_batch(self, batch, indices):
        cache = self._load_latent_cache()
        indices = np.asarray(indices, dtype=np.int64)
        if indices.size and indices.max() >= cache['z'].shape[0]:
            raise IndexError(
                "Replay index {} exceeds latent cache size {}".format(
                    indices.max(), cache['z'].shape[0]))

        batch = dict(batch)
        batch['latents'] = cache['z'][indices]
        batch['next_latents'] = cache['next_z'][indices]
        return batch

    def _training_batch(self, batch_size=None):
        batch_size = batch_size or self.sampler._batch_size
        env_batch_size = int(batch_size * self._real_ratio)
        model_batch_size = batch_size - env_batch_size

        indices = self._pool.random_indices(env_batch_size)
        batch = self._pool.batch_by_indices(indices)
        env_batch = self._attach_latents_to_batch(batch, indices)
        if model_batch_size <= 0:
            return env_batch

        model_batch = self._model_pool.random_batch(model_batch_size)
        keys = set(env_batch.keys()) & set(model_batch.keys())
        return {
            k: np.concatenate((env_batch[k], model_batch[k]), axis=0)
            for k in keys
        }

    def _get_feed_dict(self, iteration, batch):
        feed_dict = super(PO_MAMOPO, self)._get_feed_dict(iteration, batch)

        if 'latents' not in batch or 'next_latents' not in batch:
            raise KeyError(
                "Latent critic batch is missing 'latents'/'next_latents'.")
        feed_dict[self._latents_ph] = batch['latents']
        feed_dict[self._next_latents_ph] = batch['next_latents']

        return feed_dict

    def _do_training(self, iteration, batch):
        self._training_progress.update()
        self._training_progress.set_description()

        feed_dict = self._get_feed_dict(iteration, batch)

        ops_to_run = {'Q': self._training_ops['Q']}

        for agent_id in range(self._n_agents):
            ops_to_run[f'policy_{agent_id}'] =\
                self._training_ops[f'policy_train_op_agent_{agent_id}']

            if f'temperature_alpha_agent_{agent_id}' in self._training_ops:
                ops_to_run[f'alpha_{agent_id}'] =\
                    self._training_ops[f'temperature_alpha_agent_{agent_id}']

        self._session.run(ops_to_run, feed_dict)

        if iteration % self._target_update_interval == 0:
            self._update_target()

    def get_diagnostics(self, iteration, batch, training_paths, evaluation_paths):
        feed_dict = self._get_feed_dict(iteration, batch)

        (Q_values, Q_losses, alpha, global_step) = self._session.run(
            (self._Q_values,
             self._Q_losses,
             self._alpha,
             self.global_step),
            feed_dict)

        diagnostics = OrderedDict({
            'Q-avg': np.mean(Q_values),
            'Q-std': np.std(Q_values),
            'Q_loss': np.mean(Q_losses),
            'alpha': alpha,
        })

        
        agent_0_obs = batch['observations'][:, self._action_decomposition['agents'][0]['obs_indices']]
        policy_diagnostics = self._policies[0].get_diagnostics(agent_0_obs)
        diagnostics.update({
            f'policy/{key}': value
            for key, value in policy_diagnostics.items()
        })

        
        if hasattr(self, '_alphas') and self._alphas:
            alphas = self._session.run(
                [self._alphas[i] for i in range(self._n_agents)],
                feed_dict)
            for i, alpha in enumerate(alphas):
                diagnostics[f'alpha_agent_{i}'] = alpha

        diagnostics['n_agents'] = self._n_agents
        diagnostics['action_aggregation'] = self._action_aggregation

        return diagnostics

    def _log_policy(self):
        import pickle
        import mopo.utils.filesystem as filesystem

        save_path = os.path.join(self._log_dir, 'models')
        filesystem.mkdir(save_path)

        for agent_id, policy in enumerate(self._policies):
            weights = policy.get_weights()
            data = {'policy_weights': weights}
            full_path = os.path.join(
                save_path,
                f'policy_agent_{agent_id}_{self._total_timestep}.pkl')
            print(f'[ PO-MA-MOPO ] Saving policy {agent_id} to: {full_path}')
            pickle.dump(data, open(full_path, 'wb'))

    @property
    def tf_saveables(self):
        saveables = {}

        for agent_id in range(self._n_agents):
            if hasattr(self, '_policy_optimizers') and agent_id in self._policy_optimizers:
                saveables[f'policy_optimizer_agent_{agent_id}'] =\
                    self._policy_optimizers[agent_id]
            if hasattr(self, '_log_alphas') and agent_id in self._log_alphas:
                saveables[f'log_alpha_agent_{agent_id}'] =\
                    self._log_alphas[agent_id]
            if hasattr(self, '_alpha_optimizers') and agent_id in self._alpha_optimizers:
                saveables[f'alpha_optimizer_agent_{agent_id}'] =\
                    self._alpha_optimizers[agent_id]

        if hasattr(self, '_Q_optimizers'):
            for i, optimizer in enumerate(self._Q_optimizers):
                saveables[f'Q_optimizer_{i}'] = optimizer

        return saveables
