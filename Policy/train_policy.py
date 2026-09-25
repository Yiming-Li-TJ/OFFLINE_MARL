
import os
import copy
import glob
import pickle
import sys
import numpy as np
from gym import spaces

import tensorflow as tf
from ray import tune


from softlearning.environments.utils import get_environment_from_params
from softlearning.policies.utils import get_policy_from_variant, get_policy
from softlearning.replay_pools.utils import get_replay_pool_from_variant
from softlearning.samplers.utils import get_sampler_from_variant
from softlearning.value_functions.utils import get_Q_function_from_variant

from softlearning.misc.utils import set_seed, initialize_tf_variables
from examples.instrument import run_example_local

from mopo.static import get_static_fns


def _resolve_latent_precompute_env(variant, kwargs):
    if kwargs.get('latent_precompute_env'):
        return kwargs['latent_precompute_env']

    pool_load_path = kwargs.get('pool_load_path', '')
    if isinstance(pool_load_path, str) and pool_load_path.startswith('d4rl/'):
        return pool_load_path.split('/', 1)[1]

    environment_params = variant['environment_params']
    domain = environment_params['training']['domain'].lower()
    task = variant.get('task') or environment_params['training'].get('task')
    return '{}-{}'.format(domain, task)


def _maybe_precompute_latent_cache(variant):
    algorithm_params = variant.get('algorithm_params', {})
    kwargs = algorithm_params.get('kwargs', {})
    if not kwargs.get('use_latent_critic', False):
        return

    cache_path = kwargs.get('latent_cache_path')
    if not cache_path:
        raise ValueError(
            "use_latent_critic=True requires latent_cache_path in algorithm kwargs")

    if os.path.exists(cache_path):
        print("[ ExperimentRunner ] Latent cache exists:", cache_path)
        return

    checkpoint_path = (
        kwargs.get('latent_checkpoint_path')
        or kwargs.get('latent_model_checkpoint')
        or kwargs.get('latent_wm_checkpoint')
    )
    if not checkpoint_path:
        raise FileNotFoundError(
            "Latent cache not found: {}. Add latent_checkpoint_path to the "
            "config so main can generate it automatically.".format(cache_path))
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            "latent_checkpoint_path not found: {}".format(checkpoint_path))

    env_name = _resolve_latent_precompute_env(variant, kwargs)
    gpu = kwargs.get('latent_precompute_gpu', '-1')
    chunk_size = int(kwargs.get('latent_precompute_chunk_size', 4096))

    print("[ ExperimentRunner ] Latent cache missing; precomputing now")
    print("[ ExperimentRunner ]   env       :", env_name)
    print("[ ExperimentRunner ]   checkpoint:", checkpoint_path)
    print("[ ExperimentRunner ]   output    :", cache_path)
    print("[ ExperimentRunner ]   gpu       :", gpu)

    from argparse import Namespace
    from GRU.precompute_latent_states import precompute

    precompute(Namespace(
        env=env_name,
        checkpoint=checkpoint_path,
        output=cache_path,
        gpu=gpu,
        chunk_size=chunk_size,
    ))


class ExperimentRunner(tune.Trainable):

    def _setup(self, variant):
        
        set_seed(variant['run_params']['seed'])

        
        self._variant = variant

        _maybe_precompute_latent_cache(self._variant)

        
        
        gpu_options = tf.GPUOptions(allow_growth=True)
        session = tf.Session(config=tf.ConfigProto(gpu_options=gpu_options))

        
        tf.keras.backend.set_session(session)
        self._session = tf.keras.backend.get_session()

        
        self.train_generator = None
        self._built = False  

    def _stop(self):
        tf.reset_default_graph()  
        tf.keras.backend.clear_session()  

    def _build(self):
        
        variant = copy.deepcopy(self._variant)

        
        environment_params = variant['environment_params']

        
        training_environment = self.training_environment = (
            get_environment_from_params(environment_params['training']))

        
        
        evaluation_environment = self.evaluation_environment = (
            get_environment_from_params(environment_params['evaluation'])
            if 'evaluation' in environment_params
            else training_environment)

        
        
        replay_pool = self.replay_pool = (
            get_replay_pool_from_variant(variant, training_environment))

        
        
        sampler = self.sampler = get_sampler_from_variant(variant)

        algorithm_params = variant.get('algorithm_params', {})
        kwargs = algorithm_params.get('kwargs', {})
        n_agents = kwargs.get('n_agents', 1)
        use_latent_critic = kwargs.get('use_latent_critic', False)
        latent_dim = kwargs.get('latent_dim', None)

        required = {
            'n_agents > 1': n_agents > 1,
            'use_pomdp=True': bool(kwargs.get('use_pomdp', False)),
            'use_latent_critic=True': bool(use_latent_critic),
            'use_latent_wm_rollout=True': bool(
                kwargs.get('use_latent_wm_rollout', False)),
            "latent_rollout_model_type='torch_bnn_observation'": (
                kwargs.get('latent_rollout_model_type') ==
                'torch_bnn_observation'),
        }
        missing = [name for name, enabled in required.items() if not enabled]
        if missing:
            raise ValueError(
                'Policy.train_policy only supports latent multi-agent POMDP; '
                'missing requirements: {}'.format(', '.join(missing)))

        
        
        q_environment = training_environment
        if use_latent_critic:
            if latent_dim is None:
                raise ValueError(
                    "use_latent_critic=True requires latent_dim in algorithm kwargs")

            q_environment = copy.copy(training_environment)
            q_environment._observation_space = spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(int(latent_dim),),
                dtype=np.float32)

            print("[ ExperimentRunner ] Latent critic enabled")
            print("[ ExperimentRunner ] Q observation shape: {} -> {}".format(
                training_environment.active_observation_shape,
                q_environment.active_observation_shape))

        Qs = self.Qs = get_Q_function_from_variant(
            variant, q_environment)

        self._is_multi_agent = True
        domain = environment_params['training']['domain']
        action_scheme = kwargs.get('action_scheme', '3x1')
        from obs_decomposition import get_obs_decomposition
        action_decomposition = get_obs_decomposition(domain.lower(), action_scheme)
        print("[ ExperimentRunner ] Latent POMDP observation decomposition loaded")

        
        self.policies = []
        self.action_decomposition = action_decomposition

        for i, agent_config in enumerate(action_decomposition['agents']):
            agent_action_dim = len(agent_config['indices'])
            agent_obs_dim = len(agent_config['obs_indices'])
            agent_env = copy.deepcopy(training_environment)
            agent_env._action_space = spaces.Box(
                low=-1.0, high=1.0,
                shape=(agent_action_dim,), dtype=np.float32)
            agent_env._observation_space = spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(agent_obs_dim,), dtype=np.float32)

            policy = get_policy_from_variant(
                variant, agent_env, Qs, output_shape=(agent_action_dim,))
            policy._name = f"{policy._name}_agent_{i}_{agent_config['name']}"
            policy._agent_id = i
            policy._agent_config = agent_config
            policy._action_indices = agent_config['indices']
            self.policies.append(policy)
            print(f"[ ExperimentRunner ] Agent {i} ({agent_config['name']}): "
                  f"controls {agent_config['parts']} "
                  f"(indices {agent_config['indices']}) -> action_dim={agent_action_dim}")

        self.policy = self.policies[0]
        self.initial_exploration_policies = []
        for i, agent_config in enumerate(action_decomposition['agents']):
            agent_action_dim = len(agent_config['indices'])
            agent_env = copy.deepcopy(training_environment)
            agent_env._action_space = spaces.Box(
                low=-1.0, high=1.0,
                shape=(agent_action_dim,), dtype=np.float32)
            init_policy = get_policy('UniformPolicy', agent_env)
            init_policy._agent_id = i
            init_policy._action_indices = agent_config['indices']
            self.initial_exploration_policies.append(init_policy)

        self.initial_exploration_policy = self.initial_exploration_policies[0]

        
        domain = environment_params['training']['domain']
        static_fns = get_static_fns(domain)

        
        algorithm_type = variant['algorithm_params'].get('type', 'MOPO')
        if algorithm_type != 'MOPO':
            raise ValueError(
                "Policy.train_policy only supports type='MOPO'; got {}".format(
                    algorithm_type))
        from Policy.latent_pomdp import PO_MAMOPO
        self.algorithm = PO_MAMOPO(
                training_environment=training_environment,
                evaluation_environment=evaluation_environment,
                policies=self.policies,
                initial_exploration_policies=self.initial_exploration_policies,
                Qs=Qs,
                pool=replay_pool,
                static_fns=static_fns,
                sampler=sampler,
                session=self._session,

                
                n_agents=n_agents,
                action_decomposition=action_decomposition,  
                action_aggregation=kwargs.get('action_aggregation', 'concatenate'),
                agent_weights=kwargs.get('agent_weights', None),

                
                **{k: v for k, v in kwargs.items()
                   if k not in ['n_agents', 'action_scheme', 'action_aggregation',
                'agent_weights', 'use_pomdp']}
                )

        
        initialize_tf_variables(self._session, only_uninitialized=True)
        self._built = True
        print("[ ExperimentRunner ] Build complete")

    def _train(self):
        
        if not self._built:
            self._build()

        
        
        if self.train_generator is None:
            self.train_generator = self.algorithm.train()

        
        
        
        
        
        diagnostics = next(self.train_generator)

        return diagnostics

    

    def _pickle_path(self, checkpoint_dir):
        return os.path.join(checkpoint_dir, 'checkpoint.pkl')

    def _replay_pool_pickle_path(self, checkpoint_dir):
        return os.path.join(checkpoint_dir, 'replay_pool.pkl')

    def _tf_checkpoint_prefix(self, checkpoint_dir):
        return os.path.join(checkpoint_dir, 'checkpoint')

    def _get_tf_checkpoint(self):
        tf_checkpoint = tf.train.Checkpoint(**self.algorithm.tf_saveables)
        return tf_checkpoint

    @property
    def picklables(self):
        base_picklables = {
            'variant': self._variant,
            'training_environment': self.training_environment,
            'evaluation_environment': self.evaluation_environment,
            'sampler': self.sampler,
            'algorithm': self.algorithm,
            'Qs': self.Qs,
        }

        
        if hasattr(self, '_is_multi_agent') and self._is_multi_agent:
            base_picklables['policies_weights'] = [
                policy.get_weights() for policy in self.policies
            ]
            base_picklables['n_agents'] = len(self.policies)
        else:
            base_picklables['policy_weights'] = self.policy.get_weights()

        return base_picklables

    def _save(self, checkpoint_dir):
        
        pickle_path = self._pickle_path(checkpoint_dir)
        with open(pickle_path, 'wb') as f:
            pickle.dump(self.picklables, f)

        
        
        if self._variant['run_params'].get('checkpoint_replay_pool', False):
            self._save_replay_pool(checkpoint_dir)

        
        tf_checkpoint = self._get_tf_checkpoint()
        tf_checkpoint.save(
            file_prefix=self._tf_checkpoint_prefix(checkpoint_dir),
            session=self._session)

        return os.path.join(checkpoint_dir, '')

    def _save_replay_pool(self, checkpoint_dir):
        replay_pool_pickle_path = self._replay_pool_pickle_path(
            checkpoint_dir)
        self.replay_pool.save_latest_experience(replay_pool_pickle_path)

    def _restore_replay_pool(self, current_checkpoint_dir):
        
        experiment_root = os.path.dirname(current_checkpoint_dir)

        
        
        experience_paths = [
            self._replay_pool_pickle_path(checkpoint_dir)
            for checkpoint_dir in sorted(glob.iglob(
                os.path.join(experiment_root, 'checkpoint_*')))
        ]

        
        for experience_path in experience_paths:
            self.replay_pool.load_experience(experience_path)

    def _restore(self, checkpoint_dir):
        assert isinstance(checkpoint_dir, str), checkpoint_dir
        checkpoint_dir = checkpoint_dir.rstrip('/')

        
        with self._session.as_default():
            pickle_path = self._pickle_path(checkpoint_dir)
            with open(pickle_path, 'rb') as f:
                picklable = pickle.load(f)

        
        training_environment = self.training_environment = picklable['training_environment']
        evaluation_environment = self.evaluation_environment = picklable['evaluation_environment']

        
        replay_pool = self.replay_pool = (
            get_replay_pool_from_variant(self._variant, training_environment))

        if self._variant['run_params'].get('checkpoint_replay_pool', False):
            self._restore_replay_pool(checkpoint_dir)

        
        sampler = self.sampler = picklable['sampler']
        Qs = self.Qs = picklable['Qs']

        self._is_multi_agent = True
        if 'n_agents' not in picklable:
            raise ValueError("Only latent multi-agent POMDP checkpoints are supported")

        
        kwargs = self._variant.get('algorithm_params', {}).get('kwargs', {})
        if not kwargs.get('use_pomdp', False):
            raise ValueError("Only latent multi-agent POMDP checkpoints are supported")
        domain = self._variant['environment_params']['training']['domain']
        action_scheme = kwargs.get('action_scheme', '3x1')
        static_fns = get_static_fns(domain)

        from obs_decomposition import get_obs_decomposition
        action_decomposition = get_obs_decomposition(domain.lower(), action_scheme)

        
        n_agents = picklable['n_agents']
        policies_weights = picklable['policies_weights']

        self.policies = []
        for i in range(n_agents):
            agent_config = action_decomposition['agents'][i]
            agent_action_dim = len(agent_config['indices'])
            agent_env = copy.deepcopy(training_environment)
            agent_env._action_space = spaces.Box(
                low=-1.0, high=1.0,
                shape=(agent_action_dim,), dtype=np.float32)
            agent_obs_dim = len(agent_config['obs_indices'])
            agent_env._observation_space = spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(agent_obs_dim,), dtype=np.float32)
            policy = get_policy_from_variant(
                self._variant, agent_env, Qs,
                output_shape=(agent_action_dim,))
            policy._name = f"{policy._name}_agent_{i}"
            policy.set_weights(policies_weights[i])
            self.policies.append(policy)

        self.policy = self.policies[0]
        self.initial_exploration_policies = [
            get_policy('UniformPolicy', training_environment)
            for _ in range(n_agents)
        ]
        self.initial_exploration_policy = self.initial_exploration_policies[0]
        print(f"[ Restore ] Restored {n_agents} policy networks")

        
        algorithm_type = self._variant['algorithm_params'].get('type', 'MOPO')
        if algorithm_type != 'MOPO':
            raise ValueError(
                "Policy.train_policy only supports type='MOPO'; got {}".format(
                    algorithm_type))
        from Policy.latent_pomdp import PO_MAMOPO
        self.algorithm = PO_MAMOPO(
                training_environment=training_environment,
                evaluation_environment=evaluation_environment,
                policies=self.policies,
                initial_exploration_policies=self.initial_exploration_policies,
                Qs=Qs,
                pool=replay_pool,
                static_fns=static_fns,
                sampler=sampler,
                session=self._session,

                
                n_agents=n_agents,
                action_decomposition=action_decomposition,  
                action_aggregation=kwargs.get('action_aggregation', 'concatenate'),
                agent_weights=kwargs.get('agent_weights', None),

                
                **{k: v for k, v in kwargs.items()
                   if k not in ['n_agents', 'action_scheme', 'action_aggregation',
                'agent_weights', 'use_pomdp']}
                )

        
        self.algorithm.__setstate__(picklable['algorithm'].__getstate__())

        
        tf_checkpoint = self._get_tf_checkpoint()
        status = tf_checkpoint.restore(tf.train.latest_checkpoint(
            os.path.split(self._tf_checkpoint_prefix(checkpoint_dir))[0]))
        status.assert_consumed().run_restore_ops(self._session)

        initialize_tf_variables(self._session, only_uninitialized=True)

        
        for Q, Q_target in zip(self.algorithm._Qs, self.algorithm._Q_targets):
            Q_target.set_weights(Q.get_weights())

        self._built = True
        print("[ Restore ] Checkpoint restoration complete")


def main(argv=None):
    
    
    run_example_local(__package__, argv)


if __name__ == '__main__':
    
    
    main(argv=sys.argv[1:])
