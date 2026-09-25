
import importlib  
import multiprocessing  
import os  
import uuid  
from pprint import pformat  

import ray  
from ray import tune  
from ray.autoscaler.commands import exec_cluster  

from softlearning.misc.utils import datetimestamp, PROJECT_PATH  



AUTOSCALER_DEFAULT_CONFIG_FILE_GCE = os.path.join(
    PROJECT_PATH, 'config', 'ray-autoscaler-gce.yaml')


AUTOSCALER_DEFAULT_CONFIG_FILE_EC2 = os.path.join(
    PROJECT_PATH, 'config', 'ray-autoscaler-ec2.yaml')


def _normalize_trial_resources(resources, cpu, gpu, extra_cpu, extra_gpu):
    if resources is None:
        resources = {}

    
    if cpu is not None:
        resources['cpu'] = cpu

    
    if gpu is not None:
        resources['gpu'] = gpu

    
    if extra_cpu is not None:
        resources['extra_cpu'] = extra_cpu

    
    if extra_gpu is not None:
        resources['extra_gpu'] = extra_gpu

    return resources


def add_command_line_args_to_variant_spec(variant_spec, command_line_args):
    
    variant_spec['run_params'].update({
        'checkpoint_frequency': (
            command_line_args.checkpoint_frequency
            if command_line_args.checkpoint_frequency is not None
            else variant_spec['run_params'].get('checkpoint_frequency', 0)
        ),
        
        'checkpoint_at_end': (
            command_line_args.checkpoint_at_end
            if command_line_args.checkpoint_at_end is not None
            else variant_spec['run_params'].get('checkpoint_at_end', True)
        ),
    })

    
    variant_spec['restore'] = command_line_args.restore

    return variant_spec


def generate_experiment(trainable_class, variant_spec, command_line_args):
    
    params = variant_spec.get('algorithm_params')

    
    local_dir = os.path.join(params.get('log_dir'), params.get('domain'))

    
    resources_per_trial = _normalize_trial_resources(
        command_line_args.resources_per_trial,
        command_line_args.trial_cpus,
        command_line_args.trial_gpus,
        command_line_args.trial_extra_cpus,
        command_line_args.trial_extra_gpus)

    
    experiment_id = params.get('exp_name')

    
    
    if 'pool_load_max_size' in variant_spec['algorithm_params']['kwargs']:
        max_size = variant_spec['algorithm_params']['kwargs']['pool_load_max_size']
        
        experiment_id = '{}_{}e3'.format(experiment_id, int(max_size/1000))
    ####

    
    variant_spec = add_command_line_args_to_variant_spec(
        variant_spec, command_line_args)

    
    if command_line_args.video_save_frequency is not None:
        assert 'algorithm_params' in variant_spec
        variant_spec['algorithm_params']['kwargs']['video_save_frequency'] = (
            command_line_args.video_save_frequency)

    def create_trial_name_creator(trial_name_template=None):
        if not trial_name_template:
            return None

        def trial_name_creator(trial):
            return trial_name_template.format(trial=trial)

        return tune.function(trial_name_creator)

    
    experiment = {
        'run': trainable_class,  
        'resources_per_trial': resources_per_trial,  
        'config': variant_spec,  
        'local_dir': local_dir,  
        'num_samples': command_line_args.num_samples,  
        'upload_dir': command_line_args.upload_dir,  
        'checkpoint_freq': (
            variant_spec['run_params']['checkpoint_frequency']),  
        'checkpoint_at_end': (
            variant_spec['run_params']['checkpoint_at_end']),  
        'trial_name_creator': create_trial_name_creator(
            command_line_args.trial_name_template),  
        'restore': command_line_args.restore,  
    }

    return experiment_id, experiment


def unique_cluster_name(args):
    cluster_name_parts = (
        datetimestamp(''),  
        str(uuid.uuid4())[:6],  
        args.domain,  
        args.task  
    )
    
    cluster_name = "-".join(cluster_name_parts).lower()
    return cluster_name


def get_experiments_info(experiments):
    
    
    number_of_trials = {
        experiment_id: len(list(
            tune.suggest.variant_generator.generate_variants(
                experiment_spec['config'])
        )) * experiment_spec['num_samples']
        for experiment_id, experiment_spec in experiments.items()
    }

    
    total_number_of_trials = sum(number_of_trials.values())

    experiments_info = {
        "number_of_trials": number_of_trials,
        "total_number_of_trials": total_number_of_trials,
    }

    return experiments_info


def confirm_yes_no(prompt):
    
    yes = {'yes', 'ye', 'y'}
    
    no = {'no', 'n'}

    
    choice = input(prompt).lower()
    while True:
        if choice in yes:
            return True
        elif choice in no:
            exit(0)  
        else:
            print("Please respond with 'yes' or 'no'.\n(yes/no)")
        choice = input().lower()


def run_example_dry(example_module_name, example_argv):
    
    example_module = importlib.import_module(example_module_name)

    
    example_args = example_module.get_parser().parse_args(example_argv)
    
    variant_spec = example_module.get_variant_spec(example_args)
    
    trainable_class = example_module.get_trainable_class(example_args)

    
    experiment_id, experiment = generate_experiment(
        trainable_class, variant_spec, example_args)

    experiments = {experiment_id: experiment}

    
    experiments_info = get_experiments_info(experiments)
    number_of_trials = experiments_info["number_of_trials"]
    total_number_of_trials = experiments_info["total_number_of_trials"]

    
    experiments_info_text = f"""
Dry run.

Experiment specs:
{pformat(experiments, indent=2)}

Number of trials:
{pformat(number_of_trials, indent=2)}

Number of total trials (including samples/seeds): {total_number_of_trials}
"""

    print(experiments_info_text)


def run_example_local(example_module_name, example_argv, local_mode=False):
    
    example_module = importlib.import_module(example_module_name)

    
    example_args = example_module.get_parser().parse_args(example_argv)
    variant_spec = example_module.get_variant_spec(example_args)
    trainable_class = example_module.get_trainable_class(example_args)

    
    experiment_id, experiment = generate_experiment(
        trainable_class, variant_spec, example_args)
    experiments = {experiment_id: experiment}

    
    ray.init(
        num_cpus=example_args.cpus,  
        num_gpus=example_args.gpus,  
        resources=example_args.resources or {},  
        local_mode=local_mode,  
        include_webui=example_args.include_webui,  
        temp_dir=example_args.temp_dir)  

    
    tune.run_experiments(
        experiments,
        with_server=example_args.with_server,  
        server_port=4321,  
        scheduler=None)  


def run_example_debug(example_module_name, example_argv):
    debug_example_argv = []

    
    for option in example_argv:
        if '--trial-cpus' in option:
            
            available_cpus = multiprocessing.cpu_count()
            debug_example_argv.append(f'--trial-cpus={available_cpus}')
        elif '--upload-dir' in option:
            
            print(f"Ignoring {option} due to debug mode.")
            continue
        else:
            debug_example_argv.append(option)

    
    run_example_local(example_module_name, debug_example_argv, local_mode=True)


def run_example_cluster(example_module_name, example_argv):
    
    example_module = importlib.import_module(example_module_name)

    
    example_args = example_module.get_parser().parse_args(example_argv)
    variant_spec = example_module.get_variant_spec(example_args)
    trainable_class = example_module.get_trainable_class(example_args)

    
    experiment_id, experiment = generate_experiment(
        trainable_class, variant_spec, example_args)
    experiments = {experiment_id: experiment}

    
    redis_address = ray.services.get_node_ip_address() + ':6379'

    
    ray.init(
        redis_address=redis_address,  
        num_cpus=example_args.cpus,
        num_gpus=example_args.gpus,
        local_mode=False,  
        include_webui=example_args.include_webui,
        temp_dir=example_args.temp_dir)

    
    tune.run_experiments(
        experiments,
        with_server=example_args.with_server,
        server_port=4321,
        scheduler=None,
        queue_trials=True)  


def launch_example_cluster(example_module_name,
                           example_argv,
                           config_file,
                           screen,
                           tmux,
                           stop,
                           start,
                           override_cluster_name,
                           port_forward):
    
    example_module = importlib.import_module(example_module_name)

    
    example_args = example_module.get_parser().parse_args(example_argv)
    variant_spec = example_module.get_variant_spec(example_args)
    trainable_class = example_module.get_trainable_class(example_args)

    
    experiment_id, experiment = generate_experiment(
        trainable_class, variant_spec, example_args)
    experiments = {experiment_id: experiment}

    
    experiments_info = get_experiments_info(experiments)
    total_number_of_trials = experiments_info['total_number_of_trials']

    
    if not example_args.upload_dir:
        confirm_yes_no(
            "`upload_dir` is empty. No results will be uploaded to cloud"
            " storage. Use `--upload-dir` argument to set upload dir."
            " Continue without upload directory?\n(yes/no) ")

    
    confirm_yes_no(f"Launch {total_number_of_trials} trials?\n(yes/no) ")

    
    override_cluster_name = override_cluster_name or unique_cluster_name(
        example_args)

    
    cluster_command_parts = (
        'softlearning',
        'run_example_cluster',
        example_module_name,
        *example_argv)
    cluster_command = ' '.join(cluster_command_parts)

    
    return exec_cluster(
        config_file=config_file,  
        cmd=cluster_command,  
        docker=False,  
        screen=screen,  
        tmux=tmux,  
        stop=stop,  
        start=start,  
        override_cluster_name=override_cluster_name,  
        port_forward=port_forward)  


def launch_example_gce(*args, config_file, **kwargs):
    
    config_file = (
        config_file or AUTOSCALER_DEFAULT_CONFIG_FILE_GCE)

    return launch_example_cluster(
        *args,
        config_file=config_file,
        **kwargs)


def launch_example_ec2(*args, config_file, **kwargs):
    
    config_file = (
        config_file or AUTOSCALER_DEFAULT_CONFIG_FILE_EC2)

    
    launch_example_cluster(
        *args,
        config_file=config_file,
        **kwargs)
