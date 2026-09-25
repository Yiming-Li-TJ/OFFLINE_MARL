"""Train latent WM artifacts and then launch policy training.

Experiment configs describe the task and training options, but contain no
machine-specific artifact paths. This launcher resolves workspace-relative
paths, trains missing stages, and injects the final paths into the policy
subprocess through environment variables.
"""

import argparse
from datetime import datetime
import importlib
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def load_config(value):
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    if candidate.suffix == ".py" and candidate.is_file():
        module_name = ".".join(candidate.relative_to(ROOT).with_suffix("").parts)
        module = importlib.import_module(module_name)
    else:
        module_name = value
        module = importlib.import_module(module_name)
    params = getattr(module, "params", None)
    if params is None:
        raise ValueError("Config {!r} does not define params".format(value))
    if hasattr(params, "toDict"):
        params = params.toDict()
    return params, module_name


def task_slug(domain, task):
    dataset = task[:-3] if task.endswith("-v2") else task
    return "{}_{}".format(domain, dataset.replace("-", "_"))


def command_options(values):
    result = []
    for key, value in values.items():
        option = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                result.append(option)
        elif value is not None:
            result.extend([option, str(value)])
    return result


class Pipeline:
    def __init__(self, params, config_module, args):
        self.config_module = config_module
        self.args = args
        self.settings = dict(params.get("pipeline", {}))
        self.domain = params["domain"]
        self.task = params["task"]
        self.slug = task_slug(self.domain, self.task)
        self.mode = args.wm_mode or self.settings.get("wm_mode")
        if self.mode == "finetuned":
            self.mode = "refined"
        if self.mode not in ("base", "refined"):
            raise ValueError(
                "pipeline.wm_mode must be 'base', 'refined', or 'finetuned'")
        self.gpu = str(self.settings.get("gpu", "-1"))
        self.latent_dir = ROOT / "GRU" / "results" / self.slug
        self.gru_checkpoint = self.latent_dir / "model.pt"
        self.latent_npz = self.latent_dir / "latents_full_replay.npz"
        self.base_dir = ROOT / "wm" / self.slug / "base"
        self.refined_dir = ROOT / "wm" / self.slug / "refined"

    def run(self, command):
        printable = subprocess.list2cmdline([str(item) for item in command])
        print("\n[ pipeline ]", printable, flush=True)
        if not self.args.dry_run:
            subprocess.run([str(item) for item in command], cwd=str(ROOT), check=True)

    def python_stage(self, script, options):
        self.run([sys.executable, str(ROOT / script)] + command_options(options))

    def ensure_latents(self, domain, task, checkpoint=None):
        slug = task_slug(domain, task)
        output_dir = ROOT / "GRU" / "results" / slug
        model_path = checkpoint or output_dir / "model.pt"
        npz_path = output_dir / "latents_full_replay.npz"
        env_name = "{}-{}".format(domain, task)
        output_dir.mkdir(parents=True, exist_ok=True)

        if checkpoint is None and (self.args.force or not model_path.is_file()):
            options = dict(self.settings.get("gru_args", {}))
            options.update({"env": env_name, "save_path": model_path, "gpu": self.gpu})
            self.python_stage("GRU/train_latent_world_model.py", options)
        if self.args.force or not npz_path.is_file():
            if self.args.dry_run or model_path.is_file():
                options = dict(self.settings.get("precompute_args", {}))
                options.update({
                    "env": env_name, "checkpoint": model_path,
                    "output": npz_path, "gpu": self.gpu,
                })
                self.python_stage("GRU/precompute_latent_states.py", options)
            else:
                raise FileNotFoundError("GRU checkpoint was not produced: {}".format(model_path))
        return npz_path

    def ensure_base(self):
        dynamics = self.base_dir / "dynamics_model.pt"
        observation = self.base_dir / "observation_model.pt"
        self.base_dir.mkdir(parents=True, exist_ok=True)
        if self.args.force or not dynamics.is_file():
            options = dict(self.settings.get("base_dynamics_args", {}))
            options.update({
                "npz_path": self.latent_npz, "save_dir": self.base_dir,
                "gpu": self.gpu,
            })
            self.python_stage("Base_WM/train_base_dynamics.py", options)
        if self.args.force or not observation.is_file():
            options = dict(self.settings.get("base_obs_args", {}))
            options.update({
                "npz_path": self.latent_npz, "save_dir": self.base_dir,
                "gpu": self.gpu,
            })
            self.python_stage("Base_WM/train_base_obs.py", options)
        return dynamics, observation

    def expected_refined(self):
        options = dict(self.settings.get("refined_args", {}))
        n_rounds = int(options.get("n_rounds", 50))
        round_dir = self.refined_dir / "round_{:03d}".format(n_rounds)
        dynamics = round_dir / "dynamics_model.pt"
        observation = round_dir / "observation_model.pt"
        if dynamics.is_file() and observation.is_file():
            return dynamics, observation
        return None

    def archive_refined(self):
        if not self.refined_dir.exists() or not any(self.refined_dir.iterdir()):
            return
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        archive = self.refined_dir.with_name("refined_archive_{}".format(timestamp))
        counter = 1
        while archive.exists():
            archive = self.refined_dir.with_name(
                "refined_archive_{}_{}".format(timestamp, counter))
            counter += 1
        self.refined_dir.rename(archive)
        print("[ pipeline ] archived previous refined output:", archive, flush=True)

    def ensure_refined(self, base_dynamics, base_observation):
        existing = self.expected_refined()
        if existing and not self.args.force:
            return existing
        if self.args.force and not self.args.dry_run:
            self.archive_refined()
        if (self.refined_dir.exists() and any(self.refined_dir.iterdir())
                and not (self.args.force and self.args.dry_run)):
            raise RuntimeError(
                "Refined output is incomplete: {}. Re-run with --force to "
                "archive it and restart refinement.".format(self.refined_dir))

        datasets = self.settings.get("refinement_datasets", [self.task])
        npz_paths = []
        for dataset in datasets:
            if isinstance(dataset, str):
                dataset_domain, dataset_task = self.domain, dataset
            else:
                dataset_domain = dataset.get("domain", self.domain)
                dataset_task = dataset["task"]
            npz_paths.append(self.ensure_latents(
                dataset_domain, dataset_task, checkpoint=self.gru_checkpoint))

        options = dict(self.settings.get("refined_args", {}))
        # npz-paths is nargs='+', so construct this command explicitly.
        command = [
            sys.executable, str(ROOT / "Refined_WM" / "refined_wm.py"),
            "--npz-paths", *[str(path) for path in npz_paths],
            "--dynamics-checkpoint", str(base_dynamics),
            "--observation-checkpoint", str(base_observation),
            "--output-root", str(self.refined_dir), "--gpu", self.gpu,
        ] + command_options(options)
        self.run(command)
        result = self.expected_refined()
        if self.args.dry_run:
            n_rounds = int(options.get("n_rounds", 50))
            round_dir = self.refined_dir / "round_{:03d}".format(n_rounds)
            return round_dir / "dynamics_model.pt", round_dir / "observation_model.pt"
        if not result:
            raise RuntimeError("Refinement completed without a valid round checkpoint")
        return result

    def launch_policy(self, dynamics, observation):
        env = os.environ.copy()
        env.update({
            "MAMOPO_LATENT_NPZ": str(self.latent_npz),
            "MAMOPO_DYNAMICS_CHECKPOINT": str(dynamics),
            "MAMOPO_OBSERVATION_CHECKPOINT": str(observation),
        })
        command = [
            sys.executable, "-m", "Policy.train_policy",
            "--config", self.config_module,
        ] + list(self.settings.get("policy_args", [])) + self.args.policy_arg
        print("\n[ pipeline ] final WM:", dynamics.parent, flush=True)
        print("[ pipeline ]", subprocess.list2cmdline(command), flush=True)
        if not self.args.dry_run:
            subprocess.run(command, cwd=str(ROOT), env=env, check=True)

    def execute(self):
        self.latent_npz = self.ensure_latents(self.domain, self.task)
        base_dynamics, base_observation = self.ensure_base()
        if self.mode == "refined":
            dynamics, observation = self.ensure_refined(
                base_dynamics, base_observation)
        else:
            dynamics, observation = base_dynamics, base_observation
        if not self.args.skip_policy:
            self.launch_policy(dynamics, observation)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train/reuse GRU and latent WM, then train a policy.")
    parser.add_argument("--config", required=True,
                        help="Config .py path or dotted Python module")
    parser.add_argument("--wm-mode", choices=("base", "refined", "finetuned"), default=None,
                        help="Override pipeline.wm_mode from the config")
    parser.add_argument("--force", action="store_true",
                        help="Retrain GRU/base stages instead of reusing checkpoints")
    parser.add_argument("--skip-policy", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--policy-arg", action="append", default=[],
                        help="Extra policy launcher argument; repeat for multiple values")
    return parser.parse_args()


def main():
    args = parse_args()
    params, config_module = load_config(args.config)
    Pipeline(params, config_module, args).execute()


if __name__ == "__main__":
    main()
