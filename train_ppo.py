"""Dual-agent PPO training of a teacher (privileged observation) for one scene.

    python train_ppo.py --obs-path data/assets/TypiObs/bend

Every hyperparameter defaults to the value used for the released policies (see the task configs in
hotice/envs/g1/). Runs are written to data/logs/<MMDDHHMM>_<task>_<exp_name>/, or to
data/logs/<run_name>/ when --run-name is given.
"""
import functools
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_triton_gemm_any=True"
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "true")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402
import tyro  # noqa: E402
from absl import logging  # noqa: E402

import hotice  # noqa: E402
from hotice import update_file_handler  # noqa: E402
from hotice.constant import PATH_LOG  # noqa: E402
from hotice.learning.policy.ppo import train_2a as ppo_2a  # noqa: E402
from hotice.learning.train.pf_utils import wrap_for_brax_training_reset  # noqa: E402


@dataclass
class Args:
    task: str = "G1HoticeTeacher"    # teacher task (train_ppo_dagger.py trains the student)
    exp_name: Optional[str] = None  # run name suffix; default: the scene, e.g. TypiObs_bend
    run_name: Optional[str] = None  # run folder under data/logs; default: <MMDDHHMM>_<task>_<exp_name>
    obs_path: str = "data/assets/TypiObs/empty"   # scene folder with sdf.npy, bf.npy, gf.npy, gf_inflation.npy
    num_timesteps: Optional[int] = None   # default: task config (400M)
    num_envs: Optional[int] = None        # default: task config (32768)
    num_evals: Optional[int] = None       # evaluations (= checkpoints + 1); default: task config
    seed: Optional[int] = None            # default: task config (0)
    restore_name: Optional[str] = None    # resume from the newest checkpoint of this run
    warmstart_states_path: Optional[str] = None   # pre-traversal states; default: task config
    # HOD-PF reward scales (None = task config default, the value of the released policies).
    groundgf: Optional[float] = None    # feet guidance alignment
    grounddf: Optional[float] = None    # feet SDF penalty
    lateralgf: Optional[float] = None   # hands guidance alignment
    lateraldf: Optional[float] = None   # hands / knees / shoulders SDF penalty
    overheadgf: Optional[float] = None  # head guidance alignment
    overheaddf: Optional[float] = None  # head SDF penalty
    boxgf: Optional[float] = None       # object-corner guidance alignment
    boxdf: Optional[float] = None       # object-corner SDF penalty
    convert_onnx: bool = True     # export the final actor(s) to ONNX
    wandb: bool = False           # log to Weights & Biases (WANDB_PROJECT / WANDB_ENTITY env vars)
    debug: bool = False           # tiny configuration for a quick smoke test


# CLI flag -> reward-scale keys it sets.
_REWARD_FLAGS = {
    "groundgf": ("feetgf",),
    "grounddf": ("feetdf",),
    "lateralgf": ("handsgf",),
    "lateraldf": ("handsdf", "kneesdf", "shldsdf"),
    "overheadgf": ("headgf",),
    "overheaddf": ("headdf",),
    "boxgf": ("boxgf",),
    "boxdf": ("boxdf",),
}


def scene_name(obs_path: str) -> str:
    """`data/assets/TypiObs/bend` -> `TypiObs_bend`."""
    p = Path(obs_path)
    return f"{p.parent.name}_{p.name}"


def make_run_dir(task: str, exp_name: str, run_name: Optional[str] = None) -> tuple[str, Path]:
    run_name = run_name or f"{datetime.now().strftime('%m%d%H%M')}_{task}_{exp_name}"
    ckpt_path = PATH_LOG / run_name / "checkpoints"
    ckpt_path.mkdir(parents=True, exist_ok=True)
    update_file_handler(filename=PATH_LOG / run_name / "info.log")
    logging.info(f"Checkpoint path: {ckpt_path}")
    return run_name, ckpt_path


def apply_args_to_config(args: Args, policy_cfg, env_cfg) -> None:
    """Apply the command-line overrides to the task configuration."""
    if args.debug:
        policy_cfg.update(
            num_timesteps=100_000, num_evals=2, batch_size=8, num_minibatches=2, num_envs=16,
            episode_length=200, unroll_length=10, num_updates_per_batch=1,
            num_resets_per_eval=1, num_eval_envs=128, training_metrics_steps=1000,
        )
    else:
        if args.num_timesteps is not None:
            policy_cfg.num_timesteps = args.num_timesteps
        if args.num_evals is not None:
            policy_cfg.num_evals = args.num_evals
        if args.num_envs is not None:
            if args.num_envs % policy_cfg.num_minibatches != 0:
                raise ValueError(f"--num-envs must be divisible by num_minibatches "
                                 f"({policy_cfg.num_minibatches})")
            policy_cfg.num_envs = args.num_envs
            policy_cfg.batch_size = args.num_envs // policy_cfg.num_minibatches
    if args.seed is not None:
        policy_cfg.seed = args.seed
    if args.restore_name is not None:
        policy_cfg.restore_checkpoint_path = str(hotice.get_latest_ckpt(args.restore_name))

    scales = env_cfg.reward_config.scales
    for flag, keys in _REWARD_FLAGS.items():
        value = getattr(args, flag)
        if value is None:
            continue
        for key in keys:
            if key not in scales:
                raise ValueError(f"--{flag}: task has no reward term '{key}'")
            scales[key] = value

    env_cfg.pf_config.path = args.obs_path
    if args.warmstart_states_path is not None:
        env_cfg.warmstart_states_path = args.warmstart_states_path
    # Episodes start from a pre-traversal state; the DR function also sets each env's box
    # mass/size from that state.
    from hotice.envs.g1.env_hotice import make_warmstart_domain_randomize_hotice
    policy_cfg.randomization_fn = make_warmstart_domain_randomize_hotice(env_cfg.warmstart_states_path)


def make_train_fn(task_cfg, ckpt_path: Path):
    """Dual-agent PPO train() with the task's parameters bound."""
    policy_cfg, env_cfg = task_cfg.policy_config, task_cfg.env_config
    params = policy_cfg.to_dict()
    params["wrap_env_fn"] = wrap_for_brax_training_reset
    params["save_checkpoint_path"] = ckpt_path
    from hotice.learning.policy.ppo.networks_2a import make_ppo_networks_2a
    params["network_factory"] = functools.partial(
        make_ppo_networks_2a,
        action_size_lower=env_cfg.num_act_lower,
        action_size_upper=env_cfg.num_act_upper,
        **policy_cfg.network_factory,
    )
    return functools.partial(ppo_2a.train, **params)


def save_config(task: str, task_cfg, ckpt_path: Path) -> None:
    cfg = json.loads(task_cfg.to_json_best_effort())
    (ckpt_path / "config.json").write_text(json.dumps({"task": task, **cfg}, indent=4))


def init_wandb(run_name: str, task: str, task_cfg) -> None:
    import wandb
    wandb.init(name=run_name, project=os.environ.get("WANDB_PROJECT", "hotice"),
               entity=os.environ.get("WANDB_ENTITY"), dir=str(PATH_LOG),
               config={"task": task, **json.loads(task_cfg.to_json_best_effort())})


def make_progress_fn(run_name: str, total_steps: int, use_wandb: bool):
    times = [time.monotonic()]

    def progress(num_steps, metrics):
        times.append(time.monotonic())
        if metrics and use_wandb:
            import wandb
            wandb.log(metrics, step=num_steps)
        if num_steps > 0 and len(times) > 2:
            step_time = np.median(np.diff(times[1:]))
            steps_per_call = num_steps / (len(times) - 1)
            eta = (total_steps - num_steps) / steps_per_call * step_time
            logging.info(f"{run_name}: {num_steps} steps, ~{eta / 60:.0f} min left")

    return progress


def export_onnx(task_cfg, ckpt_path: Path) -> None:
    try:
        from hotice.eval.brax2onnx import export_onnx as _export
    except ImportError:
        logging.warning("TensorFlow/tf2onnx not installed; skipping ONNX export.")
        return
    ckpts = sorted((c for c in ckpt_path.iterdir() if c.is_dir() and c.name.isdigit()), key=lambda c: int(c.name))
    _export(ckpts[-1], task_cfg)


def run_training(task: str, task_cfg, run_name: str, ckpt_path: Path, args: Args) -> None:
    env_class = hotice.registry.get(task, "train_env_class")
    env_cfg, policy_cfg = task_cfg.env_config, task_cfg.policy_config
    save_config(task, task_cfg, ckpt_path)
    use_wandb = args.wandb and not args.debug
    if use_wandb:
        init_wandb(run_name, task, task_cfg)

    train_fn = make_train_fn(task_cfg, ckpt_path)
    train_fn(
        environment=env_class(task_type=env_cfg.task_type, config=env_cfg),
        eval_env=env_class(task_type=env_cfg.task_type, config=env_cfg),
        progress_fn=make_progress_fn(run_name, policy_cfg.num_timesteps, use_wandb),
        policy_params_fn=lambda *a: None,
    )
    logging.info(f"Run {run_name} done.")
    if args.convert_onnx:
        export_onnx(task_cfg, ckpt_path)


def train(args: Args):
    task_cfg = hotice.registry.get(args.task, "config")
    apply_args_to_config(args, task_cfg.policy_config, task_cfg.env_config)
    exp_name = args.exp_name or scene_name(args.obs_path)
    if args.debug:
        exp_name = f"debug_{exp_name}"
    run_name, ckpt_path = make_run_dir(args.task, exp_name, args.run_name)
    run_training(args.task, task_cfg, run_name, ckpt_path, args)


if __name__ == "__main__":
    train(tyro.cli(Args))
