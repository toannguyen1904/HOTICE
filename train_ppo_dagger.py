"""Student training: DAgger distillation of the per-scene teachers, followed by PPO.

Each training env is assigned one teacher's scene and is supervised by that teacher. The
schedule is two-phase: KL imitation of the teachers for the first `dagger_timesteps` env
steps (1B), then PPO until `num_timesteps` (10B).

    python train_ppo_dagger.py --task G1HoticeStudent --exp-name student \
        --teacher-restore-names $(cat scripts/teachers_train75.txt)

The teachers are G1HoticeTeacher runs (train_ppo.py / scripts/train_teachers.sh).
"""
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import tyro

import hotice
from train_ppo import Args, apply_args_to_config, make_run_dir, run_training

STUDENT_TASK = "G1HoticeStudent"


@dataclass
class DaggerArgs(Args):
    task: str = STUDENT_TASK
    teacher_restore_names: list[str] = field(default_factory=list)  # teacher runs under data/logs
    dagger_timesteps: Optional[int] = None   # env steps of the DAgger phase; default: config (1B)


def _teacher_config(ckpt: Path) -> dict:
    path = ckpt.parent / "config.json"
    if not path.exists():
        raise FileNotFoundError(f"Teacher checkpoint {ckpt} has no config.json next to it")
    return json.loads(path.read_text())


def configure_teachers(task_cfg, teacher_names: list[str]) -> None:
    """Point the student at its teachers: one scene per teacher, plus the teacher networks."""
    if not teacher_names:
        raise ValueError("Set --teacher-restore-names")
    env_cfg, dagger_cfg = task_cfg.env_config, task_cfg.policy_config.dagger_config

    ckpts, scenes = [], []
    for name in teacher_names:
        ckpt = hotice.get_latest_ckpt(name)
        if ckpt is None:
            raise FileNotFoundError(f"No checkpoint for teacher run {name}")
        t_env = _teacher_config(ckpt)["env_config"]
        if "num_act_lower" not in t_env:
            raise ValueError(f"Teacher {name} is not a dual-agent G1HoticeTeacher run")
        if float(t_env["pf_config"]["dx"]) != float(env_cfg.pf_config.dx):
            raise ValueError(f"Teacher {name} uses a different scene voxel size")
        ckpts.append(str(ckpt))
        scenes.append(t_env["pf_config"]["path"])

    t_cfg = _teacher_config(Path(ckpts[0]))
    env_cfg.pf_config.paths = scenes
    env_cfg.pf_config.path = scenes[0]
    env_cfg.pf_config.sampling_weights = [1.0] * len(scenes)
    dagger_cfg.teacher_restore_names = list(teacher_names)
    dagger_cfg.teacher_checkpoint_paths = ckpts
    dagger_cfg.teacher_action_size_lower = int(t_cfg["env_config"]["num_act_lower"])
    dagger_cfg.teacher_action_size_upper = int(t_cfg["env_config"]["num_act_upper"])
    dagger_cfg.teacher_policy_hidden_layer_sizes = list(
        t_cfg["policy_config"]["network_factory"]["policy_hidden_layer_sizes"])


def train(args: DaggerArgs):
    if args.task != STUDENT_TASK:
        raise ValueError(f"--task must be {STUDENT_TASK}")
    task_cfg = hotice.registry.get(args.task, "config")
    apply_args_to_config(args, task_cfg.policy_config, task_cfg.env_config)
    configure_teachers(task_cfg, args.teacher_restore_names)
    if args.dagger_timesteps is not None:
        task_cfg.policy_config.dagger_config.dagger_timesteps = args.dagger_timesteps
    if args.debug:
        task_cfg.policy_config.dagger_config.dagger_timesteps = 50_000

    exp_name = args.exp_name or "student"
    if args.debug:
        exp_name = f"debug_{exp_name}"
    run_name, ckpt_path = make_run_dir(args.task, exp_name, args.run_name)
    run_training(args.task, task_cfg, run_name, ckpt_path, args)


if __name__ == "__main__":
    train(tyro.cli(DaggerArgs))
