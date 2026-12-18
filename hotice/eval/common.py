"""Helpers for policy playback (mj_onnx_play) and ONNX export (brax2onnx)."""
import copy
import json
import re

import numpy as np
import onnxruntime as rt

import hotice

ONNX_2A = ("policy_lower.onnx", "policy_upper.onnx")

# env_config fields baked into a training run that playback must reproduce.
_CKPT_OVERRIDE_FIELDS = (
    "box_use_inflation",
    "episode_length",
    "term_collision_threshold",
    "box_drop_threshold",
)


def run_config(exp_name: str) -> dict:
    """The run's checkpoints/config.json, or {} when it has none."""
    path = hotice.get_path_log(exp_name) / "checkpoints" / "config.json"
    return json.loads(path.read_text()) if path.exists() else {}


def run_task(exp_name: str) -> str:
    """Task of a run: the "task" entry of its config.json, else parsed from a run name of the
    form <MMDDHHMM>_<Task>_<suffix> (as written by train_ppo.py)."""
    task = run_config(exp_name).get("task")
    if task:
        return task
    m = re.match(r"^\d+_([A-Za-z0-9]+)_", hotice.get_path_log(exp_name).name)
    if not m:
        raise ValueError(f"Cannot infer the task of run {exp_name!r}; pass it explicitly.")
    return m.group(1)


def run_task_config(exp_name: str, task: str):
    """Registry config of `task` with the run's network and observation sizes applied."""
    task_cfg = copy.deepcopy(hotice.registry.get(task, "config"))
    saved = run_config(exp_name)
    for field, value in saved.get("env_config", {}).items():
        if field in ("num_obs", "num_pri", "num_act", "num_act_lower", "num_act_upper"):
            task_cfg.env_config[field] = value
    for field, value in saved.get("policy_config", {}).get("network_factory", {}).items():
        if field in task_cfg.policy_config.network_factory:
            task_cfg.policy_config.network_factory[field] = value
    return task_cfg


def apply_ckpt_config(env_cfg, exp_name: str) -> None:
    """Copy the playback-relevant env_config fields from the run's config.json, so the box
    guidance field and the failure thresholds match how the policy was trained."""
    saved = run_config(exp_name).get("env_config", {})
    for field in _CKPT_OVERRIDE_FIELDS:
        if field in saved:
            env_cfg[field] = saved[field]


def set_box_noise(env_cfg, enabled: bool) -> None:
    """Box tracking noise (box_pos / box_ori scales) on or off."""
    if not enabled:
        env_cfg.noise_config.scales.box_pos = 0.0
        env_cfg.noise_config.scales.box_ori = 0.0


def policy_files(exp_name: str, task: str, ckpt=None, auto_export: bool = True):
    """Return (checkpoint dir, ONNX actor paths) for a run, exporting the ONNX if missing.

    `ckpt` is a step number or a checkpoint path; None selects the newest checkpoint.
    """
    want = ONNX_2A
    ckpt_dir = hotice.resolve_ckpt(exp_name, ckpt)
    if ckpt_dir is None:
        raise FileNotFoundError(f"No checkpoint found for {exp_name}")
    if not all((ckpt_dir / f).exists() for f in want):
        if not auto_export:
            raise FileNotFoundError(
                f"{ckpt_dir} has no {'/'.join(want)}. Export it with "
                f"`python -m hotice.eval.brax2onnx --exp_name {exp_name}`.")
        print(f"[eval] exporting {'/'.join(want)} for {exp_name} @ {ckpt_dir.name}")
        # Imported lazily: brax2onnx pulls in TensorFlow, which playback never needs.
        from hotice.eval import brax2onnx
        brax2onnx.export_onnx(ckpt_dir, run_task_config(exp_name, task))
    return ckpt_dir, [ckpt_dir / f for f in want]


class OnnxPolicy:
    """One actor, or the lower + upper actors of a dual-agent policy. Both actors read the same
    observation; their actions are concatenated [lower, upper]."""

    _OUT = ["continuous_actions"]

    def __init__(self, paths, single_thread: bool = False):
        opts = rt.SessionOptions()
        if single_thread:
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
        self._sessions = [rt.InferenceSession(str(p), sess_options=opts,
                                              providers=["CPUExecutionProvider"])
                          for p in paths]

    def act(self, obs: np.ndarray) -> np.ndarray:
        parts = [s.run(self._OUT, {"obs": obs})[0][0] for s in self._sessions]
        return parts[0] if len(parts) == 1 else np.concatenate(parts)


def episode_status(env, state, cfg, goal_x, max_steps):
    """Outcome of a HOTICE rollout after the latest step, mirroring the training terminations.

    Returns (status, base_x); status is one of "success", "box_drop", "fall",
    "robot_collision", "box_collision", "timeout", or None while the episode is running.
    The geom-contact terminations of the training env (foot-foot, box-thigh, box-head) are
    not checked.
    """
    info = state.info
    step = int(info["step"])
    base_x = float(env.mj_data.qpos[0])

    box_z = float(env.mj_data.xpos[env._box_body_id][2])
    if box_z < cfg.box_drop_threshold:
        return "box_drop", base_x

    # Pelvis flipped (gravity z < 0 when upside down) or head too low.
    if float(env.get_gravity("pelvis")[2]) < 0.0 or float(info["head_pos"][2]) < 0.7:
        return "fall", base_x

    # Checked after drop/fall, so failing on the finishing step is not credited.
    if base_x >= goal_x:
        return "success", base_x

    # Obstacle penetration (SDF below -threshold), after a 50-step settle window as in training.
    if step >= 50:
        thr = cfg.term_collision_threshold
        robot_keys = ("headdf", "pelvdf", "torsdf", "feetdf", "handsdf", "kneesdf", "shldsdf")
        if any(np.any(info[k] < -thr) for k in robot_keys):
            return "robot_collision", base_x
        if np.any(info["boxdf"] < -thr):
            return "box_collision", base_x

    if step >= max_steps:
        return "timeout", base_x
    return None, base_x
