"""Play a trained HOTICE policy in MuJoCo: interactive viewer, or a recorded video.

The robot starts from a pre-traversal state (holding the box) and the obstacle mesh of the
scene is simulated. The ONNX actor(s) of the run are exported on the fly if missing.

    # interactive viewer
    python -m hotice.eval.mj_onnx_play --exp-name student --obs-path data/assets/TypiObs/bend
    # headless video (written next to the checkpoint unless --video-path is given)
    python -m hotice.eval.mj_onnx_play --exp-name student --obs-path data/assets/TypiObs/bend --record
    # a teacher, with its privileged observation
    python -m hotice.eval.mj_onnx_play --exp-name teachers/TypiObs_bend --pri \
        --obs-path data/assets/TypiObs/bend
"""
import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import imageio
import mujoco
import numpy as np
import tyro

import hotice
from hotice.eval import common
from realistic_obstacle_generation.visual_scene import bundle_from_cli


@dataclass
class Args:
    exp_name: str                           # run directory under data/logs (e.g. student)
    task: Optional[str] = None              # default: read from the run's config.json
    ckpt: Optional[str] = None              # step number or checkpoint path; default: newest
    pri: bool = False                       # feed the privileged observation (teacher policies)
    obs_path: str = "data/assets/TypiObs/empty"   # scene folder (sdf/bf/gf/gf_inflation/obs.obj)
    warmstart_states_path: str = "data/warmstart/box_pickup_states.npz"   # pre-traversal states
    warmstart_idx: int = -1                 # pre-traversal state to start from (-1 = random)
    seed: Optional[int] = None              # seeds the state pick and the observation noise
    box_noise: bool = True                  # box pose tracking noise in the observation
    goal_x: float = 1.6                     # root x (m) counted as a completed traversal
    stop_on_end: bool = True                # stop at success / failure / timeout
    # RealObs scenes only, visual only: render the textured 3D-FRONT room instead of the voxel
    # mesh (needs the 3D-FRONT / 3D-FUTURE data, see realistic_obstacle_generation/config.py).
    realistic_mesh: bool = False
    vis_data_root: Optional[str] = None
    vis_height: float = 1.5                 # rendered room height (m); ~2.6 shows full walls
    # Video recording (headless).
    record: bool = False
    video_path: Optional[str] = None        # default: <checkpoint>/rollout.mp4
    video_width: int = 640
    video_height: int = 480
    cam_distance: float = 5.0
    cam_azimuth: float = 135.0
    cam_elevation: float = -20.0
    cam_lookat: Optional[str] = None        # "x,y,z"; default: follow the robot base


def play(args: Args):
    if args.seed is not None:
        np.random.seed(args.seed)
    task = args.task or common.run_task(args.exp_name)
    env_cfg = common.run_task_config(args.exp_name, task).env_config
    common.apply_ckpt_config(env_cfg, args.exp_name)
    common.set_box_noise(env_cfg, args.box_noise)
    env_cfg.pf_config.path = args.obs_path
    env_cfg.warmstart_states_path = args.warmstart_states_path
    env_cfg.pf_config.vis_bundle = bundle_from_cli(
        args.obs_path, args.realistic_mesh, 3.0, 2.0, args.vis_height,
        data_root=args.vis_data_root, log_prefix="[mj_onnx_play]",
    )

    ckpt_dir, onnx_paths = common.policy_files(args.exp_name, task, args.ckpt)
    print(f"[mj_onnx_play] {task} policy: {ckpt_dir}")
    policy = common.OnnxPolicy(onnx_paths)

    env_class = hotice.registry.get(task, "play_env_class")
    env = env_class(task_type=env_cfg.task_type, config=env_cfg, headless=args.record)
    env.pri = args.pri

    renderer = writer = cam = None
    if args.record:
        renderer = mujoco.Renderer(env.mj_model, height=args.video_height, width=args.video_width)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance = args.cam_distance
        cam.azimuth = args.cam_azimuth
        cam.elevation = args.cam_elevation
        if args.cam_lookat is not None:
            cam.lookat[:] = [float(v) for v in args.cam_lookat.split(",")]
        video_path = args.video_path or str(ckpt_dir / "rollout.mp4")
        Path(video_path).parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(video_path, fps=round(1.0 / env.dt))
        print(f"[mj_onnx_play] recording to {video_path}")

    state = env.reset(warmstart_idx=args.warmstart_idx)
    max_steps = int(env_cfg.episode_length)
    reported = False
    try:
        while True:
            action = policy.act(state.obs["state"].reshape(1, -1).astype(np.float32))
            state = env.step(state, action)

            if renderer is not None:
                if args.cam_lookat is None:
                    cam.lookat[:] = env.mj_data.qpos[:3]
                renderer.update_scene(env.mj_data, camera=cam)
                writer.append_data(renderer.render())

            status, base_x = common.episode_status(env, state, env_cfg, args.goal_x, max_steps)
            if status is not None and not reported:
                outcome = "SUCCESS" if status == "success" else f"FAIL ({status})"
                print(f"[mj_onnx_play] step {int(state.info['step'])}: {outcome}  "
                      f"base_x={base_x:.3f}")
                reported = True
                if args.stop_on_end or args.record:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        viewer = getattr(env, "viewer", None)
        if viewer is not None:
            viewer.close()
        if writer is not None:
            writer.close()
            print(f"[mj_onnx_play] video saved to {video_path}")
        if renderer is not None:
            renderer.close()


if __name__ == "__main__":
    play(tyro.cli(Args))
    # The passive viewer renders on a daemon thread that is never joined; a normal interpreter
    # shutdown can deadlock against its GLX teardown, so exit hard (everything is closed above).
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
