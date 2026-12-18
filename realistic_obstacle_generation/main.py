"""
Generate realistic (RealObs) scenes from 3D-FRONT.

    FRONT3D_ROOT=/path/to/3D-FRONT python realistic_obstacle_generation/main.py <uid>_S<seed> ...

A (start, goal) pair is sampled in the room, then the capture is baked into the
canonical scene frame (start->goal rotated onto +x, start at the world origin) and
voxelized into the canonical Lx x Ly x Lz grid — so the unmodified env consumes
RealObs exactly like TypiObs/RandObs.

Output mirrors `procedural_obstacle_generation/main.py`: writes obs.npy, sdf.npy,
bf.npy, gf.npy, gf_inflation.npy, obs.obj into
`data/assets/RealObs/<scene_uid>_S<seed>/`. The returned metadata dict carries the
canonical origin_w / start_w / goal_w plus the room-frame sampling provenance.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

# Allow running directly as a script (`python realistic_obstacle_generation/main.py`)
# in addition to `python -m realistic_obstacle_generation.main`: ensure the repo root
# is importable so the absolute package imports below resolve.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from procedural_obstacle_generation.pf_modular import (
    PFConfig,
    grad3,
    make_guidance_field_progressive,
    make_inflated_guidance_field,
    make_sdf,
)
from procedural_obstacle_generation.utils import marching_cubes_mesh

from realistic_obstacle_generation.config import RealCfg
from realistic_obstacle_generation.front_loader import list_scene_uids, load_scene
from realistic_obstacle_generation.voxelize import voxelize_scene
from realistic_obstacle_generation.walkable import build_walkable_mask, sample_start_goal


_log = logging.getLogger(__name__)


def _better_mesh(spacing, obs_mask):
    """Marching-cubes obstacle skin (mirrors procedural's `better_mesh`).

    Clears boundary voxels to keep the surface closed, inverts the mask so
    `marching_cubes` traces the obstacle shell, and returns a trimesh.
    """
    obs_mask = obs_mask.copy()
    obs_mask[:, 0, :] = 0
    obs_mask[:, -1, :] = 0
    obs_mask[:, :, -1] = 0
    inverted = 1 - obs_mask.astype(np.uint8)
    return marching_cubes_mesh(inverted, spacing=spacing)


def world_to_canon(sx: float, sy: float, theta: float) -> np.ndarray:
    """4x4 rigid transform mapping room world Z-up -> canonical scene frame.

    Rotates the sampled start->goal bearing `theta` onto +x and translates the
    start `(sx, sy)` to the world origin, so the transformed goal lands on the
    +x axis at distance `goal_radius` (the canonical goal). z is untouched.
    """
    c, s = np.cos(theta), np.sin(theta)
    M = np.eye(4, dtype=np.float64)
    # Rz(-theta): rotate world by -theta so the goal bearing aligns with +x.
    M[0, 0], M[0, 1] = c, s
    M[1, 0], M[1, 1] = -s, c
    # Translation = -Rz(-theta) @ [sx, sy, 0], so the start maps to (0, 0).
    M[0, 3] = -(c * sx + s * sy)
    M[1, 3] = -(-s * sx + c * sy)
    return M


def generate_realistic_scene(
    scene_index: int | None = None,
    seed: int | None = None,
    cfg: RealCfg | None = None,
    scene_uid: str | None = None,
) -> dict | None:
    """Process one 3D-FRONT scene (by `scene_uid`, or by index into the sorted UID list)
    into a canonical-frame capture written to <out_root>/<uid>_S<seed>.

    Returns the metadata dict on success, or None when the scene yields no usable
    (start, 2 m-radius goal) pair within the retry budget.
    """
    cfg = cfg or RealCfg()
    rng = np.random.default_rng(seed)

    if scene_uid is not None:
        uid = scene_uid
    else:
        uid = list_scene_uids(cfg.data_root)[scene_index]
    scene = load_scene(uid, cfg.data_root)

    mask2d, x0, y0, vx = build_walkable_mask(scene, cfg.data_root, cfg)
    if not mask2d.any():
        _log.info("scene %s has no walkable area after erosion", uid)
        return None

    sampled = sample_start_goal(mask2d, x0, y0, vx, cfg, rng)
    if sampled is None:
        _log.info("scene %s: failed to sample (start, goal) within retry budget", uid)
        return None
    (sx, sy), (gx, gy) = sampled

    # Bake this capture into the canonical scene frame so the unmodified env (robot
    # reset at world (0,0) facing +x, fixed pf_origin) consumes RealObs exactly
    # like TypiObs/RandObs. Everything below is expressed in canonical coordinates.
    theta = float(np.arctan2(gy - sy, gx - sx))
    to_canon = world_to_canon(sx, sy, theta)

    pfc = PFConfig()  # canonical origin_w/start_w/goal_w/Lx/Ly/Lz — the env's frame
    pfc.voxel = cfg.voxel
    # PFConfig and RealCfg must agree on grid geometry, else the fields and the
    # robot's fixed reset pose would be built on incompatible grids.
    assert cfg.voxel == pfc.voxel
    assert (cfg.Lx, cfg.Ly, cfg.Lz) == (pfc.Lx, pfc.Ly, pfc.Lz)
    assert cfg.robot_z == float(pfc.start_w[2])
    assert cfg.goal_radius == float(pfc.goal_w[0])

    origin_w = np.asarray(pfc.origin_w, dtype=np.float32)
    start_w = np.asarray(pfc.start_w, dtype=np.float32)
    goal_w = np.asarray(pfc.goal_w, dtype=np.float32)

    obs = voxelize_scene(scene, cfg.data_root, origin_w, pfc.Lx, pfc.Ly, pfc.Lz,
                         cfg.voxel, mesh_transform=to_canon)

    Nx = int(round(pfc.Lx / cfg.voxel))
    Ny = int(round(pfc.Ly / cfg.voxel))
    Nz = int(round(pfc.Lz / cfg.voxel))
    xv = origin_w[0] + (np.arange(Nx) + 0.5) * cfg.voxel
    yv = origin_w[1] + (np.arange(Ny) + 0.5) * cfg.voxel
    zv = origin_w[2] + (np.arange(Nz) + 0.5) * cfg.voxel
    X, Y, Z = np.meshgrid(xv, yv, zv, indexing="ij")

    sdf = make_sdf(obs, cfg.voxel)
    bf = grad3(sdf, cfg.voxel)
    _T, gf = make_guidance_field_progressive(pfc, (X, Y, Z), obs, goal_w, bf, sdf)
    # Anticipatory inflated field for the carried box (Option-B SDF-offset).
    _, gf_inf = make_inflated_guidance_field(pfc, (X, Y, Z), sdf, bf, goal_w)

    seed_tag = "R" if seed is None else str(seed)
    out_dir = Path(cfg.out_root) / f"{uid}_S{seed_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if obs.any():
        mesh = _better_mesh((cfg.voxel,) * 3, obs)
        mesh.export(str(out_dir / "obs.obj"))
    np.save(out_dir / "obs.npy", obs.astype(np.uint8))
    np.save(out_dir / "sdf.npy", sdf)
    np.save(out_dir / "bf.npy", bf)
    np.save(out_dir / "gf.npy", gf)
    np.save(out_dir / "gf_inflation.npy", gf_inf)  # shape (Nx, Ny, Nz, 3)

    return {
        "scene_uid": uid,
        "scene_index": scene_index,
        "sample_seed": seed,
        # Canonical frame — identical for every RealObs scene (parity with TypiObs/RandObs).
        "origin_w": origin_w,
        "voxel": cfg.voxel,
        "Lx": pfc.Lx,
        "Ly": pfc.Ly,
        "Lz": pfc.Lz,
        "start_w": start_w,
        "goal_w": goal_w,
        # Room-frame provenance: the sampled (start, goal) and bearing used to build
        # the world->canonical transform, kept for reproducibility/debugging.
        "room_start_xy": (sx, sy),
        "room_goal_xy": (gx, gy),
        "room_theta": theta,
        "out_dir": str(out_dir),
    }


def _main():
    parser = argparse.ArgumentParser(description="Generate realistic scenes from 3D-FRONT.")
    parser.add_argument("scenes", nargs="*",
                        help="RealObs scene names <uid>_S<seed> (e.g. from scripts/scenes_*.txt)")
    parser.add_argument("--scene_index", type=int, default=None,
                        help="Instead of names: index into the sorted list of 3D-FRONT scene UIDs.")
    parser.add_argument("--seed", type=int, default=0, help="Start/goal sampling seed (with --scene_index).")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    jobs = []
    for name in args.scenes:
        uid, _, seed = Path(name).name.rpartition("_S")
        jobs.append(dict(scene_uid=uid, seed=int(seed)))
    if args.scene_index is not None:
        jobs.append(dict(scene_index=args.scene_index, seed=args.seed))
    if not jobs:
        parser.error("give scene names or --scene_index")
    for job in jobs:
        meta = generate_realistic_scene(**job)
        if meta is None:
            print(f"{job}: unusable (no walkable area or sampling failed)")
        else:
            print(f"wrote {meta['out_dir']}")


if __name__ == "__main__":
    _main()
