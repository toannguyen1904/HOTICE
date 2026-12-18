"""Generate procedural obstacle scenes and their HOD-PF fields.

Scenes are named as in data/assets:
  * TypiObs/<name>  -- hand-designed obstacle layouts (see typical_obstacle.py)
  * RandObs/D<d>G<g>L<l>O<o>S<seed> -- random layouts: difficulty d/10, g ground blocks,
    l lateral (wall) blocks per side, o overhead blocks, generator seed.

Each scene folder gets obs.npy (occupancy), obs.obj (mesh for simulation/rendering),
sdf.npy, bf.npy, gf.npy (standard guidance field) and gf_inflation.npy (object-centric
guidance field, obstacles inflated by PFConfig.box_inflation_margin).

    python procedural_obstacle_generation/main.py TypiObs/bend RandObs/D8G1L1O5S62
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pf_modular import (  # noqa: E402
    PFConfig, grad3, make_guidance_field_progressive, make_inflated_guidance_field, make_sdf,
)
from random_obstacle import Cfg as ObsCfg, generate_occupancy, make_axes  # noqa: E402
from typical_obstacle import build_obstacles  # noqa: E402
from utils import marching_cubes_mesh  # noqa: E402

_ASSETS = Path(__file__).resolve().parents[1] / "data" / "assets"


def better_mesh(spacing, obs_mask):
    """Outer skin of the obstacles as a mesh (boundary voxels cleared to keep it closed)."""
    obs_mask[:, 0, :] = 0
    obs_mask[:, -1, :] = 0
    obs_mask[:, :, -1] = 0
    return marching_cubes_mesh(1 - obs_mask, spacing=spacing)


def save_scene(out_dir: Path, obs_mask: np.ndarray, xv, yv, zv, cfg: PFConfig) -> None:
    """Write the occupancy, mesh and HOD-PF fields of one scene."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Meshed first: better_mesh clears the grid-boundary voxels of obs_mask in place, and the
    # fields below are computed on that cleared mask.
    better_mesh((cfg.voxel,) * 3, obs_mask).export(str(out_dir / "obs.obj"))
    sdf = make_sdf(obs_mask, cfg.voxel)          # (Nx, Ny, Nz), negative inside obstacles
    bf = grad3(sdf, cfg.voxel)                   # (Nx, Ny, Nz, 3) boundary field
    X, Y, Z = np.meshgrid(xv, yv, zv, indexing="ij")
    _, gf = make_guidance_field_progressive(cfg, (X, Y, Z), obs_mask, cfg.goal_w, bf, sdf)
    _, gf_inf = make_inflated_guidance_field(cfg, (X, Y, Z), sdf, bf, cfg.goal_w)
    np.save(out_dir / "sdf.npy", sdf)
    np.save(out_dir / "bf.npy", bf)
    np.save(out_dir / "gf.npy", gf)
    np.save(out_dir / "gf_inflation.npy", gf_inf)
    np.save(out_dir / "obs.npy", obs_mask.astype(np.uint8))
    print(f"wrote {out_dir}")


def _pf_config(obs_cfg: ObsCfg) -> PFConfig:
    cfg = PFConfig()
    for name in ("voxel", "start_w", "goal_w", "origin_w", "Lx", "Ly", "Lz"):
        setattr(cfg, name, getattr(obs_cfg, name))
    return cfg


def generate_random_obstacle(difficulty, seed, n_rect_R, n_rect_F, n_rect_C):
    """RandObs/D<difficulty*10>G<n_rect_F>L<n_rect_R>O<n_rect_C>S<seed>."""
    name = f"D{int(difficulty * 10)}G{n_rect_F:01d}L{n_rect_R:01d}O{n_rect_C:01d}S{seed}"
    obs_cfg = ObsCfg(difficulty=difficulty, seed=seed, n_rect_L=n_rect_R, n_rect_R=n_rect_R,
                     n_rect_F=n_rect_F, n_rect_C=n_rect_C)
    obs_mask, xv, yv, zv = generate_occupancy(obs_cfg)
    if not obs_mask.any():
        print(f"{name}: empty layout, skipped")
        return
    save_scene(_ASSETS / "RandObs" / name, obs_mask, xv, yv, zv, _pf_config(obs_cfg))


def generate_typical_obstacle(scene_type):
    """TypiObs/<scene_type>, built by typical_obstacle.build_obstacles."""
    cfg = _pf_config(ObsCfg())
    xv, yv, zv = make_axes(cfg)
    X, Y, Z = np.meshgrid(xv, yv, zv, indexing="ij")
    obs_mask = build_obstacles(scene_type, (X, Y, Z))
    save_scene(_ASSETS / "TypiObs" / scene_type, obs_mask, xv, yv, zv, cfg)


def generate(scene: str) -> None:
    pool, name = Path(scene).parent.name, Path(scene).name
    if pool == "TypiObs":
        generate_typical_obstacle(name)
    elif pool == "RandObs":
        m = re.fullmatch(r"D(\d+)G(\d+)L(\d+)O(\d+)S(\d+)", name)
        if m is None:
            raise ValueError(f"Bad RandObs name {name!r} (expected D<d>G<g>L<l>O<o>S<seed>)")
        d, g, lat, o, seed = map(int, m.groups())
        generate_random_obstacle(d / 10, seed, lat, g, o)
    else:
        raise ValueError(f"{scene}: only TypiObs/ and RandObs/ scenes are procedural; "
                         f"RealObs scenes come from realistic_obstacle_generation/main.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("scenes", nargs="+", help="e.g. TypiObs/bend RandObs/D8G1L1O5S62")
    for s in parser.parse_args().scenes:
        generate(s)
