import os
from dataclasses import dataclass, field
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class RealCfg:
    # Voxel grid geometry (parity with procedural PFConfig defaults). The capture
    # is baked into the canonical scene frame (start->goal rotated onto +x, start at
    # world origin), so these MUST match PFConfig's Lx/Ly/Lz for the env to consume
    # RealObs like TypiObs/RandObs.
    voxel: float = 0.04
    Lx: float = 3.0
    Ly: float = 2.0
    Lz: float = 1.5

    # Robot torso z used for start_w / goal_w (matches procedural).
    robot_z: float = 0.75

    # Goal sampled on a circle of this radius around the start.
    goal_radius: float = 2.0

    # Walkable-region erosion radius (m). 0.10 / 0.04 = 2.5 -> rounds to 3 voxels.
    walk_erode_r: float = 0.10

    # Furniture whose AABB.zmin is above this is treated as ceiling-mounted
    # for the walkable projection (so it does not block the floor).
    footprint_z_max: float = 1.0

    # Sampling retry budget. Total attempts <= max_start_retries * max_goal_retries.
    max_start_retries: int = 8
    max_goal_retries: int = 64

    # Dataset and output locations. data_root must contain the 3D-FRONT/ (scene JSONs),
    # 3D-FUTURE-model/ and, for textured rendering, 3D-FRONT-texture/ folders.
    data_root: Path = field(default_factory=lambda: Path(
        os.environ.get("FRONT3D_ROOT", _REPO_ROOT / "data" / "3D-FRONT")))
    out_root: Path = field(default_factory=lambda: _REPO_ROOT / "data" / "assets" / "RealObs")
