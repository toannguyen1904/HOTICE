"""Realistic 3D-FRONT geometry for RealObs playback rendering.

The play/eval scene normally draws obstacles from `obs.obj`, a marching-cubes shell of the
4 cm voxel grid. For RealObs captures that shell is a blue blob standing in for a furnished
apartment. This module rebuilds the *original* textured 3D-FRONT geometry (furniture + floor
+ walls, no ceiling) for a capture and bakes it into a MuJoCo asset bundle the play envs can
inject in place of `obs.obj`.

Purely visual: the obstacle geom uses an isolated contype bit and no contact pairs, and all
robot-obstacle interaction comes from sdf/gf/bf. Those fields always describe the 3x2x1.5 m
training crop, whatever `VisCfg` dimensions are rendered — a larger box is decoration, and
the robot will walk straight through a rendered wall (walls are not voxelized at all; see
`voxelize.py`).

The room->canonical transform is not persisted by the capture pipeline, but it is
deterministically recoverable: the directory name carries the scene uid and the sampling
seed, and the seed feeds only `sample_start_goal`. `build_visual_bundle` re-derives it and
(by default) proves it by re-voxelizing and comparing against the capture's own `obs.npy`.

CLI (pre-bake a bundle so playback pays no build cost):

    python -m realistic_obstacle_generation.visual_scene \
        --scene_dir data/assets/RealObs/<uid>_S<seed> --Lx 5 --Ly 4 --Lz 2.6
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator, NamedTuple

import numpy as np
import trimesh

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from realistic_obstacle_generation.config import RealCfg
from realistic_obstacle_generation.front_loader import (
    YUP_TO_ZUP,
    compose_transform,
    iter_furniture_instances,
    list_scene_uids,
    load_scene,
)
from realistic_obstacle_generation.main import world_to_canon
from realistic_obstacle_generation.voxelize import voxelize_scene
from realistic_obstacle_generation.walkable import build_walkable_mask, sample_start_goal

_log = logging.getLogger(__name__)

# Bump when the bundle layout or the geometry baked into it changes; stale caches rebuild.
#   2: furniture loaded from raw_model.obj (v1 bundles were sheared by the size rescale).
#   3: floor/walls clipped to the furniture span instead of the box, so furniture that
#      straddles the box edge still has floor under it.
VIS_SCHEMA_VERSION = 3

# Canonical grid origin. Baked meshes are written grid-local (canonical - ORIGIN_W) so they
# drop straight under the scene XML's <body name="scene" pos="-0.5 -1.0 0">, exactly where
# obs.obj sits today.
ORIGIN_W = np.array([-0.5, -1.0, 0.0], dtype=np.float64)

# Architectural mesh types to drop. Blacklist rather than whitelist so unusual types (Beam,
# Column, Flue, ...) still render and are handled by the z-clip.
#   Cornice / WallTop: ceiling trim, only visible from above.
#   WallBottom / Slab*: degenerate planes at z=0, coplanar with the MuJoCo floor.
ARCH_DROP_EXACT = {"Cornice", "WallTop", "WallBottom", "SlabTop", "SlabBottom"}
#   Any *Ceiling* variant (CustomizedCeiling, SmartCustomizedCeiling, Extrusion...) would
#   roof the scene over and block every elevated camera.
ARCH_DROP_SUBSTRING = ("Ceiling", "LightBand")

# Extra floor/wall kept beyond the rendered furniture, so nothing sits flush with the cut
# edge of the floor it stands on.
ARCH_MARGIN = 0.25


class VisualSceneError(RuntimeError):
    """Bundle cannot be built. Callers fall back to the voxel mesh."""


@dataclass
class VisCfg:
    """Rendered-region geometry. Defaults reproduce the training crop exactly."""

    # Rendered box size (m), centered on `center_x` in x and on 0 in y, resting on z=0.
    Lx: float = 3.0
    Ly: float = 2.0
    Lz: float = 1.5
    # Start->goal midpoint in canonical coords. The start is always (0, 0) and the goal is
    # (goal_radius, 0), so None derives the midpoint from RealCfg rather than assuming the
    # current goal_radius=2.0 — set it explicitly only to offset the framing deliberately.
    center_x: float | None = None
    # 3D-FRONT floors sit at exactly z=0, coplanar with the scene's floor plane.
    floor_z_lift: float = 0.003
    # Texture arch surfaces from 3D-FRONT-texture (else flat diffuse color).
    arch_textures: bool = True
    # MuJoCo consumes the OBJ V coordinate as-is, so no flip. Kept as a knob because the
    # 3D-FUTURE textures are UV atlases: get this wrong and every triangle samples a
    # different island, which renders as shiny black/white confetti rather than furniture.
    flip_v: bool = False

    def resolve_center_x(self, cfg: "RealCfg") -> float:
        return self.center_x if self.center_x is not None else cfg.goal_radius / 2.0

    def box(self, cfg: "RealCfg") -> tuple[np.ndarray, np.ndarray]:
        """Selection box (min, max) in canonical coords."""
        lo = np.array([self.resolve_center_x(cfg) - self.Lx / 2.0, -self.Ly / 2.0, 0.0])
        return lo, lo + np.array([self.Lx, self.Ly, self.Lz])

    def tag(self) -> str:
        return f"vis_{self.Lx:g}x{self.Ly:g}x{self.Lz:g}"


class Provenance(NamedTuple):
    uid: str
    seed: int
    scene: dict
    start_xy: tuple[float, float]
    goal_xy: tuple[float, float]
    theta: float
    world_to_canon: np.ndarray


# --------------------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------------------

def recover_provenance(scene_dir: Path, cfg: RealCfg) -> Provenance:
    """Re-derive the room->canonical transform for a RealObs capture.

    The capture pipeline never wrote it down, but `np.random.default_rng(seed)` is consumed
    only by `sample_start_goal` and the walkable mask is deterministic, so replaying both
    with the uid/seed parsed from the directory name reproduces the original sampling.
    """
    scene_dir = Path(scene_dir)
    uid, sep, seed_tag = scene_dir.name.rpartition("_S")
    if not sep or not uid:
        raise VisualSceneError(f"{scene_dir.name!r} is not a <uid>_S<seed> capture directory")
    if not seed_tag.isdigit():
        # "_SR" means the capture was generated with seed=None; the sampling that produced
        # it is gone and the furniture would land somewhere else entirely.
        raise VisualSceneError(
            f"{scene_dir.name!r} was generated with a random seed; provenance is unrecoverable"
        )
    seed = int(seed_tag)

    front_dir = Path(cfg.data_root) / "3D-FRONT"
    if not front_dir.is_dir():
        raise VisualSceneError(
            f"3D-FRONT dataset not found at {cfg.data_root} "
            f"(set RealCfg.data_root or pass --vis_data_root)"
        )
    if uid not in set(list_scene_uids(cfg.data_root)):
        raise VisualSceneError(f"scene uid {uid!r} is not in {front_dir}")

    scene = load_scene(uid, cfg.data_root)
    mask2d, x0, y0, vx = build_walkable_mask(scene, cfg.data_root, cfg)
    if not mask2d.any():
        raise VisualSceneError(f"{uid}: walkable mask is empty; capture cannot be replayed")
    sampled = sample_start_goal(mask2d, x0, y0, vx, cfg, np.random.default_rng(seed))
    if sampled is None:
        raise VisualSceneError(f"{uid}_S{seed}: start/goal sampling no longer reproduces")

    (sx, sy), (gx, gy) = sampled
    theta = float(np.arctan2(gy - sy, gx - sx))
    return Provenance(uid, seed, scene, (sx, sy), (gx, gy), theta, world_to_canon(sx, sy, theta))


def verify_alignment(prov: Provenance, scene_dir: Path, cfg: RealCfg) -> None:
    """Prove the recovered transform is the one the capture was built with.

    Re-voxelizes the training crop through the recovered transform and requires an exact
    match against the capture's own obs.npy. This is what catches a future change to
    walkable.py or RealCfg silently displacing every piece of furniture.
    """
    obs_path = Path(scene_dir) / "obs.npy"
    if not obs_path.exists():
        raise VisualSceneError(f"{obs_path} missing; cannot verify alignment")
    ref = np.load(obs_path).astype(bool)
    got = voxelize_scene(
        prov.scene, cfg.data_root, ORIGIN_W, cfg.Lx, cfg.Ly, cfg.Lz, cfg.voxel,
        mesh_transform=prov.world_to_canon,
    )
    if got.shape != ref.shape:
        raise VisualSceneError(f"voxel grid shape {got.shape} != stored {ref.shape}")
    n_bad = int((got != ref).sum())
    if n_bad:
        raise VisualSceneError(
            f"{prov.uid}_S{prov.seed}: replay mismatches obs.npy in {n_bad}/{ref.size} voxels; "
            f"the recovered transform is not the one this capture was built with"
        )


# --------------------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------------------

_TEX_MESH_CACHE: dict[str, trimesh.Trimesh | None] = {}


def _load_furniture_textured(jid: str, data_root) -> trimesh.Trimesh | None:
    """Load a 3D-FUTURE model keeping its UVs and material.

    Deliberately separate from `front_loader.load_furniture_mesh`, which passes
    `force="mesh"` and thereby drops the visuals. That loader and its module-global cache
    feed the voxel pipeline and must stay bit-identical. Same file though: `raw_model.obj`
    is what the scene transforms are defined against (see front_loader's module docstring).
    """
    if jid in _TEX_MESH_CACHE:
        return _TEX_MESH_CACHE[jid]
    path = Path(data_root) / "3D-FUTURE-model" / jid / "raw_model.obj"
    mesh = None
    if path.exists():
        loaded = trimesh.load(path, process=False)
        if isinstance(loaded, trimesh.Scene):
            loaded = loaded.dump(concatenate=True) if len(loaded.geometry) else None
        if isinstance(loaded, trimesh.Trimesh) and len(loaded.vertices):
            mesh = loaded
    _TEX_MESH_CACHE[jid] = mesh
    return mesh


def _furniture_verts_uv(base: trimesh.Trimesh, M_world_zup):
    """Pose a raw model in world Z-up, keeping UVs.

    MUST match `front_loader.apply_furniture_transform` — the voxel grid this bundle is
    aligned against was built with that exact arithmetic.
    """
    verts = np.asarray(base.vertices, dtype=np.float64)
    verts_h = np.concatenate([verts, np.ones((verts.shape[0], 1))], axis=1)
    verts_world = (np.asarray(M_world_zup) @ verts_h.T).T[:, :3]

    uv = getattr(base.visual, "uv", None)
    uv = None if uv is None else np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    if uv is not None and len(uv) != len(verts_world):
        uv = None  # per-corner or malformed UVs; fall back to a flat material
    return verts_world, uv, np.asarray(base.faces, dtype=np.int64)


def iter_arch_meshes(scene: dict) -> Iterator[tuple[str, str, np.ndarray, np.ndarray | None, np.ndarray]]:
    """Yield (type, material_uid, verts_zup, uv, faces) for architectural meshes.

    Generalizes `front_loader.iter_floor_meshes` (front_loader.py:150-185): all types
    instead of just Floor, and it carries `uv` and `material` through instead of dropping
    them. Room transforms are indexed only by mesh uids — the original also indexed
    furniture refs, which risks a uid collision assigning a wall the wrong transform.
    """
    mesh_uids = {m.get("uid") for m in scene.get("mesh", [])}
    room_T_by_uid: dict[str, np.ndarray] = {}
    for room in scene.get("scene", {}).get("room", []):
        M_room = compose_transform(room.get("pos", [0, 0, 0]),
                                   room.get("rot", [0, 0, 0, 1]),
                                   room.get("scale", [1, 1, 1]))
        for child in room.get("children", []):
            ref = child.get("ref")
            if ref in mesh_uids:
                M_child = compose_transform(child.get("pos", [0, 0, 0]),
                                            child.get("rot", [0, 0, 0, 1]),
                                            child.get("scale", [1, 1, 1]))
                room_T_by_uid[ref] = M_room @ M_child

    for m in scene.get("mesh", []):
        mtype = m.get("type", "")
        if mtype in ARCH_DROP_EXACT or any(s in mtype for s in ARCH_DROP_SUBSTRING):
            continue
        xyz = np.asarray(m.get("xyz", []), dtype=np.float64).reshape(-1, 3)
        faces_flat = np.asarray(m.get("faces", []), dtype=np.int64)
        if xyz.size == 0 or faces_flat.size == 0:
            continue

        uv = m.get("uv")
        uv_arr = np.asarray(uv, dtype=np.float64).reshape(-1, 2) if uv else None
        if uv_arr is not None and len(uv_arr) != len(xyz):
            uv_arr = None

        M = room_T_by_uid.get(m.get("uid"), np.eye(4))
        verts_h = np.concatenate([xyz, np.ones((xyz.shape[0], 1))], axis=1)
        verts_zup = (YUP_TO_ZUP @ M @ verts_h.T).T[:, :3]
        yield mtype, m.get("material", ""), verts_zup, uv_arr, faces_flat.reshape(-1, 3)


def _clip_halfspace(verts, uv, faces, axis: int, bound: float, keep_less: bool):
    """Sutherland-Hodgman clip of a triangle soup against one axis-aligned half-space.

    UV is affine over a triangle, so interpolating it with the same parameter as the
    position is exact — the cut edge gets the right texture with no skew.
    """
    out_v: list[np.ndarray] = []
    out_uv: list[np.ndarray] = []
    out_f: list[tuple[int, int, int]] = []
    has_uv = uv is not None

    def inside(p):
        return p[axis] <= bound if keep_less else p[axis] >= bound

    for tri in faces:
        poly = [verts[i] for i in tri]
        poly_uv = [uv[i] for i in tri] if has_uv else [None] * 3
        clipped_v: list[np.ndarray] = []
        clipped_uv: list[np.ndarray] = []
        n = len(poly)
        for i in range(n):
            a, b = poly[i], poly[(i + 1) % n]
            ua, ub = poly_uv[i], poly_uv[(i + 1) % n]
            a_in, b_in = inside(a), inside(b)
            if a_in:
                clipped_v.append(a)
                clipped_uv.append(ua)
            if a_in != b_in:
                denom = b[axis] - a[axis]
                if abs(denom) < 1e-12:
                    continue
                t = (bound - a[axis]) / denom
                clipped_v.append(a + t * (b - a))
                clipped_uv.append(ua + t * (ub - ua) if has_uv else None)
        if len(clipped_v) < 3:
            continue
        base = len(out_v)
        out_v.extend(clipped_v)
        out_uv.extend(clipped_uv)
        for k in range(1, len(clipped_v) - 1):  # fan-triangulate the clipped polygon
            out_f.append((base, base + k, base + k + 1))

    if not out_f:
        return None
    return (np.asarray(out_v, dtype=np.float64),
            np.asarray(out_uv, dtype=np.float64) if has_uv else None,
            np.asarray(out_f, dtype=np.int64))


def _clip_to_box(verts, uv, faces, lo, hi):
    """Clip a triangle soup to the rendered box on all six sides.

    Floors and walls are room- or apartment-sized single meshes, so without this the
    rendered extent is whatever 3D-FRONT happened to model and the --vis_l* dimensions
    would have no visible effect on anything but furniture.
    """
    part = (verts, uv, faces)
    for axis in range(3):
        part = _clip_halfspace(*part, axis=axis, bound=hi[axis], keep_less=True)
        if part is None:
            return None
        part = _clip_halfspace(*part, axis=axis, bound=lo[axis], keep_less=False)
        if part is None:
            return None
    return part


def _write_obj(path: Path, verts, uv, faces, flip_v: bool) -> None:
    """Write an OBJ with per-vertex UVs (so v and vt share one index space)."""
    lines = [f"# baked by {__name__} (grid-local coords, metres)"]
    lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts]
    if uv is not None:
        vv = (1.0 - uv[:, 1]) if flip_v else uv[:, 1]
        lines += [f"vt {u:.6f} {v:.6f}" for u, v in zip(uv[:, 0], vv)]
        lines += [f"f {a+1}/{a+1} {b+1}/{b+1} {c+1}/{c+1}" for a, b, c in faces]
    else:
        lines += [f"f {a+1} {b+1} {c+1}" for a, b, c in faces]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------------------
# Bundle build
# --------------------------------------------------------------------------------------

def _aabb_hits(verts: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> bool:
    """Same AABB-disjoint rejection the voxelizer uses (voxelize.py:53-56)."""
    return not ((verts.max(axis=0) < lo).any() or (verts.min(axis=0) > hi).any())


def _texture_png(kind: str, jid: str, data_root) -> Path | None:
    """Resolve a texture PNG. `kind` is '3D-FUTURE-model' or '3D-FRONT-texture'."""
    if not jid:
        return None
    path = Path(data_root) / kind / jid / "texture.png"
    return path if path.exists() else None


def _emit_mesh_geom(assets: list[str], geoms: list[str], name: str, obj_path: Path, mat: str) -> None:
    """One MJCF mesh asset + the geom that draws it.

    contype/conaffinity=0 makes these strictly visual: with collisions disabled MuJoCo skips
    convex-hull construction, which qhull cannot do anyway for the perfectly planar wall and
    floor quads, and inertia="shell" avoids the zero-volume error those same quads trigger.
    """
    assets.append(f'<mesh name="vg_{name}" file="{obj_path}" inertia="shell"/>')
    geoms.append(f'<geom type="mesh" mesh="vg_{name}" material="{mat}" '
                 f'contype="0" conaffinity="0" group="0"/>')


def _emit_material(assets: list[str], name: str, tex: Path | None, rgba) -> None:
    """One MJCF material, textured when a PNG resolved, else flat diffuse color."""
    if tex is not None:
        assets.append(f'<texture name="t_{name}" type="2d" file="{tex}"/>')
        # texuniform=false + texrepeat 1 1: pass the mesh UVs through unscaled. 3D-FRONT
        # arch UVs run well outside [0,1] and rely on wrapping to tile.
        assets.append(
            f'<material name="{name}" texture="t_{name}" texuniform="false" texrepeat="1 1" '
            f'specular="0.15" shininess="0.2" reflectance="0.0"/>'
        )
    else:
        r, g, b, a = rgba
        assets.append(
            f'<material name="{name}" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}" '
            f'specular="0.15" shininess="0.2" reflectance="0.0"/>'
        )


def build_visual_bundle(scene_dir, viscfg: VisCfg | None = None, cfg: RealCfg | None = None,
                        verify: bool = True) -> Path:
    """Bake the realistic 3D-FRONT geometry for one capture into a MuJoCo asset bundle."""
    viscfg = viscfg or VisCfg()
    cfg = cfg or RealCfg()
    scene_dir = Path(scene_dir).resolve()

    prov = recover_provenance(scene_dir, cfg)
    if verify:
        verify_alignment(prov, scene_dir, cfg)

    out_dir = scene_dir / viscfg.tag()
    mesh_dir = out_dir / "mesh"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    for stale in mesh_dir.glob("*.obj"):
        stale.unlink()

    lo, hi = viscfg.box(cfg)
    assets: list[str] = []
    geoms: list[str] = []
    seen_materials: set[str] = set()
    n_furniture = 0
    # Grows to cover every furniture instance actually rendered; the floor and walls are
    # clipped to this rather than to the box, so nothing ends up hovering over the void.
    span_lo, span_hi = lo.copy(), hi.copy()

    # ---- furniture: whole instances, un-clipped -------------------------------------
    # Clipping would open the shells (you would see inside a sofa) and trimesh does not
    # carry UVs through a plane slice; a wardrobe poking above the wall line is cheaper.
    for inst in iter_furniture_instances(prov.scene, cfg.data_root):
        base = _load_furniture_textured(inst.jid, cfg.data_root)
        if base is None:
            continue
        try:
            verts, uv, faces = _furniture_verts_uv(base, inst.M_world_zup)
            verts = trimesh.transform_points(verts, prov.world_to_canon)
            if not _aabb_hits(verts, lo, hi) or len(verts) < 4:
                continue

            tex = _texture_png("3D-FUTURE-model", inst.jid, cfg.data_root)
            if uv is None:
                tex = None  # no UVs to sample it with
            mat = f"vm_f_{inst.jid.replace('-', '')[:12]}"
            if mat not in seen_materials:
                _emit_material(assets, mat, tex, (0.60, 0.60, 0.62, 1.0))
                seen_materials.add(mat)

            name = f"f_{n_furniture:03d}"
            _write_obj(mesh_dir / f"{name}.obj", verts - ORIGIN_W, uv, faces, viscfg.flip_v)
            _emit_mesh_geom(assets, geoms, name, mesh_dir / f"{name}.obj", mat)
            span_lo = np.minimum(span_lo, verts.min(axis=0))
            span_hi = np.maximum(span_hi, verts.max(axis=0))
            n_furniture += 1
        except Exception as exc:  # one bad model must not lose the whole scene
            _log.warning("visual bundle: skipping furniture jid=%s: %s", inst.jid, exc)

    # ---- architecture: merged per material, clipped to the furniture span --------------
    # Clipped in xy to the box *expanded over the rendered furniture* (plus a margin), not
    # to the box itself: furniture is kept whole, so a desk straddling the box edge extends
    # past it, and clipping the floor at the box would leave that desk standing on nothing.
    # Height still comes from the box, so walls stay cut at Lz for the camera.
    arch_lo = np.array([span_lo[0] - ARCH_MARGIN, span_lo[1] - ARCH_MARGIN, lo[2]]) - 1e-4
    arch_hi = np.array([span_hi[0] + ARCH_MARGIN, span_hi[1] + ARCH_MARGIN, hi[2]]) + \
        np.array([0.0, 0.0, 1e-4])

    materials = {m["uid"]: m for m in prov.scene.get("material", [])}
    groups: dict[str, list[tuple[np.ndarray, np.ndarray | None, np.ndarray]]] = {}
    for mtype, mat_uid, verts_zup, uv, faces in iter_arch_meshes(prov.scene):
        verts = trimesh.transform_points(verts_zup, prov.world_to_canon)
        if not _aabb_hits(verts, arch_lo, arch_hi):
            continue
        if mtype == "Floor":
            verts = verts.copy()
            verts[:, 2] += viscfg.floor_z_lift  # 3D-FRONT floors are coplanar with z=0
        clipped = _clip_to_box(verts, uv, faces, arch_lo, arch_hi)
        if clipped is None:
            continue
        groups.setdefault(mat_uid, []).append(clipped)

    # MuJoCo rejects a mesh asset with fewer than 4 vertices, which a material clipped down
    # to a sliver at the box edge can easily produce.
    groups = {k: v for k, v in groups.items() if sum(len(p[0]) for p in v) >= 4}

    for i, (mat_uid, parts) in enumerate(sorted(groups.items())):
        # One geom per material: MuJoCo binds a single material per geom anyway, and this
        # collapses the few hundred arch meshes down to a couple of dozen geoms.
        offset = 0
        vs, us, fs = [], [], []
        any_uv = all(p[1] is not None for p in parts)
        for verts, uv, faces in parts:
            vs.append(verts)
            if any_uv:
                us.append(uv)
            fs.append(faces + offset)
            offset += len(verts)
        verts = np.concatenate(vs)
        uv = np.concatenate(us) if any_uv else None
        faces = np.concatenate(fs)

        ment = materials.get(mat_uid, {})
        tex = _texture_png("3D-FRONT-texture", ment.get("jid", ""), cfg.data_root) \
            if (viscfg.arch_textures and uv is not None) else None
        color = ment.get("color") or [200, 200, 200, 255]
        rgba = tuple(float(c) / 255.0 for c in color[:4])

        name = f"a_{i:03d}"
        mat = f"vm_{name}"
        _emit_material(assets, mat, tex, rgba)
        _write_obj(mesh_dir / f"{name}.obj", verts - ORIGIN_W, uv, faces, viscfg.flip_v)
        _emit_mesh_geom(assets, geoms, name, mesh_dir / f"{name}.obj", mat)

    if not geoms:
        raise VisualSceneError(
            f"{scene_dir.name}: no geometry falls inside the "
            f"{viscfg.Lx}x{viscfg.Ly}x{viscfg.Lz} box"
        )

    fragment = "<visbundle>\n  <asset>\n    {}\n  </asset>\n  <geoms>\n    {}\n  </geoms>\n</visbundle>\n"
    (out_dir / "scene_vis.xml").write_text(
        fragment.format("\n    ".join(assets), "\n    ".join(geoms)), encoding="utf-8"
    )
    (out_dir / "manifest.json").write_text(json.dumps({
        "schema_version": VIS_SCHEMA_VERSION,
        "uid": prov.uid,
        "seed": prov.seed,
        "viscfg": asdict(viscfg),
        # center_x is usually None (derived); record what it actually resolved to.
        "center_x_resolved": viscfg.resolve_center_x(cfg),
        "data_root": str(cfg.data_root),
        "realcfg": {"voxel": cfg.voxel, "walk_erode_r": cfg.walk_erode_r,
                    "footprint_z_max": cfg.footprint_z_max, "goal_radius": cfg.goal_radius,
                    "max_start_retries": cfg.max_start_retries,
                    "max_goal_retries": cfg.max_goal_retries},
        "provenance": {"start": list(prov.start_xy), "goal": list(prov.goal_xy),
                       "theta": prov.theta},
        "obs_npy_sha1": _sha1(scene_dir / "obs.npy"),
        "alignment_verified": bool(verify),
        "n_furniture": n_furniture,
        "n_arch_geoms": len(groups),
        # What the floor/walls were actually clipped to (box grown over the furniture).
        "arch_span": [arch_lo.tolist(), arch_hi.tolist()],
    }, indent=2), encoding="utf-8")
    _log.info("visual bundle: %s (%d furniture, %d arch geoms)", out_dir, n_furniture, len(groups))
    return out_dir


def _sha1(path: Path) -> str | None:
    if not Path(path).exists():
        return None
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def _manifest_key(viscfg: VisCfg, cfg: RealCfg, scene_dir: Path) -> dict:
    return {
        "schema_version": VIS_SCHEMA_VERSION,
        "viscfg": asdict(viscfg),
        "data_root": str(cfg.data_root),
        "realcfg": {"voxel": cfg.voxel, "walk_erode_r": cfg.walk_erode_r,
                    "footprint_z_max": cfg.footprint_z_max, "goal_radius": cfg.goal_radius,
                    "max_start_retries": cfg.max_start_retries,
                    "max_goal_retries": cfg.max_goal_retries},
        "obs_npy_sha1": _sha1(scene_dir / "obs.npy"),
    }


def ensure_visual_bundle(obs_path, viscfg: VisCfg | None = None, cfg: RealCfg | None = None,
                         rebuild: bool = False, strict: bool = False) -> Path | None:
    """Return a ready bundle for `obs_path`, building or rebuilding it as needed.

    Returns None (after logging why) when the scene cannot produce one, so playback falls
    back to the voxel mesh rather than dying over a cosmetic feature. `strict=True` re-raises.
    """
    viscfg = viscfg or VisCfg()
    cfg = cfg or RealCfg()
    try:
        scene_dir = Path(obs_path).resolve()
        if not scene_dir.is_dir():
            raise VisualSceneError(f"{obs_path} is not a directory")
        if scene_dir.parent.name != "RealObs":
            raise VisualSceneError(
                f"{scene_dir.name} is not a RealObs capture; realistic geometry only exists "
                f"for scenes extracted from 3D-FRONT"
            )

        out_dir = scene_dir / viscfg.tag()
        manifest = out_dir / "manifest.json"
        if not rebuild and manifest.exists():
            try:
                have = json.loads(manifest.read_text())
                want = _manifest_key(viscfg, cfg, scene_dir)
                if all(have.get(k) == v for k, v in want.items()) and \
                        (out_dir / "scene_vis.xml").exists():
                    return out_dir
            except (json.JSONDecodeError, OSError):
                pass  # unreadable cache -> rebuild
        return build_visual_bundle(scene_dir, viscfg, cfg)
    except VisualSceneError as exc:
        if strict:
            raise
        print(f"[visual_scene] falling back to voxel mesh: {exc}")
        return None


def bundle_from_cli(obs_path, enabled: bool, lx: float, ly: float, lz: float,
                    data_root: str | None = None, arch_textures: bool = True,
                    flip_v: bool = False, rebuild: bool = False, strict: bool = False,
                    log_prefix: str = "[play]") -> Path | None:
    """Shared --realistic_mesh handling for the eval entry points.

    Returns None when the flag is off or the scene cannot produce a bundle, in which case
    the caller renders the usual voxel shell."""
    if not enabled:
        return None
    cfg = RealCfg()
    if data_root:
        cfg.data_root = Path(data_root)
    bundle = ensure_visual_bundle(
        obs_path,
        VisCfg(Lx=lx, Ly=ly, Lz=lz, arch_textures=arch_textures, flip_v=flip_v),
        cfg, rebuild=rebuild, strict=strict,
    )
    if bundle is not None:
        print(f"{log_prefix} realistic mesh: {bundle}")
        # Only 3D-FUTURE furniture is voxelized into the fields. Everything architectural —
        # walls, doors, and built-in fixtures such as counters (CustomizedPersonalizedModel)
        # or door leaves (Front/Back) — is drawn but invisible to the policy and to scoring.
        print(f"{log_prefix} NOTE: only furniture is encoded in sdf/gf/bf. Walls, doors and "
              f"built-in fixtures are rendered but are NOT obstacles — the robot will walk "
              f"through them.")
    return bundle


def _main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--scene_dir", required=True, help="data/assets/RealObs/<uid>_S<seed>")
    p.add_argument("--Lx", type=float, default=VisCfg.Lx)
    p.add_argument("--Ly", type=float, default=VisCfg.Ly)
    p.add_argument("--Lz", type=float, default=VisCfg.Lz)
    p.add_argument("--data_root", default=None)
    p.add_argument("--no_arch_textures", action="store_true")
    p.add_argument("--no_flip_v", action="store_true")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--no_verify", action="store_true",
                   help="skip the obs.npy alignment replay (faster, unproven)")
    args = p.parse_args()

    cfg = RealCfg()
    if args.data_root:
        cfg.data_root = Path(args.data_root)
    viscfg = VisCfg(Lx=args.Lx, Ly=args.Ly, Lz=args.Lz,
                    arch_textures=not args.no_arch_textures, flip_v=not args.no_flip_v)
    out = build_visual_bundle(args.scene_dir, viscfg, cfg, verify=not args.no_verify)
    print(out)


if __name__ == "__main__":
    _main()
