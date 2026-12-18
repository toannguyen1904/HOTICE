"""Shared helpers for the CPU (NumPy / MuJoCo) inference environments.

Used by play_hotice.py, which mirrors the observation construction of the JAX training
environments for ONNX policy playback and evaluation.
"""
import hashlib
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from hotice.envs.g1 import constants as consts

EPS = 1e-6


def base2navi_transform(base2world: np.ndarray) -> np.ndarray:
    # Builds a navigation frame rotation matrix from the robot's base frame.
    # The nav frame has x forward (projected onto ground), z up, y = z×x.
    x_proj = base2world[:, 0]
    x_proj /= np.linalg.norm(x_proj)
    z_axis = np.array([0.0, 0.0, 1.0])
    y_axis = np.cross(z_axis, x_proj)
    y_axis /= np.linalg.norm(y_axis)
    x_axis = np.cross(y_axis, z_axis)
    return np.column_stack((x_axis, y_axis, z_axis))

def world_to_navi_vel(navi2world_pose: np.ndarray, vel: np.ndarray) -> np.ndarray:
    # Transforms velocity vectors from world frame to navigation frame.
    world2navi = np.linalg.inv(navi2world_pose)
    R = world2navi[:3, :3]
    return (R @ vel.T).T

def quat_conj(q):
    # Returns the conjugate (inverse rotation) of a quaternion wxyz.
    # q: (..., 4)  wxyz
    return np.stack([q[..., 0], -q[..., 1], -q[..., 2], -q[..., 3]], axis=-1)

def quat_mul(q1, q2):
    # Hamilton product of two quaternions wxyz.
    # q1, q2: (..., 4)  wxyz
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], axis=-1)

def axis_angle_to_quat(axis, angle):
    # wxyz quaternion for a rotation of `angle` rad about the unit vector `axis`.
    s, c = np.sin(angle * 0.5), np.cos(angle * 0.5)
    return np.array([c, axis[0] * s, axis[1] * s, axis[2] * s])

def quat_rotate(q, v):
    # Rotates vector v by quaternion q using the sandwich product q*v*q^-1.
    # q: (..., 4)  wxyz
    # v: (..., 3)
    zeros = np.zeros_like(v[..., :1])
    q_v = np.concatenate([zeros, v], axis=-1)
    return quat_mul(quat_mul(q, q_v), quat_conj(q))[..., 1:]

def delay_body_pos(p_gt, q_gt, p_odom, q_odom, body_pos):
    # Simulates odometry delay: transforms body positions from ground-truth pose to a delayed odometry pose.
    body_pos_local = quat_rotate(quat_conj(q_gt), body_pos - p_gt)
    return (p_odom + quat_rotate(q_odom, body_pos_local)).reshape(-1,3)

def normalize(q):
    # Normalizes a quaternion to unit length.
    return q / np.linalg.norm(q, axis=-1, keepdims=True)

def noisy_rootpose(qpos_root):
    # Adds small random position offset and yaw perturbation to simulate imperfect localization.
    dxyz = (np.random.rand(3) * 2 - 1) * 0.05  # (3,)

    angle = (np.random.rand() * 2 - 1) * np.deg2rad(10.0)  
    half = angle / 2.0

    q_dr = np.array([np.cos(half), 0.0, 0.0, np.sin(half)])  # wxyz

    q_gt = qpos_root[3:7]  # wxyz
    q_new = normalize(quat_mul(q_dr, q_gt))

    return np.concatenate([qpos_root[:3] + dxyz, q_new])  # (7,)



def get_collision_info(
    contact: Any, geom1: int, geom2: int
) -> tuple[np.ndarray, np.ndarray]:
    """Get the distance and normal of the collision between two geoms."""
    mask = (np.array([geom1, geom2]) == contact.geom).all(axis=1)
    mask |= (np.array([geom2, geom1]) == contact.geom).all(axis=1)
    idx = np.where(mask, contact.dist, 1e4).argmin()
    dist = contact.dist[idx] * mask[idx]
    normal = (dist < 0) * contact.frame[idx, :3]
    return dist, normal


def geoms_colliding(state: mujoco.MjData, geom1: int, geom2: int):
    """Return True if the two geoms are colliding."""
    if len(state.contact) == 0:
        return 0
    return get_collision_info(state.contact, geom1, geom2)[0] < 0

def set_scene_for_xml(xml_path, scene_path, vis_bundle=None):
    """Point the scene XML's `scene_mesh` asset at `<scene_path>/obs.obj`.

    Writes a patched copy next to `xml_path` (suffix `_tmp`) and returns its path.

    vis_bundle: optional realistic-geometry bundle built by
    realistic_obstacle_generation.visual_scene (RealObs scenes only). When given, the voxel
    mesh is replaced by the bundle's textured 3D-FRONT meshes. This is visual only: the
    injected geoms keep the obstacle body's contype, so they collide with nothing.
    """
    xml_path = Path(xml_path)
    xml_dir = xml_path.resolve().parent
    root = ET.fromstring(xml_path.read_text(encoding="utf-8"))

    scene_mesh = next((m for m in root.iter("mesh") if m.get("name") == "scene_mesh"), None)
    if scene_mesh is None:
        raise RuntimeError('Cannot find <mesh name="scene_mesh" ...> in the XML.')

    obs_obj = Path(scene_path).resolve() / "obs.obj"
    if not obs_obj.exists():
        raise FileNotFoundError(f"Obstacle mesh not found: {obs_obj}")
    scene_mesh.set("file", Path(os.path.relpath(obs_obj, xml_dir)).as_posix())

    suffix = ""
    if vis_bundle is not None:
        suffix = "_vis" + hashlib.sha1(str(vis_bundle).encode()).hexdigest()[:8]
        _inject_visual_bundle(root, scene_mesh, Path(vis_bundle))

    tmp_xml_path = xml_dir / (xml_path.stem + "_tmp" + suffix + ".xml")
    # Write atomically, in case two envs in one process patch the same file.
    staging = tmp_xml_path.with_suffix(".xml.staging")
    staging.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
    os.replace(staging, tmp_xml_path)
    return str(tmp_xml_path)


def _inject_visual_bundle(root, scene_mesh, vis_bundle: Path) -> None:
    """Swap the voxel-shell mesh for a realistic-geometry bundle, in place.

    The bundle's geoms go under the existing <body name="scene" pos="-0.5 -1.0 0"> and its
    meshes are baked grid-local, so they land exactly where obs.obj did — same frame the
    sdf/gf/bf grids are sampled in.
    """
    fragment = Path(vis_bundle) / "scene_vis.xml"
    if not fragment.exists():
        raise FileNotFoundError(f"Visual bundle fragment not found: {fragment}")
    bundle = ET.fromstring(fragment.read_text(encoding="utf-8"))

    asset = root.find("asset")
    body = root.find('.//body[@name="scene"]')
    if asset is None or body is None:
        raise RuntimeError('Scene XML has no <asset> or <body name="scene"> to patch.')

    # Drop the voxel shell entirely: keeping it would double-draw the obstacles and cost a
    # convex hull over ~20k triangles at compile time.
    asset.remove(scene_mesh)
    for geom in list(body.findall("geom")):
        body.remove(geom)

    asset.extend(list(bundle.find("asset")))
    body.extend(list(bundle.find("geoms")))

class BaseEnv:
    def __init__(self, task_type, config=None):
        xml_path = consts.task_to_xml(task_type)
        tmp_xml = set_scene_for_xml(xml_path, config.pf_config.path,
                                    vis_bundle=getattr(config.pf_config, "vis_bundle", None))
        self.mj_model = mujoco.MjModel.from_xml_path(tmp_xml)
        self.mj_data = mujoco.MjData(self.mj_model)

    def get_sensor_data(self, sensor_name: str) -> np.ndarray:
        """Gets sensor data given sensor name."""
        sensor_id = self.mj_model.sensor(sensor_name).id
        sensor_adr = self.mj_model.sensor_adr[sensor_id]
        sensor_dim = self.mj_model.sensor_dim[sensor_id]
        return self.mj_data.sensordata[sensor_adr : sensor_adr + sensor_dim]

    # Sensor readings.
    def get_gravity(self, frame: str) -> np.ndarray:
        """Return the gravity vector in the world frame."""
        return self.get_sensor_data(f"{consts.GRAVITY_SENSOR}_{frame}")

    def get_global_linvel(self, frame: str) -> np.ndarray:
        """Return the linear velocity of the robot in the world frame."""
        return self.get_sensor_data(f"{consts.GLOBAL_LINVEL_SENSOR}_{frame}")

    def get_global_angvel(self, frame: str) -> np.ndarray:
        """Return the angular velocity of the robot in the world frame."""
        return self.get_sensor_data(f"{consts.GLOBAL_ANGVEL_SENSOR}_{frame}")

    def get_local_linvel(self, frame: str) -> np.ndarray:
        """Return the linear velocity of the robot in the local frame."""
        return self.get_sensor_data(f"{consts.LOCAL_LINVEL_SENSOR}_{frame}")

    def get_accelerometer(self, frame: str) -> np.ndarray:
        """Return the accelerometer readings in the local frame."""
        return self.get_sensor_data(f"{consts.ACCELEROMETER_SENSOR}_{frame}")

    def get_gyro(self, frame: str) -> np.ndarray:
        """Return the gyroscope readings in the local frame."""
        return self.get_sensor_data(f"{consts.GYRO_SENSOR}_{frame}")


@dataclass
class State:
    info: dict
    obs: dict
