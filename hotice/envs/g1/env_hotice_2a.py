# Copyright 2025 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Two-agent HOTICE: lower body (legs) and upper body (arms) use separate actor/critic networks.

Both actors share the same actor observation; both critics share the same privileged
observation. Termination is shared. The environment emits a length-2 reward vector
[lower, upper]: SHARED reward terms go to both agents, LOWER-only and UPPER-only terms
go to the corresponding agent. Whole-joint regularizers (joint_torque, joint_limits,
smoothness_joint, smoothness, smoothness_action) are split per joint-group so each agent
only pays for the joints / action dims it controls.

`G1Hotice2AEnv`  — deployable actor obs (239-dim noisy `state`); base of the student env.
`G1HoticeTeacher`  — the teacher: privileged actor obs (302-dim `priv[:-31]` slice).

The teacher's actor receives the same noiseless signals as the critic minus the 31
domain-randomization dims (rfi_lim_scale(29), kp_scale(1), kd_scale(1)). Domain
randomization stays on: the teacher is privileged in what it observes, not in the dynamics,
so its DAgger labels are valid on the states the student visits.

Action ordering: HOTICE_ACTION_JOINT_NAMES is legs (0-11) then arms (12-19). The two policies
output a_lower (12 leg joints) and a_upper (8 arm joints); training concatenates
[a_lower, a_upper] -> 20-dim action.
"""

import jax
import jax.numpy as jp
from mujoco import mjx

import hotice
from hotice.envs.g1 import constants as consts
from hotice.envs.g1.env_hotice import (
    G1HoticeEnv,
    g1_hotice_task_config,
    NUM_ROBOT_JOINTS,
)

# Trailing block of privileged_state stripped to form the teacher's actor state
# (tail order in env_hotice.py _get_obs: ..., rfi_lim_scale(29), kp_scale(1), kd_scale(1)).
_DR_TAIL_DIMS = 29 + 1 + 1

# Regularizers that act on all joints / all action dims and must be split per joint-group.
_SPLIT_REGULARIZERS = ("joint_torque", "joint_limits", "smoothness_joint", "smoothness_action")

# Reward grouping (excluding the split regularizers, which are classified by their _lower/_upper suffix).
# SHARED terms go to BOTH agents; LOWER/UPPER terms go to the corresponding agent only.
_SHARED_KEYS = frozenset({
    "lift_carry", "box_upright_carry", "boxdf", "boxgf",
    # hands/shoulders are articulated by the arms (upper) but their world position also
    # depends on torso/pelvis pose driven by the legs (lower) -> obstacle terms are shared.
    "handsgf", "handsdf", "shldsdf",
})
_UPPER_KEYS = frozenset({
    "reach_carry", "hand_contact_carry", "grasp_symmetry_carry",
    "palm_orient_carry", "hands_level_carry",
})
_LOWER_KEYS = frozenset({
    "foot_contact_trav", "foot_slip_trav",
    "straight_knee_trav", "foot_balance_trav",
    "body_rotation", "foot_clearance", "feet_rotation",
    "hip_yaw_lim", "feet_apart",
    "feetgf", "feetdf", "kneesdf",
    # the head is moved by the torso/pelvis pose (waist is fixed), not by the arms -> lower-only.
    "headgf", "headdf",
    # root / locomotion (assigned to the lower agent per design decision)
    "tracking_root_field", "tracking_orientation", "body_motion",
    "forward_progress",
})


def _split_reward_scales(scales):
    """Return a new scales ConfigDict with the whole-joint regularizers replaced by per-group
    (_lower / _upper) variants carrying the same scale value."""
    new = scales.copy_and_resolve_references()
    for key in _SPLIT_REGULARIZERS:
        val = float(new[key])
        del new[key]
        new[f"{key}_lower"] = val
        new[f"{key}_upper"] = val
    return new


def g1_hotice_2a_task_config():
    cfg = g1_hotice_task_config()
    cfg.env_config.reward_config.scales = _split_reward_scales(cfg.env_config.reward_config.scales)
    cfg.env_config.num_act_lower = 12  # legs
    cfg.env_config.num_act_upper = 8   # arms
    return cfg


def g1_hotice_teacher_task_config():
    cfg = g1_hotice_2a_task_config()
    cfg.env_config.num_obs = cfg.env_config.num_pri - _DR_TAIL_DIMS  # 302
    # Domain randomization stays on: the teacher is privileged in its observation only and
    # shares the student's dynamics, so its DAgger labels are valid on student states.
    return cfg


hotice.registry.register("G1HoticeTeacher", "config")(g1_hotice_teacher_task_config())


class G1Hotice2AEnv(G1HoticeEnv):
    """G1HoticeEnv with the action+reward split into a lower (legs) and upper (arms) agent."""

    def _post_init_hotice(self) -> None:
        super()._post_init_hotice()

        # Identify arm action dims by joint name; confirm legs precede arms contiguously.
        arm_dims = [i for i, n in enumerate(consts.HOTICE_ACTION_JOINT_NAMES)
                    if ("shoulder" in n) or ("elbow" in n)]
        leg_dims = [i for i, n in enumerate(consts.HOTICE_ACTION_JOINT_NAMES)
                    if i not in arm_dims]
        n_lower = len(leg_dims)
        n_upper = len(arm_dims)
        assert leg_dims == list(range(n_lower)), "legs must be the first action dims"
        assert arm_dims == list(range(n_lower, n_lower + n_upper)), "arms must follow legs contiguously"
        self._n_lower = n_lower            # 12
        self._n_upper = n_upper            # 8
        self._leg_slice = slice(0, n_lower)
        self._arm_slice = slice(n_lower, n_lower + n_upper)

        # Actuator ids per group (subset of action_joint_ids; index 29-long joint arrays).
        self._leg_act_ids = self.action_joint_ids[self._leg_slice]
        self._arm_act_ids = self.action_joint_ids[self._arm_slice]

        # Build per-agent reward-key sets from the actual config scale keys; assert full coverage.
        lower, upper = set(), set()
        for k in self._config.reward_config.scales.keys():
            if k.endswith("_lower"):
                lower.add(k)
            elif k.endswith("_upper"):
                upper.add(k)
            elif k in _SHARED_KEYS:
                lower.add(k); upper.add(k)
            elif k in _LOWER_KEYS:
                lower.add(k)
            elif k in _UPPER_KEYS:
                upper.add(k)
            else:
                raise ValueError(f"[G1Hotice2AEnv] reward key '{k}' is not classified upper/lower/shared")
        self._lower_reward_keys = frozenset(lower)
        self._upper_reward_keys = frozenset(upper)

    @property
    def action_size_lower(self) -> int:
        return self._n_lower

    @property
    def action_size_upper(self) -> int:
        return self._n_upper

    def _split_regularizers(self, data: mjx.Data, action: jax.Array, info: dict) -> dict:
        leg, arm = self._leg_act_ids, self._arm_act_ids

        # joint_torque: sum of squared actuator torque, per group
        tau = data.actuator_force
        jt_lower = jp.sum(jp.square(tau[leg]))
        jt_upper = jp.sum(jp.square(tau[arm]))

        # joint_limits: soft-limit violation, per group
        qpos = data.qpos[7:7 + NUM_ROBOT_JOINTS]
        def _limit(ids):
            q = qpos[ids]
            v = -jp.clip(q - self._soft_lowers[ids], None, 0.0) + jp.clip(q - self._soft_uppers[ids], 0.0, None)
            return jp.sum(v)
        jl_lower = _limit(leg)
        jl_upper = _limit(arm)

        # smoothness_joint: 0.01*vel^2 + acc^2, per group
        qvel = data.qvel[6:6 + NUM_ROBOT_JOINTS]
        last_qvel = info["last_joint_vel"]
        def _smj(ids):
            v = qvel[ids]
            acc = (last_qvel[ids] - v) / self.dt
            return jp.sum(0.01 * jp.square(v) + jp.square(acc))
        smj_lower = _smj(leg)
        smj_upper = _smj(arm)

        # smoothness_action: sum(sq(1st diff) + sq(2nd diff)), per action-dim group
        act, la, lla = action, info["last_act"], info["last_last_act"]
        def _sma(sl):
            return jp.sum(jp.square(act[sl] - la[sl]) + jp.square(act[sl] - 2 * la[sl] + lla[sl]))
        sma_lower = _sma(self._leg_slice)
        sma_upper = _sma(self._arm_slice)

        return {
            "joint_torque_lower": jt_lower, "joint_torque_upper": jt_upper,
            "joint_limits_lower": jl_lower, "joint_limits_upper": jl_upper,
            "smoothness_joint_lower": smj_lower, "smoothness_joint_upper": smj_upper,
            "smoothness_action_lower": sma_lower, "smoothness_action_upper": sma_upper,
        }

    def _get_reward(self, data, action, info, done, feet_contact):
        rewards = super()._get_reward(data, action, info, done, feet_contact)
        for key in _SPLIT_REGULARIZERS:
            del rewards[key]
        rewards.update(self._split_regularizers(data, action, info))
        return rewards

    def _agent_rewards(self, rewards: dict):
        """Return the (lower, upper) scalar rewards. SHARED terms count toward both;
        each is scaled by dt and clipped exactly like the single-agent reward."""
        lower_raw = sum(v for k, v in rewards.items() if k in self._lower_reward_keys) * self.dt
        upper_raw = sum(v for k, v in rewards.items() if k in self._upper_reward_keys) * self.dt
        lower = jp.clip(lower_raw, 0.0, 10000.0)
        upper = jp.clip(upper_raw, 0.0, 10000.0)
        return lower, upper

    def _extra_reward_info(self):
        # Per-agent rewards carried in info (read by the trainer via extra_fields).
        return {"reward_lower": jp.zeros(()), "reward_upper": jp.zeros(())}

    def _record_agent_rewards(self, info: dict, rewards: dict) -> None:
        lower, upper = self._agent_rewards(rewards)
        info["reward_lower"] = lower
        info["reward_upper"] = upper

    def _assemble_reward(self, rewards: dict) -> jax.Array:
        # Scalar reward for brax wrappers/metrics; per-agent split lives in info.
        lower, upper = self._agent_rewards(rewards)
        return lower + upper


@hotice.registry.register("G1HoticeTeacher", "train_env_class")
class G1HoticeTeacherEnv(G1Hotice2AEnv):
    """The teacher: two-agent HOTICE with the privileged actor observation."""

    def _get_obs(self, data, info, feet_contact):
        obs = super()._get_obs(data, info, feet_contact)
        priv = obs["privileged_state"]
        return {"state": priv[:-_DR_TAIL_DIMS], "privileged_state": priv}
