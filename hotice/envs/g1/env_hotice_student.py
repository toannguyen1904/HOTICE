"""Student task: DAgger distillation of the per-scene teachers, followed by PPO.

``G1HoticeStudent`` is the dual-agent rollout env with per-scene potential-field routing,
so that each env is supervised by the privileged teacher of its scene (``G1HoticeTeacher``).

The teacher policy observation is exposed under ``obs["teacher_state"]``. The teacher's
actor state is ``privileged_state[:-31]`` (see env_hotice_2a.py), so the teacher obs here is
simply the student's noiseless 333-dim ``privileged_state`` with the 31
domain-randomization tail dims stripped.
"""

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
import numpy as np
from ml_collections import config_dict
from mujoco_playground._src import mjx_env

import hotice
from hotice.envs.g1.env_hotice_2a import _DR_TAIL_DIMS, G1Hotice2AEnv, g1_hotice_2a_task_config


def _add_dagger_config(config: config_dict.ConfigDict) -> config_dict.ConfigDict:
    config.policy_config.dagger_config = config_dict.create(
        enable=True,
        loss="kl",
        teacher_kind="2a",  # G1HoticeTeacher teachers (lower 12-dim + upper 8-dim nets)
        teacher_restore_names=[],
        teacher_checkpoint_paths=[],
        # Hidden-layer sizes used to rebuild the teacher policy nets. Filled in from the
        # teacher config.json by train_ppo_dagger.py.
        teacher_policy_hidden_layer_sizes=[],
        kl_eps=1e-5,
        # Two-phase schedule: DAgger (KL to the teacher) for the first dagger_timesteps env
        # steps, then PPO until policy_config.num_timesteps.
        dagger_timesteps=1_000_000_000,
        actor_loss_scale=1.0,
        value_loss_scale=1.0,
        # The student rollout env additionally exposes the teacher's privileged policy
        # observation (302-dim) under this key; the student's own "state" is 239-dim.
        teacher_obs_key="teacher_state",
    )
    config.env_config.pf_config.paths = []           # one scene per teacher (train_ppo_dagger.py)
    config.env_config.pf_config.sampling_weights = []  # empty = uniform over scenes
    config.policy_config.num_timesteps = 10_000_000_000
    config.policy_config.num_evals = 11
    return config


def g1_hotice_student_task_config() -> config_dict.ConfigDict:
    return _add_dagger_config(g1_hotice_2a_task_config())


def _load_pf_fields(config: config_dict.ConfigDict):
    """Load per-scene sdf/bf/gf (+ box guidance field) for every DAgger scene.

    Returns stacked-shape-validated lists plus the (unnormalized) sampling
    weights. The box guidance field matches G1HoticeEnv._post_init_hotice: the
    inflation field (gf_inflation.npy) when box_use_inflation, else the regular gf.
    """
    pf_paths = list(getattr(config.pf_config, "paths", []))
    if not pf_paths:
        pf_paths = [config.pf_config.path]

    use_inflation = bool(getattr(config, "box_use_inflation", True))
    sdf, bf, gf, gf_box = [], [], [], []
    for pf_path in pf_paths:
        sdf.append(np.load(f"{pf_path}/sdf.npy")[..., None])
        bf.append(np.load(f"{pf_path}/bf.npy"))
        gf_arr = np.load(f"{pf_path}/gf.npy")
        gf.append(gf_arr)
        gf_box.append(np.load(f"{pf_path}/gf_inflation.npy") if use_inflation else gf_arr)

    sdf_shape, bf_shape, gf_shape = sdf[0].shape, bf[0].shape, gf[0].shape
    for pf_path, sdf_arr, bf_arr, gf_arr, gfb_arr in zip(pf_paths, sdf, bf, gf, gf_box):
        if (
            sdf_arr.shape != sdf_shape
            or bf_arr.shape != bf_shape
            or gf_arr.shape != gf_shape
            or gfb_arr.shape != gf_shape
        ):
            raise ValueError(
                "All DAgger pf_config.paths must have matching sdf/bf/gf/gf_inflation "
                f"shapes; got mismatch at {pf_path}"
            )

    sampling_weights = list(getattr(config.pf_config, "sampling_weights", []))
    if not sampling_weights:
        sampling_weights = [1.0] * len(pf_paths)
    if len(sampling_weights) != len(pf_paths):
        raise ValueError(
            f"pf_config.sampling_weights length must match pf paths: "
            f"{len(sampling_weights)} != {len(pf_paths)}"
        )
    sampling_weights = np.asarray(sampling_weights, dtype=np.float32)
    if np.any(sampling_weights < 0.0) or not np.any(sampling_weights > 0.0):
        raise ValueError("pf_config.sampling_weights must be non-negative with at least one positive value")

    return pf_paths, sdf, bf, gf, gf_box, sampling_weights


hotice.registry.register("G1HoticeStudent", "config")(g1_hotice_student_task_config())


class _DaggerSceneMixin:
    """Per-scene potential-field routing for G1HoticeEnv DAgger.

    Loads every teacher's scene fields stacked along a leading scene axis and
    samples a scene per episode. ``sample_field`` is overridden to index the
    active scene so the student rollout (and the teacher obs it exposes) always
    queries the scene that matches the selected teacher (``pf_id``).

    Two scene ids are published in ``info``:

    * ``pf_id``     — the scene the NEXT observation will be built from. At an
      episode boundary ``SamplePFWrapper`` overwrites it with the freshly reset
      episode's scene, so ``state.obs`` and ``state.info["pf_id"]`` always agree.
    * ``pf_id_obs`` — the scene the observation *carried into* this step was
      built from. ``acting.actor_step`` pairs the PRE-step observation with the
      POST-step ``info``, so ``pf_id`` would name the next episode's teacher on
      the terminal transition of every episode. ``pf_id_obs`` is the id that
      matches ``Transition.observation``, and is what the DAgger loss selects on.
    """

    def __init__(
        self,
        task_type: str = "flat_terrain_hotice",
        config: config_dict.ConfigDict = None,
        config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
    ):
        super().__init__(
            task_type=task_type,
            config=config,
            config_overrides=config_overrides,
        )
        _, sdf, bf, gf, gf_box, sampling_weights = _load_pf_fields(config)

        self.num_pf_scenes = len(sdf)
        self.sdf = jp.array(np.stack(sdf, axis=0))
        self.bf = jp.array(np.stack(bf, axis=0))
        self.gf = jp.array(np.stack(gf, axis=0))
        self.gf_box = jp.array(np.stack(gf_box, axis=0))
        self.Nx, self.Ny, self.Nz, _ = self.sdf.shape[1:]
        self._field_pf_id = jp.array(0, dtype=jp.int32)
        sampling_weights = sampling_weights / sampling_weights.sum()
        self._pf_sampling_logits = jp.log(jp.array(sampling_weights) + 1e-8)

    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, pf_key = jax.random.split(rng)
        self._field_pf_id = jax.random.categorical(pf_key, self._pf_sampling_logits).astype(jp.int32)
        state = super().reset(rng)
        state.info["pf_id"] = self._field_pf_id
        # The reset observation is built from the scene just sampled, so both ids agree.
        state.info["pf_id_obs"] = self._field_pf_id
        return state

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        pf_id = state.info["pf_id"].astype(jp.int32)
        self._field_pf_id = pf_id
        state = super().step(state, action)
        # The observation this step consumed was built from `pf_id` (either by the
        # previous step or by the reset that swapped it in), so that is the id the
        # teacher must be selected by for this transition.
        state.info["pf_id_obs"] = pf_id
        return state

    def sample_field(self, field, pos):
        return super().sample_field(field[self._field_pf_id], pos)


def _teacher_state_obs(obs: mjx_env.Observation) -> jax.Array:
    """Privileged-teacher policy observation (302-dim) = noiseless privileged state
    minus the 31 domain-randomization tail dims. Matches the G1HoticeTeacher actor `state`."""
    return obs["privileged_state"][:-_DR_TAIL_DIMS]


@hotice.registry.register("G1HoticeStudent", "train_env_class")
class G1HoticeStudentEnv(_DaggerSceneMixin, G1Hotice2AEnv):
    """The student: two-agent HOTICE with per-scene PF routing for the DAgger teachers.

    Inherits the two-agent action split + per-agent reward streams from
    G1Hotice2AEnv, and adds the scene routing / teacher observation needed for
    distillation from G1HoticeTeacher specialists.
    """

    def _get_obs(self, data, info: dict[str, Any], feet_contact: jax.Array) -> mjx_env.Observation:
        obs = super()._get_obs(data, info, feet_contact)
        obs["teacher_state"] = _teacher_state_obs(obs)
        return obs


