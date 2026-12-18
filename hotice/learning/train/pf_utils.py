from collections.abc import Callable

import jax
import jax.numpy as jnp
from brax.envs.wrappers import training as brax_training
from hotice.utils.logger import LOGGER  # noqa: F401
from mujoco import mjx
from mujoco_playground import wrapper   # wrapper for the environment
from mujoco_playground._src import mjx_env

import hotice.envs.g1  # noqa: F401


class SamplePFWrapper(wrapper.Wrapper):
    """
    Loads mocap trajectories from npz files with keys:
      - qpos: [T, 7+J]
      - qvel: [T, 6+J]
      - kpt_npose: [T, K, 4, 4]
      - kpt_cvel: [T, K, 6]

    Caches data to device and resamples per-episode reference when episode ends.
    """

    def __init__(self, env):
        super().__init__(env)

    def reset(self, rng) -> mjx_env.State:
        state = self.env.reset(rng)
        return state

    def step(self, state: mjx_env.State, action) -> mjx_env.State:
        """
        state.obs: what the policy sees, including "state" and "privileged_state"
        state.info: extra fields the env needs to track, including "command", "phase", "gait_freq", "motor_targets", etc.
        state.data: the MuJoCo physics state, including qpos, qvel, contact forces, body positions, etc.
        """
        state = self.env.step(state, action)    # step the environment.

        done = state.done   # get the done status for every environment, shape (N,)
        if done.ndim == 0:  # handle single env edge case by adding batch dimension
            done = done[None]

        rng = state.info["rng"]
        state_reset = self.reset(rng)
        done_exp = done[:, None]

        def _where_done(x_reset, x):
            """jnp.where over `done`, broadcasting the (N,) mask against x's trailing dims."""
            mask = done.reshape(done.shape + (1,) * (x.ndim - done.ndim))
            return jnp.where(mask, x_reset, x)

        # Swap in the fresh-reset observation for done envs. This maps over EVERY obs key
        # rather than naming "state"/"privileged_state" explicitly: the DAgger envs also
        # emit "teacher_state" (= privileged_state[:-31]), and leaving it unpatched made the
        # student's policy input and the teacher's labelling input describe different states
        # on the first transition of each episode.
        state.obs.update(jax.tree_util.tree_map(_where_done, state_reset.obs, state.obs))

        # selectively overwrite the info fields 
        command = jnp.where(done_exp, state_reset.info["command"], state.info["command"])
        last_command = jnp.where(done_exp, state_reset.info["last_command"], state.info["last_command"])
        last_act = jnp.where(done_exp, state_reset.info["last_act"], state.info["last_act"])
        motor_targets = jnp.where(done_exp, state_reset.info["motor_targets"], state.info["motor_targets"])
        stop_timestep = jnp.where(done, state_reset.info["stop_timestep"], state.info["stop_timestep"])
        phase = jnp.where(done_exp, state_reset.info["phase"], state.info["phase"])
        phase_dt = jnp.where(done, state_reset.info["phase_dt"], state.info["phase_dt"])
        gait_freq = jnp.where(done, state_reset.info["gait_freq"], state.info["gait_freq"])
        foot_height = jnp.where(done, state_reset.info["foot_height"], state.info["foot_height"])

        state.info.update(
            {
                "rng": state_reset.info["rng"],
                "command": command,
                "last_command": last_command,
                "last_act": last_act,
                "motor_targets": motor_targets,
                "stop_timestep": stop_timestep,
                "phase": phase,
                "phase_dt": phase_dt,
                "gait_freq": gait_freq,
                "foot_height": foot_height,
            }
        )

        # Control-delay state (envs with ctrl-delay DR, e.g. G1HoticeEnv): done envs take the
        # freshly sampled per-episode delay and the reset-pose target history; otherwise
        # the new episode would start from the previous episode's buffer/delay.
        if "delay_steps" in state.info:
            state.info["delay_steps"] = jnp.where(
                done, state_reset.info["delay_steps"], state.info["delay_steps"]
            )
        if "motor_targets_history" in state.info:
            hist = state.info["motor_targets_history"]
            done_hist = done.reshape(done.shape + (1,) * (hist.ndim - done.ndim))
            state.info["motor_targets_history"] = jnp.where(
                done_hist, state_reset.info["motor_targets_history"], hist
            )

        # Scene id for the DAgger envs (_DaggerSceneMixin): done envs take the scene freshly
        # sampled by the reset above, which is also the scene its observation was built from.
        # Without this the scene drawn at the very first reset would be pinned for the whole
        # run, and the swapped-in observation would come from a different (randomly redrawn)
        # scene than the one used for teacher routing and for the rest of the episode.
        # `pf_id_obs` is deliberately NOT patched here: it labels the PRE-step observation
        # that this transition carries (the finishing episode's scene), not the reset one.
        if "pf_id" in state.info:
            state.info["pf_id"] = _where_done(state_reset.info["pf_id"], state.info["pf_id"])

        # selectively overwrite the physics state, reset the Mujoco joint positions/velocities for done environments
        qpos = jnp.where(done_exp, state_reset.data.qpos, state.data.qpos)
        qvel = jnp.where(done_exp, state_reset.data.qvel, state.data.qvel)
        state = state.replace(
            data=state.data.replace(qpos=qpos, qvel=qvel),
        )

        # Uses the reward from the fresh reset state (which is 0) for done envs,
        # avoiding a spurious reward signal at the episode boundary.
        reward = jnp.where(done, state_reset.reward, state.reward)
        state = state.replace(reward=reward)
        return state


def wrap_for_brax_training_reset(
    env: mjx_env.MjxEnv,
    vision: bool = False,
    num_vision_envs: int = 1,
    episode_length: int = 1000,
    action_repeat: int = 1,
    randomization_fn: Callable[[mjx.Model], tuple[mjx.Model, mjx.Model]] | None = None,
) -> wrapper.Wrapper:
    """
    The PPO trainer accepts a wrap_env_fn argument.
    Normally it would use Brax's default wrap_for_brax_training. This project substitutes its own version
    so it can insert SamplePFWrapper as the outermost layer — ensuring the potential-field state fields are properly reset
    after each episode without breaking JAX JIT compilation.
    """
    if vision:  # not used in this project since it doesn't use visual observations.
        env = wrapper.MadronaWrapper(env, num_vision_envs, randomization_fn)
    elif randomization_fn is None:
        # If there's no domain randomization, use VmapWrapper.
        # It turns one single environment into N environments running in parallel on the GPU via jax.vmap
        env = brax_training.VmapWrapper(env)  # pytype: disable=wrong-arg-types
    else:
        # if there is domain randomization, use BraxDomainRandomizationVmapWrapper.
        env = wrapper.BraxDomainRandomizationVmapWrapper(env, randomization_fn)
    env = brax_training.EpisodeWrapper(env, episode_length, action_repeat) # counts steps per episode and marks done=True when episode_length is reached 
    env = wrapper.BraxAutoResetWrapper(env) # when an env is done, resets it by swapping in the state from the last reset() call. It only resets obs and data (the MuJoCo physics state).
    env = SamplePFWrapper(env) # the potential-field layer on top. Since BraxAutoResetWrapper only resets physics state/obs,
        # this also resets all the extra fields the env needs: command, phase, gait_freq, motor_targets, qpos, qvel, etc.
        # Without this, those fields would carry stale values from the previous episode.
    return env

