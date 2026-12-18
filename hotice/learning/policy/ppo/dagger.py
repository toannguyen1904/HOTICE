"""DAgger helpers for the student trainer (train_2a.py).

The student rollout env (G1HoticeStudent) assigns each episode one scene and tags it with
`pf_id`; the teacher trained on that scene supplies the action labels. The schedule is
two-phase: KL imitation for the first `dagger_timesteps` env steps, then PPO.
"""
from typing import Any, Callable, Mapping, Optional, Tuple

from brax.training import types
import jax
import jax.numpy as jnp


def _cfg_get(config: Optional[Any], name: str, default: Any = None) -> Any:
    if config is None:
        return default
    if isinstance(config, Mapping):
        return config.get(name, default)
    return getattr(config, name, default)


def _stack_trees(trees):
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *trees)


def _teacher_observation(
    observation: Any,
    teacher_obs_key: Optional[str],
    teacher_privileged_obs_key: Optional[str],
) -> Any:
    """Remap the student rollout observation into a teacher policy observation."""
    if teacher_obs_key is None:
        return observation
    if not isinstance(observation, Mapping):
        raise ValueError("teacher_obs_key requires dict observations")
    if teacher_obs_key not in observation:
        raise ValueError(f"Missing DAgger teacher obs key: {teacher_obs_key}")

    teacher_obs = {"state": observation[teacher_obs_key]}
    if teacher_privileged_obs_key is not None:
        if teacher_privileged_obs_key not in observation:
            raise ValueError(
                f"Missing DAgger teacher privileged obs key: {teacher_privileged_obs_key}"
            )
        teacher_obs["privileged_state"] = observation[teacher_privileged_obs_key]
    elif "privileged_state" in observation:
        teacher_obs["privileged_state"] = observation["privileged_state"]
    return teacher_obs


def _uint64_lt(value: types.UInt64, other: int) -> jnp.ndarray:
    other_hi = jnp.uint32(other >> 32)
    other_lo = jnp.uint32(other & 0xFFFFFFFF)
    return (value.hi < other_hi) | ((value.hi == other_hi) & (value.lo < other_lo))


def selected_teacher_logits(
    teacher_observation: Any,
    pf_id: jnp.ndarray,
    num_teachers: int,
    teacher_normalizer_params: Any,
    teacher_policy_params: Tuple[Any, ...],
    teacher_apply_fns: Tuple[Callable, ...],
    param_sizes: Tuple[int, ...],
) -> Tuple[jnp.ndarray, ...]:
    """Logits of the single teacher named by `pf_id`, one array per apply fn.

    Scans over teachers accumulating `where(pf_id == n, logits_n, 0)` rather than
    stacking all `num_teachers` outputs, so peak memory stays independent of the
    number of specialists.

    This is DAgger's dominant cost (every teacher runs on every sample), so it is
    called ONCE per training step by the trainer and the result is carried through
    the SGD epochs in `data.extras["dagger_extras"]` — not recomputed inside the
    loss, which would repeat it `num_updates_per_batch * num_minibatches` times.
    """
    pf_id = jnp.clip(pf_id.astype(jnp.int32), 0, num_teachers - 1)

    def body(acc, xs):
        idx, t_norm, t_params = xs
        mask = (pf_id == idx)[..., None]
        outs = tuple(
            a + jnp.where(mask, apply(t_norm, p, teacher_observation), 0.0)
            for a, apply, p in zip(acc, teacher_apply_fns, t_params)
        )
        return outs, None

    init = tuple(
        jnp.zeros(pf_id.shape + (size,), dtype=jnp.float32) for size in param_sizes
    )
    logits, _ = jax.lax.scan(
        body,
        init,
        (jnp.arange(num_teachers), teacher_normalizer_params, teacher_policy_params),
    )
    return logits
