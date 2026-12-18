"""Export trained actor networks from a Brax checkpoint to ONNX.

A dual-agent run gets `policy_lower.onnx` (legs) and `policy_upper.onnx` (arms). Files are written into the checkpoint directory.
Each exported actor is checked against the JAX actor on random inputs.

    python -m hotice.eval.brax2onnx --exp-name <run>
"""
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Optional

import tyro
from absl import logging

os.environ["MUJOCO_GL"] = "egl"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import tensorflow as tf  # noqa: E402

for gpu in tf.config.experimental.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)
tf.keras.mixed_precision.set_global_policy("float32")

import jax  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as rt  # noqa: E402
import tf2onnx  # noqa: E402

import hotice  # noqa: E402


# --- MLP model definition ---
class MLP(tf.keras.Model):
    def __init__(
        self,
        layer_sizes,
        activation=tf.nn.relu,
        kernel_init="lecun_uniform",
        activate_final=False,
        bias=True,
        layer_norm=False,
    ):
        super().__init__()
        self.activation = activation
        self.activate_final = activate_final
        self.layer_norm = layer_norm
        self.model = tf.keras.Sequential(name="MLP_0")

        for i, size in enumerate(layer_sizes):
            self.model.add(
                tf.keras.layers.Dense(
                    size,
                    activation=None,
                    use_bias=bias,
                    kernel_initializer=kernel_init,
                    name=f"hidden_{i}",
                )
            )
            if i != len(layer_sizes) - 1 or activate_final:
                if layer_norm:
                    self.model.add(tf.keras.layers.LayerNormalization(name=f"ln_{i}"))

    def call(self, inputs):
        x = inputs
        for layer in self.model.layers:
            x = layer(x)
            if isinstance(layer, tf.keras.layers.Dense):
                if self.activate_final or not layer.name.endswith(
                    f"{len(self.model.layers) // (2 if self.layer_norm else 1) - 1}"
                ):
                    x = self.activation(x)
        loc, _ = tf.split(x, 2, axis=-1)
        return tf.tanh(loc)


# --- Utility functions ---
def build_tf_policy_network(
    action_size,
    hidden_layer_sizes,
    activation="swish",
    kernel_init="lecun_uniform",
    layer_norm=False,
):
    if activation == "swish":
        activation = tf.nn.swish
    else:
        raise ValueError(f"Unsupported activation function: {activation}")

    return MLP(
        layer_sizes=list(hidden_layer_sizes) + [action_size * 2],
        activation=activation,
        kernel_init=kernel_init,
        layer_norm=layer_norm,
    )


def transfer_weights(jax_params, tf_model):
    for name, params in jax_params.items():
        try:
            tf_layer = tf_model.get_layer("MLP_0").get_layer(name=name)
        except ValueError:
            logging.error(f"Layer {name} not found in TF model.")
            continue
        if isinstance(tf_layer, tf.keras.layers.Dense):
            tf_layer.set_weights([np.array(params["kernel"]), np.array(params["bias"])])
        else:
            logging.error(f"Unhandled layer type: {type(tf_layer)}")
    logging.info("Weights transferred successfully.")


def convert_jax2onnx(
    output_path,
    hidden_layer_sizes,
    obs_size: Mapping[str, tuple[int, ...]],
    action_size: int,
    policy_obs_key,
    jax_params,
    activation="swish",
):
    """Rebuild the actor MLP in TensorFlow with the JAX weights and save it as ONNX."""
    tf_model = build_tf_policy_network(
        action_size=action_size,
        hidden_layer_sizes=hidden_layer_sizes,
        activation=activation,
    )
    tf_model(tf.ones((1, obs_size[policy_obs_key][0])))  # build the model
    transfer_weights(jax_params[1]["params"], tf_model)
    tf_model.output_names = ["continuous_actions"]

    spec = (tf.TensorSpec([None, obs_size[policy_obs_key][0]], tf.float32, name="obs"),)
    tf2onnx.convert.from_keras(tf_model, input_signature=spec, opset=11, output_path=output_path)


def _validate_onnx(onnx_path, infer, obs_size, policy_obs_key, atol=1e-4):
    """Check the exported ONNX actor matches the JAX actor's deterministic action."""
    sess = rt.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    obs = {
        "state": np.random.randn(1, obs_size["state"][0]).astype(np.float32),
        "privileged_state": np.random.randn(1, obs_size["privileged_state"][0]).astype(np.float32),
    }
    onnx_out = sess.run(["continuous_actions"], {"obs": obs[policy_obs_key]})[0][0]
    jax_out = np.array(infer(obs, jax.random.PRNGKey(0))[0][0])
    max_err = float(np.max(np.abs(onnx_out - jax_out)))
    if max_err > atol:
        raise AssertionError(f"ONNX/JAX mismatch for {onnx_path}: max abs err {max_err:.3e}")
    logging.info(f"ONNX matches JAX for {onnx_path} (max abs err {max_err:.2e})")


def export_2a_onnx(ckpt_dir, params, obs_size, num_act_lower, num_act_upper, network_factory_cfg):
    """Export the two actors of a two-agent policy to policy_lower.onnx / policy_upper.onnx.

    Works from in-memory params (the 5-tuple returned by train_2a:
    (normalizer, policy_lower, policy_upper, value_lower, value_upper)) — no checkpoint reload.
    `network_factory_cfg` is the task's policy_config.network_factory (policy/value obs keys +
    hidden sizes). Each exported actor is validated against its JAX counterpart.
    """
    from hotice.learning.policy.ppo.networks_2a import make_ppo_networks_2a

    net_cfg = dict(network_factory_cfg)
    policy_obs_key = net_cfg["policy_obs_key"]
    hidden = net_cfg["policy_hidden_layer_sizes"]
    normalizer, pl, pu = params[0], params[1], params[2]

    net = make_ppo_networks_2a(
        obs_size,
        action_size_lower=num_act_lower,
        action_size_upper=num_act_upper,
        preprocess_observations_fn=lambda x, y: x,
        **net_cfg,
    )

    def _infer(net_apply, dist, p):
        def f(obs, key):
            return dist.mode(net_apply(normalizer, p, obs)), {}
        return f

    agents = [
        ("policy_lower.onnx", num_act_lower, pl,
         net.policy_network_lower.apply, net.parametric_action_distribution_lower),
        ("policy_upper.onnx", num_act_upper, pu,
         net.policy_network_upper.apply, net.parametric_action_distribution_upper),
    ]
    for fname, act_size, pol_params, net_apply, dist in agents:
        out_path = f"{ckpt_dir}/{fname}"
        infer = _infer(net_apply, dist, pol_params)
        convert_jax2onnx(
            output_path=out_path,
            hidden_layer_sizes=hidden,
            obs_size=obs_size,
            action_size=act_size,
            policy_obs_key=policy_obs_key,
            jax_params=(normalizer, pol_params),
            activation="swish",
        )
        _validate_onnx(out_path, infer, obs_size, policy_obs_key)
        logging.info(f"Exported {out_path}")


def _obs_size_from_config(env_cfg):
    """Actor/critic obs shapes straight from config — no env construction needed.

    Conversion only needs the network input sizes + checkpoint weights; the
    exported ONNX is scene-independent, so we never load any PF/scene files.
    """
    return {
        "state": (env_cfg.num_obs,),
        "privileged_state": (env_cfg.num_pri,),
    }


def export_onnx(ckpt_dir, task_cfg):
    """Restore the checkpoint in `ckpt_dir` and write its ONNX actor(s) next to it.

    Only network sizes are read from `task_cfg`; no environment or scene is built.
    """
    from brax.training.agents.ppo import checkpoint as ppo_checkpoint

    env_cfg = task_cfg.env_config
    policy_config = task_cfg.policy_config
    obs_size = _obs_size_from_config(env_cfg)
    params = ppo_checkpoint.load(ckpt_dir)

    export_2a_onnx(ckpt_dir, params, obs_size, env_cfg.num_act_lower, env_cfg.num_act_upper,
                   policy_config.network_factory)


@dataclass
class Args:
    exp_name: str                 # run directory under data/logs
    task: Optional[str] = None    # default: read from the run's config.json
    ckpt: Optional[str] = None    # step number or checkpoint path; default: the newest


def main(args: Args):
    from hotice.eval.common import run_task, run_task_config

    ckpt = hotice.resolve_ckpt(args.exp_name, args.ckpt)
    if ckpt is None:
        raise FileNotFoundError(f"No checkpoint found for {args.exp_name}.")
    task = args.task or run_task(args.exp_name)
    print(f"[brax2onnx] exporting {task} checkpoint: {ckpt}")
    export_onnx(ckpt, run_task_config(args.exp_name, task))


if __name__ == "__main__":
    main(tyro.cli(Args))
