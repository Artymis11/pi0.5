"""Stock and Guided RTC sampling for the pinned B601-RS OpenPI policy."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import importlib
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import MethodType

import numpy as np


HORIZON = 50
MODEL_DIM = 32
ARM_DIM = 6
STEPS = 10
CHECKPOINT_IDENTITIES = {
    5000: "43dd81ee830f0f747f8f75f23449ee7c1b06ae9b3902a1f9968fbc3c872ed533",
    30000: "1a43aa447aa62357c18b1d7f76ade47430c4a84794769652e41ebb06fede2d80",
}


def prefix_from_queue(raw_targets, committed_steps, blend_steps=None):
    """Build RTC inputs from contiguous normalized rows aligned to the new chunk.

    Commit length estimates the prefix already in use when inference completes.
    The remaining overlap guides the future with decaying weights. A blend
    length, when supplied, counts only the uncommitted future. The gripper and
    padded dimensions receive no direct guidance. The joint model can still
    change J7 through attention and the guidance Jacobian.
    """
    raw_targets = np.asarray(raw_targets, dtype=np.float32)
    if (raw_targets.ndim != 2 or raw_targets.shape[1] != MODEL_DIM
            or len(raw_targets) > HORIZON or not np.isfinite(raw_targets).all()):
        raise ValueError("Expected up to 50 contiguous normalized action rows with 32 components.")
    if type(committed_steps) is not int or committed_steps < 0:
        raise ValueError("The estimated committed prefix must be a nonnegative integer.")
    if blend_steps is not None and (type(blend_steps) is not int or blend_steps <= 0):
        raise ValueError("A configured RTC blend length must be a positive integer.")
    future = len(raw_targets) - committed_steps
    if future <= 0:
        return None
    if blend_steps is not None:
        future = min(future, blend_steps)
    support = committed_steps + future
    target = np.zeros((1, HORIZON, MODEL_DIM), dtype=np.float32)
    weights = np.zeros_like(target)
    target[0, :support] = raw_targets[:support]
    weights[:, :committed_steps, :ARM_DIM] = 1.0
    ramp = np.arange(future, 0, -1, dtype=np.float32) / (future + 1)
    weights[:, committed_steps:support, :ARM_DIM] = (ramp * np.expm1(ramp) / math.expm1(1))[:, None]
    return target, weights


def aligned_prefix(previous, advance, committed):
    """Adapt a pair of recorded chunks to the reusable queue representation."""
    previous = np.asarray(previous, dtype=np.float32)
    if previous.shape != (1, HORIZON, MODEL_DIM) or not np.isfinite(previous).all():
        raise ValueError("Expected a finite normalized OpenPI chunk with shape (1, 50, 32).")
    if not 0 < advance < HORIZON or not 0 < committed < HORIZON - advance:
        raise ValueError("The overlap must contain a committed prefix and a future suffix.")
    return prefix_from_queue(previous[0, advance:], committed)


def guided_flow(velocity, noise, target, weights, max_guidance):
    """Apply RTC Algorithm 1 in OpenPI's noise=1, data=0 time convention."""
    import jax
    import jax.numpy as jnp

    dt = -1.0 / STEPS

    def integrate(carry):
        current, level = carry

        def endpoint(actions):
            flow = velocity(actions, level)
            return actions - level * flow, flow

        predicted, pullback, flow = jax.vjp(endpoint, current, has_aux=True)
        correction, = pullback((target - predicted) * weights)
        remaining = 1.0 - level
        scale = (level ** 2 + remaining ** 2) / jnp.maximum(level * remaining, 1e-6)
        flow = flow - jnp.minimum(max_guidance, scale) * correction
        return current + dt * flow, level + dt

    output, _ = jax.lax.while_loop(lambda carry: carry[1] >= -dt / 2, integrate, (noise, 1.0))
    return output


def sample_guided(model, observation, noise, target, weights, max_guidance):
    """Run guided sampling with the pinned Pi0 embedding, KV cache and action head."""
    import jax.numpy as jnp
    from openpi.models import model as model_types
    from openpi.models.pi0 import make_attn_mask

    obs = model_types.preprocess_observation(None, observation, train=False)
    context, context_mask, context_ar = model.embed_prefix(obs)
    context_pos = jnp.cumsum(context_mask, axis=-1) - 1
    _, cache = model.PaliGemma.llm(
        [context, None], positions=context_pos, mask=make_attn_mask(context_mask, context_ar),
    )
    context_length = jnp.sum(context_mask, axis=-1, keepdims=True)

    def velocity(actions, level):
        suffix, valid, causal, cond = model.embed_suffix(obs, actions, jnp.broadcast_to(level, (1,)))
        visible_context = jnp.broadcast_to(context_mask[:, None], (1, suffix.shape[1], context.shape[1]))
        full_mask = jnp.concatenate((visible_context, make_attn_mask(valid, causal)), axis=-1)
        position = context_length + jnp.cumsum(valid, axis=-1) - 1
        (_, hidden), _ = model.PaliGemma.llm(
            [None, suffix], positions=position, mask=full_mask, kv_cache=cache, adarms_cond=[None, cond],
        )
        return model.action_out_proj(hidden[:, -HORIZON:])

    return guided_flow(velocity, noise, target, weights, max_guidance)


def timed(run, *args):
    import jax

    start = perf_counter()
    output = jax.block_until_ready(run(*args))
    return output, (perf_counter() - start) * 1000


def _normalized_chunk(value):
    chunk = np.asarray(value, dtype=np.float32)
    if chunk.shape == (HORIZON, MODEL_DIM):
        chunk = chunk[None, ...]
    if chunk.shape != (1, HORIZON, MODEL_DIM) or not np.isfinite(chunk).all():
        raise ValueError("Expected a finite chunk with shape (1, 50, 32) or (50, 32).")
    return chunk


@dataclass(frozen=True)
class Sample:
    raw: np.ndarray
    actions: np.ndarray
    model_ms: float


class OpenPIRtcSampler:
    def __init__(self, policy, checkpoint_sha256, openpi_revision):
        import jax
        from openpi.shared.nnx_utils import module_jit

        if policy._is_pytorch_model or policy._sample_kwargs:
            raise ValueError("Expected the existing JAX policy and its stock ten integration steps.")
        if (policy._model.action_horizon, policy._model.action_dim) != (HORIZON, MODEL_DIM):
            raise ValueError("The policy must produce normalized 50-by-32 action chunks.")
        self.policy = policy
        self.checkpoint_sha256 = checkpoint_sha256
        self.openpi_revision = openpi_revision
        self.device = jax.devices()[0].device_kind
        self._rng = jax.random.key(42)
        self._guided = module_jit(MethodType(sample_guided, policy._model))

    def prepare(self, observation):
        import jax
        import jax.numpy as jnp
        from openpi.models.model import Observation

        prepared = self.policy._input_transform(jax.tree.map(lambda value: value, observation))
        return Observation.from_dict(jax.tree.map(lambda value: jnp.asarray(value)[None, ...], prepared))

    def stock(self, observation, noise):
        import jax.numpy as jnp

        noise = jnp.asarray(_normalized_chunk(noise))
        raw, elapsed = timed(lambda obs, fixed_noise: self.policy._sample_actions(
            self._rng, obs, noise=fixed_noise
        ), observation, noise)
        return self._sample(observation, raw, elapsed)

    def guided(self, observation, noise, target, weights, max_guidance):
        import jax.numpy as jnp

        target, weights, noise = map(_normalized_chunk, (target, weights, noise))
        if (not math.isfinite(max_guidance) or max_guidance < 0
                or np.any(weights < 0) or np.any(weights > 1) or np.any(weights[:, :, ARM_DIM:])):
            raise ValueError("Guidance must be finite and nonnegative, with weights in [0, 1] on six arm axes.")
        target, weights, noise = map(jnp.asarray, (target, weights, noise))
        raw, elapsed = timed(self._guided, observation, noise, target, weights,
                             jnp.asarray(max_guidance, dtype=jnp.float32))
        return self._sample(observation, raw, elapsed)

    def reference_actions(self, observation, noise):
        """Return the original public policy output with the same input and noise."""
        return self.policy.infer(observation, noise=_normalized_chunk(noise))["actions"]

    def _sample(self, observation, raw, elapsed):
        raw = _normalized_chunk(raw)
        result = self.policy._output_transform({"state": np.asarray(observation.state[0]), "actions": raw[0]})
        actions = np.asarray(result["actions"], dtype=np.float32)
        if actions.shape != (HORIZON, 7) or not np.isfinite(actions).all():
            raise ValueError("Decoded output must be 50 finite seven-axis targets in recorded action units.")
        return Sample(raw, actions, elapsed)


def load_openpi_sampler(repo, manifest, checkpoint_step, checkpoint=None):
    """Open a sealed policy on the retained instance and use its matching transforms."""
    repo = Path(repo).resolve(strict=True)
    sys.path[:0] = [str(repo / "src"), str(repo / "packages/openpi-client/src")]
    server_name = ("serve_openpi_20000" if Path(__file__).with_name("serve_openpi_20000.py").is_file()
                   else "serve_openpi_b601rs")
    deployment = importlib.import_module(server_name)
    os.environ.setdefault("OPENPI_DATA_HOME", str(deployment.PROJECT / "cache/openpi"))
    os.environ.setdefault("JAX_PLATFORMS", "cuda")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if revision != deployment.OPENPI_REVISION:
        raise ValueError("Use the pinned training and serving OpenPI revision.")
    if checkpoint_step not in CHECKPOINT_IDENTITIES:
        raise ValueError("Select the sealed 5,000- or 30,000-step checkpoint.")
    checkpoint = Path(checkpoint) if checkpoint is not None else deployment.CHECKPOINTS[checkpoint_step]
    actual = deployment.checkpoint_manifest(checkpoint, checkpoint_step)
    identity = sha256(actual).hexdigest()
    if (identity != CHECKPOINT_IDENTITIES[checkpoint_step]
            or (manifest is not None and Path(manifest).read_bytes() != actual)):
        raise ValueError(f"The checkpoint differs from the verified {checkpoint_step:,}-step snapshot.")

    import b601rs_openpi
    import jax
    from openpi.policies import policy_config
    from openpi.training import config

    if not Path(policy_config.__file__).resolve().is_relative_to(repo):
        raise ValueError("OpenPI was imported from outside the pinned checkout.")
    if jax.devices()[0].platform != "gpu":
        raise RuntimeError("Checkpoint replay requires the retained CUDA inference environment.")
    b601rs_openpi.register_config()
    policy = policy_config.create_trained_policy(config.get_config(b601rs_openpi.CONFIG_NAME), checkpoint)
    return OpenPIRtcSampler(policy, identity, revision)
