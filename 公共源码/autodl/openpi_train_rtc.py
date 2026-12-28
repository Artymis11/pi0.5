"""PI training-time action conditioning for the pinned OpenPI JAX Pi0.5 model."""

from __future__ import annotations

from dataclasses import dataclass

import flax.nnx as nnx
import jax
import jax.numpy as jnp

from openpi.models import model as model_types
from openpi.models.pi0 import Pi0, make_attn_mask, posemb_sincos
from openpi.models.pi0_config import Pi0Config


def action_prefix_mask(delays, horizon):
    return jnp.arange(horizon)[None, :] < delays[:, None]


def masked_suffix_loss(velocity, target, keep_prefix):
    """Return [batch, horizon] whose mean is the mean over unmasked action tokens."""
    suffix = ~keep_prefix
    squared_error = jnp.mean(jnp.square(velocity - target), axis=-1)
    masked = jnp.where(suffix, squared_error, 0.0)
    return masked * (masked.size / jnp.maximum(jnp.sum(suffix), 1))


@dataclass(frozen=True)
class TrainingRTCPi0Config(Pi0Config):
    pi05: bool = True
    rtc_max_delay: int = 24

    def __post_init__(self):
        super().__post_init__()
        if not self.pi05 or not 0 <= self.rtc_max_delay < self.action_horizon:
            raise ValueError("Training-time RTC requires Pi0.5 and a delay in [0, action_horizon).")

    def create(self, rng):
        return TrainingRTCPi0(self, rngs=nnx.Rngs(rng))


class TrainingRTCPi0(Pi0):
    """Stock Pi0.5 weights with token-wise flow time and masked postfix loss."""

    def __init__(self, config, rngs):
        super().__init__(config, rngs)
        self.rtc_max_delay = config.rtc_max_delay

    def _embed_rtc_actions(self, actions, token_times):
        action_tokens = self.action_in_proj(actions)
        time = posemb_sincos(
            token_times.reshape(-1), self.action_in_proj.out_features, min_period=4e-3, max_period=4.0
        ).reshape(*token_times.shape, self.action_in_proj.out_features)
        adarms_cond = nnx.swish(self.time_mlp_out(nnx.swish(self.time_mlp_in(time))))
        mask = jnp.ones(action_tokens.shape[:2], dtype=jnp.bool_)
        causal = jnp.arange(self.action_horizon) == 0
        return action_tokens, mask, causal, adarms_cond

    def compute_loss(self, rng, observation, actions, *, train=False):
        if self.rtc_max_delay == 0:
            return super().compute_loss(rng, observation, actions, train=train)

        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        delay_rng = jax.random.fold_in(rng, 0x525443)
        observation = model_types.preprocess_observation(preprocess_rng, observation, train=train)
        batch_size, horizon, _ = actions.shape
        delays = jax.random.randint(delay_rng, (batch_size,), 0, self.rtc_max_delay + 1)
        keep_prefix = action_prefix_mask(delays, horizon)

        # OpenPI uses t=0 for clean data and t=1 for pure noise.
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, (batch_size,)) * 0.999 + 0.001
        token_times = jnp.where(keep_prefix, 0.0, time[:, None])
        t = token_times[..., None]
        x_t = jnp.where(keep_prefix[..., None], actions, t * noise + (1.0 - t) * actions)

        context, context_mask, context_ar = self.embed_prefix(observation)
        suffix, suffix_mask, suffix_ar, adarms_cond = self._embed_rtc_actions(x_t, token_times)
        valid = jnp.concatenate((context_mask, suffix_mask), axis=1)
        causal = jnp.concatenate((context_ar, suffix_ar), axis=0)
        (_, hidden), _ = self.PaliGemma.llm(
            [context, suffix],
            positions=jnp.cumsum(valid, axis=1) - 1,
            mask=make_attn_mask(valid, causal),
            adarms_cond=[None, adarms_cond],
        )
        velocity = self.action_out_proj(hidden)
        return masked_suffix_loss(velocity, noise - actions, keep_prefix)

    def sample_actions(
        self, rng, observation, *, num_steps=10, noise=None, action_prefix=None, delay=None
    ):
        """Sample with the learned prefix condition through ordinary forward passes.

        The caller supplies a previous committed action prefix aligned to the new
        observation, padded to the full normalized model shape. With zero prefix
        or the first queue request, ordinary OpenPI sampling remains available.
        """
        if (action_prefix is None) != (delay is None):
            raise ValueError("action_prefix and delay must be supplied together.")
        if action_prefix is None:
            return super().sample_actions(rng, observation, num_steps=num_steps, noise=noise)

        observation = model_types.preprocess_observation(None, observation, train=False)
        batch_size = observation.state.shape[0]
        shape = (batch_size, self.action_horizon, self.action_dim)
        if action_prefix.shape != shape or (noise is not None and noise.shape != shape):
            raise ValueError(f"action_prefix and noise must be shaped {shape}.")
        delays = jnp.broadcast_to(jnp.asarray(delay, dtype=jnp.int32), (batch_size,))
        keep_prefix = action_prefix_mask(delays, self.action_horizon)
        if noise is None:
            noise = jax.random.normal(rng, shape)

        context, context_mask, context_ar = self.embed_prefix(observation)
        _, cache = self.PaliGemma.llm(
            [context, None],
            positions=jnp.cumsum(context_mask, axis=1) - 1,
            mask=make_attn_mask(context_mask, context_ar),
        )
        visible_context = jnp.broadcast_to(
            context_mask[:, None, :], (batch_size, self.action_horizon, context.shape[1])
        )
        positions = jnp.sum(context_mask, axis=-1, keepdims=True) + jnp.arange(self.action_horizon)
        dt = -1.0 / num_steps

        def step(index, current):
            current = jnp.where(keep_prefix[..., None], action_prefix, current)
            token_times = jnp.where(keep_prefix, 0.0, 1.0 + index * dt)
            suffix, mask, causal, adarms_cond = self._embed_rtc_actions(current, token_times)
            full_mask = jnp.concatenate((visible_context, make_attn_mask(mask, causal)), axis=-1)
            (_, hidden), _ = self.PaliGemma.llm(
                [None, suffix],
                positions=positions,
                mask=full_mask,
                kv_cache=cache,
                adarms_cond=[None, adarms_cond],
            )
            return current + dt * self.action_out_proj(hidden)

        solution = jax.lax.fori_loop(0, num_steps, step, noise)
        return jnp.where(keep_prefix[..., None], action_prefix, solution)
