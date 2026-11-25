"""JAX backend: a jit-compiled full-sequence forward that must match NumPy.

The function is compiled once per (sequence length, head count) and then runs
through XLA. Like the PyTorch backend it has no KV cache.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .model import TinyDecoder
from .quantize import QuantizedWeight, dequantize


def _dense(w: np.ndarray | QuantizedWeight) -> np.ndarray:
    """Return a float32 matrix, dequantising int8 weights first."""
    return dequantize(w) if isinstance(w, QuantizedWeight) else w


def jax_params(model: TinyDecoder) -> dict:
    """Convert a NumPy model's weights into a JAX pytree."""
    return {
        "tok_emb": jnp.asarray(model.tok_emb),
        "pos_emb": jnp.asarray(model.pos_emb),
        "final_gain": jnp.asarray(model.final_gain),
        "layers": [
            {key: jnp.asarray(_dense(w)) for key, w in layer.items()}
            for layer in model.layers
        ],
    }


def _rms_norm(x: jax.Array, gain: jax.Array, eps: float = 1e-6) -> jax.Array:
    """Root-mean-square norm over the last axis."""
    return x / jnp.sqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps) * gain


@partial(jax.jit, static_argnames="n_heads")
def _forward(params: dict, ids: jax.Array, n_heads: int) -> jax.Array:
    """Causal forward pass over a full (T,) id vector."""
    t = ids.shape[0]
    d = params["tok_emb"].shape[1]
    dh = d // n_heads
    causal = jnp.tril(jnp.ones((t, t), dtype=bool))

    x = params["tok_emb"][ids] + params["pos_emb"][:t]
    for p in params["layers"]:

        def heads(y: jax.Array) -> jax.Array:
            return y.reshape(t, n_heads, dh).transpose(1, 0, 2)

        h = _rms_norm(x, p["g1"])
        q, k, v = heads(h @ p["wq"]), heads(h @ p["wk"]), heads(h @ p["wv"])
        scores = jnp.einsum("hqd,hkd->hqk", q, k) / jnp.sqrt(dh)
        scores = jnp.where(causal, scores, -jnp.inf)
        a = jnp.einsum("hqk,hkd->hqd", jax.nn.softmax(scores, axis=-1), v)
        x = x + a.transpose(1, 0, 2).reshape(t, d) @ p["wo"]

        h = _rms_norm(x, p["g2"])
        x = x + jax.nn.gelu(h @ p["w1"], approximate=True) @ p["w2"]

    return _rms_norm(x, params["final_gain"]) @ params["tok_emb"].T


def jax_forward(model: TinyDecoder, tokens: list[int] | np.ndarray) -> np.ndarray:
    """Return NumPy logits for ``tokens`` computed by the JAX backend."""
    ids = jnp.asarray(np.asarray(tokens, dtype=np.int32).reshape(-1))
    return np.asarray(_forward(jax_params(model), ids, model.cfg.n_heads))
