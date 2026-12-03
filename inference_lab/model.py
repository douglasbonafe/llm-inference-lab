"""A tiny decoder-only transformer with a KV cache, built for inference work.

Weights are random but seeded. The point is the inference machinery (cached
decoding, interchangeable attention kernels, int8 weights), not model quality.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from .attention import blockwise_attention, reference_attention
from .faults import FAULT_KERNELS
from .quantize import QuantizedWeight, quantize_per_channel


@dataclass(frozen=True)
class ModelConfig:
    """Hyper-parameters of :class:`TinyDecoder`."""

    vocab_size: int = 256
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 256
    max_seq_len: int = 256
    seed: int = 0

    def __post_init__(self) -> None:
        """Validate that the model width splits evenly across heads."""
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")

    @property
    def head_dim(self) -> int:
        """Width of a single attention head."""
        return self.d_model // self.n_heads


class KVCache:
    """Pre-allocated key/value store with one slab per layer."""

    def __init__(self, cfg: ModelConfig) -> None:
        """Allocate zeroed storage for ``cfg.max_seq_len`` positions."""
        shape = (cfg.n_layers, cfg.n_heads, cfg.max_seq_len, cfg.head_dim)
        self.k = np.zeros(shape, dtype=np.float32)
        self.v = np.zeros(shape, dtype=np.float32)
        self.length = 0

    def write(
        self, layer: int, start: int, k_new: np.ndarray, v_new: np.ndarray
    ) -> None:
        """Store (H, T, D) keys and values for ``layer`` at ``start``."""
        stop = start + k_new.shape[1]
        self.k[layer, :, start:stop] = k_new
        self.v[layer, :, start:stop] = v_new


def rms_norm(x: np.ndarray, gain: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Root-mean-square layer norm over the last axis."""
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * gain


def gelu(x: np.ndarray) -> np.ndarray:
    """Tanh approximation of the GELU activation."""
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))


def linear(x: np.ndarray, w: np.ndarray | QuantizedWeight) -> np.ndarray:
    """Matrix multiply that accepts either float or int8 weights."""
    if isinstance(w, QuantizedWeight):
        # Scales are per output column, so (x @ q) * scale == x @ (q * scale).
        # Note: int8 is cast to float per call; a real kernel keeps int8 and
        # accumulates in int32. Here the win is memory, not speed.
        return (x @ w.q.astype(x.dtype)) * w.scale
    return x @ w


KERNEL_NAMES = ("reference", "blockwise", *FAULT_KERNELS)


def attend(
    kernel: str,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    offset: int | None,
    block_size: int,
) -> np.ndarray:
    """Dispatch to the named attention kernel.

    ``reference`` and ``blockwise`` are the real kernels; the ``fault-*`` names
    are the deliberately broken ones from :mod:`inference_lab.faults`.
    """
    if kernel == "reference":
        return reference_attention(q, k, v, offset)
    if kernel == "blockwise":
        return blockwise_attention(q, k, v, offset, block_size)
    if kernel in FAULT_KERNELS:
        return FAULT_KERNELS[kernel](q, k, v, offset, block_size)
    raise ValueError(f"unknown attention kernel {kernel!r}")


class TinyDecoder:
    """Decoder-only transformer with learned positions and tied embeddings."""

    def __init__(self, cfg: ModelConfig) -> None:
        """Initialise all weights from ``cfg.seed``."""
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)

        def mat(rows: int, cols: int) -> np.ndarray:
            return (rng.standard_normal((rows, cols)) / np.sqrt(rows)).astype(
                np.float32
            )

        d, f = cfg.d_model, cfg.d_ff
        self.tok_emb = mat(cfg.vocab_size, d)
        self.pos_emb = mat(cfg.max_seq_len, d)
        self.layers = [
            {
                "wq": mat(d, d),
                "wk": mat(d, d),
                "wv": mat(d, d),
                "wo": mat(d, d),
                "w1": mat(d, f),
                "w2": mat(f, d),
                "g1": np.ones(d, dtype=np.float32),
                "g2": np.ones(d, dtype=np.float32),
            }
            for _ in range(cfg.n_layers)
        ]
        self.final_gain = np.ones(d, dtype=np.float32)

    def new_cache(self) -> KVCache:
        """Return an empty KV cache sized for this model."""
        return KVCache(self.cfg)

    def quantized(self) -> TinyDecoder:
        """Return a copy whose linear-layer weights are per-channel int8.

        Embeddings and norm gains stay float32.
        """
        clone = copy.copy(self)
        clone.layers = [
            {
                name: quantize_per_channel(w) if name.startswith("w") else w
                for name, w in layer.items()
            }
            for layer in self.layers
        ]
        return clone

    def _split_heads(self, x: np.ndarray) -> np.ndarray:
        """(T, D) -> (H, T, Dh)."""
        t = x.shape[0]
        return x.reshape(t, self.cfg.n_heads, self.cfg.head_dim).transpose(1, 0, 2)

    @staticmethod
    def _merge_heads(x: np.ndarray) -> np.ndarray:
        """(H, T, Dh) -> (T, D)."""
        h, t, dh = x.shape
        return x.transpose(1, 0, 2).reshape(t, h * dh)

    def forward(
        self,
        tokens: list[int] | np.ndarray,
        cache: KVCache | None = None,
        attention: str = "blockwise",
        block_size: int = 64,
    ) -> np.ndarray:
        """Return logits for each input position.

        Without a cache, ``tokens`` is the whole sequence. With a cache, the
        tokens are appended after ``cache.length`` and the cache is advanced.

        Args:
            tokens: Token ids to process.
            cache: Optional KV cache holding the already-processed prefix.
            attention: A name from :data:`KERNEL_NAMES`.
            block_size: Key block size for the blockwise kernel.

        Returns:
            Logits of shape (len(tokens), vocab_size).

        Raises:
            ValueError: If the sequence would exceed ``max_seq_len``.
        """
        ids = np.asarray(tokens, dtype=np.int64).reshape(-1)
        t = ids.shape[0]
        offset = 0 if cache is None else cache.length
        if offset + t > self.cfg.max_seq_len:
            raise ValueError("sequence exceeds max_seq_len")

        stop = offset + t
        x = self.tok_emb[ids] + self.pos_emb[offset:stop]
        for layer_idx, p in enumerate(self.layers):
            h = rms_norm(x, p["g1"])
            q = self._split_heads(linear(h, p["wq"]))
            k = self._split_heads(linear(h, p["wk"]))
            v = self._split_heads(linear(h, p["wv"]))
            if cache is not None:
                cache.write(layer_idx, offset, k, v)
                k_all = cache.k[layer_idx, :, : offset + t]
                v_all = cache.v[layer_idx, :, : offset + t]
            else:
                k_all, v_all = k, v
            a = attend(attention, q, k_all, v_all, offset, block_size)
            x = x + linear(self._merge_heads(a), p["wo"])

            h = rms_norm(x, p["g2"])
            x = x + linear(gelu(linear(h, p["w1"])), p["w2"])

        if cache is not None:
            cache.length += t
        x = rms_norm(x, self.final_gain)
        return x @ self.tok_emb.T

    def generate(
        self,
        prompt: list[int],
        max_new_tokens: int,
        use_cache: bool = True,
        attention: str = "blockwise",
        block_size: int = 64,
    ) -> list[int]:
        """Greedy decoding. Returns prompt plus generated token ids.

        With ``use_cache=False`` every step re-runs the full sequence, which is
        the baseline the KV cache is measured against.
        """
        if not prompt:
            raise ValueError("prompt must not be empty")
        out = list(prompt)
        if use_cache:
            cache = self.new_cache()
            logits = self.forward(out, cache, attention, block_size)
            for step in range(max_new_tokens):
                nxt = int(np.argmax(logits[-1]))
                out.append(nxt)
                if step < max_new_tokens - 1:
                    logits = self.forward([nxt], cache, attention, block_size)
        else:
            for _ in range(max_new_tokens):
                logits = self.forward(out, None, attention, block_size)
                out.append(int(np.argmax(logits[-1])))
        return out
