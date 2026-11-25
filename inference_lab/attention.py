"""Attention kernels: a naive reference and a blockwise online-softmax version.

Shapes use the convention (heads, time, head_dim). The blockwise kernel never
materialises the full (Tq, Tk) score matrix; it streams over key/value blocks
and keeps a running max and running sum, the same idea behind
memory-efficient attention kernels such as FlashAttention.
"""

from __future__ import annotations

import numpy as np


def stable_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Return softmax along ``axis``, subtracting the max first.

    Subtracting the max keeps ``exp`` from overflowing for large logits.
    """
    shifted = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=axis, keepdims=True)


def _masked_out(q_pos: np.ndarray, k_pos: np.ndarray) -> np.ndarray:
    """Boolean mask that is True where a query must NOT attend to a key."""
    return k_pos[None, :] > q_pos[:, None]


def reference_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    offset: int | None = None,
) -> np.ndarray:
    """Naive scaled dot-product attention.

    Args:
        q: Queries, shape (H, Tq, D).
        k: Keys, shape (H, Tk, D).
        v: Values, shape (H, Tk, D).
        offset: Absolute position of the first query. ``None`` disables the
            causal mask; otherwise query ``i`` may attend to keys ``j <= offset + i``.

    Returns:
        Attention output, shape (H, Tq, D).
    """
    d = q.shape[-1]
    scores = (q @ k.transpose(0, 2, 1)) / np.sqrt(d)
    if offset is not None:
        q_pos = offset + np.arange(q.shape[1])
        k_pos = np.arange(k.shape[1])
        scores = np.where(_masked_out(q_pos, k_pos), -np.inf, scores)
    return stable_softmax(scores) @ v


def blockwise_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    offset: int | None = None,
    block_size: int = 64,
) -> np.ndarray:
    """Attention over key/value blocks using an online softmax.

    Produces the same result as :func:`reference_attention` (up to float
    rounding) while only ever holding a (H, Tq, block_size) score tile.

    Args:
        q: Queries, shape (H, Tq, D).
        k: Keys, shape (H, Tk, D).
        v: Values, shape (H, Tk, D).
        offset: Absolute position of the first query, or ``None`` for no mask.
        block_size: Number of keys processed per step. Must be >= 1.

    Returns:
        Attention output, shape (H, Tq, D).

    Raises:
        ValueError: If ``block_size`` is smaller than 1.
    """
    if block_size < 1:
        raise ValueError("block_size must be >= 1")
    n_heads, t_q, d = q.shape
    t_k = k.shape[1]
    scale = 1.0 / np.sqrt(d)
    q_pos = None if offset is None else offset + np.arange(t_q)

    running_max = np.full((n_heads, t_q, 1), -np.inf, dtype=q.dtype)
    running_sum = np.zeros((n_heads, t_q, 1), dtype=q.dtype)
    acc = np.zeros((n_heads, t_q, d), dtype=q.dtype)

    for start in range(0, t_k, block_size):
        stop = min(start + block_size, t_k)
        scores = (q @ k[:, start:stop].transpose(0, 2, 1)) * scale
        if q_pos is not None:
            k_pos = np.arange(start, stop)
            scores = np.where(_masked_out(q_pos, k_pos), -np.inf, scores)

        new_max = np.maximum(running_max, np.max(scores, axis=-1, keepdims=True))
        # A row with no visible key yet has new_max == -inf. Using 0 as the
        # reference point turns exp(-inf - 0) into 0 instead of NaN.
        safe_max = np.where(np.isfinite(new_max), new_max, 0.0)
        probs = np.exp(scores - safe_max)
        correction = np.exp(running_max - safe_max)

        running_sum = running_sum * correction + np.sum(probs, axis=-1, keepdims=True)
        acc = acc * correction + probs @ v[:, start:stop]
        running_max = new_max

    return acc / running_sum
