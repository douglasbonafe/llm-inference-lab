"""Deliberately broken attention kernels, used to prove the correctness gate works.

Each kernel reproduces a bug that is easy to make when writing a fused or
blockwise attention kernel by hand. ``python -m inference_lab --kernel <name>``
runs the whole gate with one of them swapped in; the gate must exit non-zero.
Nothing in the normal code path uses these.
"""

from __future__ import annotations

import numpy as np


def causal_off_by_one(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    offset: int | None = None,
    block_size: int = 64,
) -> np.ndarray:
    """Causal mask that lets query ``i`` see key ``i + 1`` (one token of the future)."""
    d = q.shape[-1]
    scores = (q @ k.transpose(0, 2, 1)) / np.sqrt(d)
    if offset is not None:
        q_pos = offset + np.arange(q.shape[1])
        k_pos = np.arange(k.shape[1])
        scores = np.where(k_pos[None, :] > q_pos[:, None] + 1, -np.inf, scores)
    e = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return (e / e.sum(axis=-1, keepdims=True)) @ v


def missing_rescale(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    offset: int | None = None,
    block_size: int = 64,
) -> np.ndarray:
    """Online softmax that forgets to rescale the accumulator when the max grows.

    Correct whenever all keys fit in one block, wrong as soon as there are two.
    """
    n_heads, t_q, d = q.shape
    q_pos = None if offset is None else offset + np.arange(t_q)
    running_max = np.full((n_heads, t_q, 1), -np.inf, dtype=q.dtype)
    running_sum = np.zeros((n_heads, t_q, 1), dtype=q.dtype)
    acc = np.zeros((n_heads, t_q, d), dtype=q.dtype)
    for start in range(0, k.shape[1], block_size):
        stop = min(start + block_size, k.shape[1])
        scores = (q @ k[:, start:stop].transpose(0, 2, 1)) / np.sqrt(d)
        if q_pos is not None:
            k_pos = np.arange(start, stop)
            scores = np.where(k_pos[None, :] > q_pos[:, None], -np.inf, scores)
        new_max = np.maximum(running_max, scores.max(axis=-1, keepdims=True))
        safe_max = np.where(np.isfinite(new_max), new_max, 0.0)
        probs = np.exp(scores - safe_max)
        running_sum = running_sum + probs.sum(axis=-1, keepdims=True)  # bug
        acc = acc + probs @ v[:, start:stop]  # bug: no correction factor
        running_max = new_max
    return acc / running_sum


FAULT_KERNELS = {
    "fault-causal-off-by-one": causal_off_by_one,
    "fault-missing-rescale": missing_rescale,
}
