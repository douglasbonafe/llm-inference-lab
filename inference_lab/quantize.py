"""Per-channel int8 weight quantisation for linear layers.

Each output column of a (in, out) weight matrix gets its own float scale, so
one large column does not waste precision on the others.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np


class QuantizedWeight(NamedTuple):
    """int8 weights plus one float32 scale per output column."""

    q: np.ndarray  # int8, shape (in, out)
    scale: np.ndarray  # float32, shape (out,)


def quantize_per_channel(w: np.ndarray) -> QuantizedWeight:
    """Quantise a (in, out) float matrix to int8 with per-column scales.

    All-zero columns get scale 1.0 so they quantise to zero without dividing
    by zero.
    """
    amax = np.max(np.abs(w), axis=0)
    scale = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(w / scale), -127, 127).astype(np.int8)
    return QuantizedWeight(q=q, scale=scale)


def dequantize(qw: QuantizedWeight) -> np.ndarray:
    """Reconstruct the float32 matrix from a :class:`QuantizedWeight`."""
    return qw.q.astype(np.float32) * qw.scale
