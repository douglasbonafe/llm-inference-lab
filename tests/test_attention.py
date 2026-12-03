"""Attention kernels: blockwise must equal the reference, and both must be stable."""

import math

import numpy as np
import pytest
from scipy.special import softmax

from inference_lab.attention import (
    blockwise_attention,
    reference_attention,
    stable_softmax,
)


@pytest.mark.parametrize("block_size", [1, 4, 7, 64])
@pytest.mark.parametrize("offset", [None, 0, 5])
def test_blockwise_matches_reference(qkv, block_size, offset):
    q, k, v = qkv
    np.testing.assert_allclose(
        blockwise_attention(q, k, v, offset, block_size),
        reference_attention(q, k, v, offset),
        rtol=1e-5,
        atol=1e-5,
    )


def test_blockwise_survives_large_scores(rng):
    q, k, v = (
        rng.standard_normal((2, 6, 8)).astype(np.float32) * 1e2 for _ in range(3)
    )
    out = blockwise_attention(q, k, v, offset=0, block_size=2)
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(
        out, reference_attention(q, k, v, 0), rtol=1e-3, atol=1e-3
    )


def test_stable_softmax_matches_scipy(rng):
    x = rng.standard_normal((4, 9)) * 50
    np.testing.assert_allclose(
        stable_softmax(x), softmax(x, axis=-1), rtol=1e-10, atol=1e-12
    )


def test_stable_softmax_survives_huge_logits():
    p = stable_softmax(np.array([[1e4, 1e4 - 1.0, -1e4]]))
    assert np.all(np.isfinite(p))
    np.testing.assert_allclose(p.sum(axis=-1), 1.0)


def test_first_query_sees_only_first_key(qkv):
    q, k, v = qkv
    out = reference_attention(q, k, v, offset=0)
    np.testing.assert_allclose(out[:, 0], v[:, 0], rtol=1e-5, atol=1e-6)


def test_blockwise_rejects_bad_block_size(qkv):
    q, k, v = qkv
    with pytest.raises(ValueError):
        blockwise_attention(q, k, v, None, 0)


def _loop_attention(q, k, v, offset):
    """Independent oracle: one query at a time, plain Python softmax."""
    n_heads, t_q, d = q.shape
    out = np.zeros_like(q, dtype=np.float64)
    for h in range(n_heads):
        for i in range(t_q):
            last = k.shape[1] - 1 if offset is None else offset + i
            scores = [
                float(np.dot(q[h, i], k[h, j])) / math.sqrt(d)
                for j in range(min(last, k.shape[1] - 1) + 1)
            ]
            m = max(scores)
            weights = [math.exp(s - m) for s in scores]
            total = sum(weights)
            for j, w in enumerate(weights):
                out[h, i] += (w / total) * v[h, j]
    return out


@pytest.mark.parametrize("kernel", ["reference", "blockwise"])
@pytest.mark.parametrize("offset", [None, 0])
def test_kernels_match_loop_oracle(qkv, kernel, offset):
    q, k, v = qkv
    got = (
        reference_attention(q, k, v, offset)
        if kernel == "reference"
        else blockwise_attention(q, k, v, offset, block_size=5)
    )
    np.testing.assert_allclose(got, _loop_attention(q, k, v, offset), atol=1e-5)


def test_decode_step_equals_last_row_of_prefill(qkv):
    """One query at absolute position T-1 must reproduce the last prefill row."""
    q, k, v = qkv
    t = q.shape[1]
    prefill = blockwise_attention(q, k, v, offset=0, block_size=4)
    step = blockwise_attention(q[:, -1:], k, v, offset=t - 1, block_size=4)
    np.testing.assert_allclose(step[:, 0], prefill[:, -1], rtol=1e-5, atol=1e-6)


def test_blockwise_matches_torch_sdpa(qkv):
    torch = pytest.importorskip("torch")
    q, k, v = qkv
    expected = torch.nn.functional.scaled_dot_product_attention(
        *(torch.from_numpy(x) for x in (q, k, v)), is_causal=True
    ).numpy()
    np.testing.assert_allclose(
        blockwise_attention(q, k, v, offset=0, block_size=6),
        expected,
        rtol=1e-5,
        atol=1e-5,
    )
