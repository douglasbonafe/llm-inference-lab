"""NumPy decoder: KV-cached decoding must match full recomputation."""

import numpy as np
import pytest

from inference_lab.model import ModelConfig


def test_cached_logits_match_full_forward(model):
    tokens = [1, 5, 9, 2, 7, 3, 8]
    full = model.forward(tokens)
    cache = model.new_cache()
    head = model.forward(tokens[:4], cache)
    tail = model.forward(tokens[4:], cache)
    np.testing.assert_allclose(head, full[:4], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(tail, full[4:], rtol=1e-4, atol=1e-5)
    assert cache.length == len(tokens)


def test_reference_and_blockwise_forward_agree(model):
    tokens = [3, 1, 4, 1, 5, 9, 2, 6]
    np.testing.assert_allclose(
        model.forward(tokens, attention="reference"),
        model.forward(tokens, attention="blockwise", block_size=3),
        rtol=1e-4,
        atol=1e-5,
    )


def test_cached_generation_matches_uncached(model):
    prompt = [4, 8, 15]
    assert model.generate(prompt, 10, use_cache=True) == model.generate(
        prompt, 10, use_cache=False
    )


def test_rejects_sequence_beyond_max_len(model):
    with pytest.raises(ValueError):
        model.forward([1] * 65)


def test_unknown_kernel_raises(model):
    with pytest.raises(ValueError):
        model.forward([1, 2], attention="flash")


def test_config_rejects_bad_head_split():
    with pytest.raises(ValueError):
        ModelConfig(d_model=10, n_heads=4)


def test_cache_refuses_to_overflow(model):
    cache = model.new_cache()
    model.forward([i % 50 for i in range(60)], cache)
    with pytest.raises(ValueError):
        model.forward([1, 2, 3, 4, 5], cache)
    assert cache.length == 60


def test_cache_holds_keys_of_processed_tokens_only(model):
    cache = model.new_cache()
    model.forward([3, 1, 4], cache)
    assert np.any(cache.k[0, :, :3] != 0)
    assert np.all(cache.k[:, :, 3:] == 0)
