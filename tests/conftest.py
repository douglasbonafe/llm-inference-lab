"""Shared fixtures: deterministic random inputs and a small seeded model."""

import numpy as np
import pytest

from inference_lab.model import ModelConfig, TinyDecoder


@pytest.fixture
def rng() -> np.random.Generator:
    """Seeded generator so every test sees the same random data."""
    return np.random.default_rng(1234)


@pytest.fixture
def qkv(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Queries, keys and values with shape (3 heads, 19 tokens, 8 dims)."""
    shape = (3, 19, 8)
    return tuple(rng.standard_normal(shape).astype(np.float32) for _ in range(3))


@pytest.fixture(scope="session")
def small_cfg() -> ModelConfig:
    """A model small enough for every backend to run in well under a second."""
    return ModelConfig(
        vocab_size=50,
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        max_seq_len=64,
        seed=3,
    )


@pytest.fixture(scope="session")
def model(small_cfg: ModelConfig) -> TinyDecoder:
    """Shared read-only model. Tests must not mutate its weights."""
    return TinyDecoder(small_cfg)
