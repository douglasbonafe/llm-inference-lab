"""JAX backend: jit-compiled forward must match the NumPy model."""

import numpy as np
import pytest

pytest.importorskip("jax")

from inference_lab.jax_backend import jax_forward  # noqa: E402


def test_jax_matches_numpy_forward(model):
    tokens = [7, 2, 9, 4, 1, 3]
    np.testing.assert_allclose(
        jax_forward(model, tokens), model.forward(tokens), rtol=1e-4, atol=1e-4
    )


def test_jax_matches_numpy_on_int8_model(model):
    quant = model.quantized()
    tokens = [0, 10, 20, 30]
    np.testing.assert_allclose(
        jax_forward(quant, tokens), quant.forward(tokens), rtol=1e-4, atol=1e-4
    )
