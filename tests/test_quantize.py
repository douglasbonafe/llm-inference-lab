"""Per-channel int8 quantisation: error bounds and model-level impact."""

import numpy as np

from inference_lab.model import linear
from inference_lab.quantize import QuantizedWeight, dequantize, quantize_per_channel


def test_roundtrip_error_is_within_half_a_step(rng):
    w = rng.standard_normal((16, 8)).astype(np.float32)
    qw = quantize_per_channel(w)
    assert qw.q.dtype == np.int8
    assert qw.scale.shape == (8,)
    err = np.abs(w - dequantize(qw))
    assert np.all(err <= qw.scale[None, :] / 2 + 1e-6)


def test_zero_column_is_safe():
    w = np.zeros((4, 3), dtype=np.float32)
    w[:, 1] = 1.0
    qw = quantize_per_channel(w)
    assert np.all(np.isfinite(qw.scale))
    np.testing.assert_allclose(dequantize(qw), w, atol=1e-6)


def test_quantized_linear_matches_dequantized_matmul(rng):
    x = rng.standard_normal((5, 16)).astype(np.float32)
    qw = quantize_per_channel(rng.standard_normal((16, 8)).astype(np.float32))
    np.testing.assert_allclose(linear(x, qw), x @ dequantize(qw), rtol=1e-4, atol=1e-4)


def test_quantized_model_logits_stay_close(model):
    tokens = [1, 2, 3, 4, 5]
    full = model.forward(tokens)
    quant = model.quantized().forward(tokens)
    rel = np.linalg.norm(quant - full) / np.linalg.norm(full)
    assert rel < 0.05


def test_only_linear_weights_are_quantized(model):
    qm = model.quantized()
    assert isinstance(qm.layers[0]["wq"], QuantizedWeight)
    assert qm.layers[0]["wq"].q.dtype == np.int8
    assert qm.layers[0]["g1"].dtype == np.float32
