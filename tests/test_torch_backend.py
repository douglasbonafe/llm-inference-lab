"""PyTorch backend: parity with NumPy and a working training loop."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from inference_lab.torch_backend import TorchDecoder, train_steps  # noqa: E402


def test_torch_matches_numpy_forward(model):
    tokens = [7, 2, 9, 4, 1, 3]
    net = TorchDecoder.from_numpy(model)
    np.testing.assert_allclose(
        net.logits(tokens), model.forward(tokens), rtol=1e-4, atol=1e-4
    )


def test_int8_weights_load_as_dense_float(model):
    net = TorchDecoder.from_numpy(model.quantized())
    assert net.blocks[0].wq.dtype == torch.float32


def test_training_reduces_loss(model):
    net = TorchDecoder.from_numpy(model)
    sequence = [5, 11, 5, 11, 5, 11, 5, 11, 5, 11]
    losses = train_steps(net, sequence, steps=30, lr=1e-2)
    assert losses[-1] < losses[0]
