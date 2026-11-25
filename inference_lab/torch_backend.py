"""PyTorch backend: the same decoder as :mod:`inference_lab.model`, but trainable.

Weights are copied from a :class:`TinyDecoder`, so the NumPy and PyTorch
forward passes can be compared directly. Attention uses
``torch.nn.functional.scaled_dot_product_attention``, which is the library
kernel the NumPy kernels are checked against.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .model import ModelConfig, TinyDecoder
from .quantize import QuantizedWeight, dequantize

BLOCK_KEYS = ("wq", "wk", "wv", "wo", "w1", "w2", "g1", "g2")


def _dense(w: np.ndarray | QuantizedWeight) -> np.ndarray:
    """Return a float32 matrix, dequantising int8 weights first."""
    return dequantize(w) if isinstance(w, QuantizedWeight) else w


def _rms_norm(x: torch.Tensor, gain: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Root-mean-square norm over the last axis."""
    return x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + eps) * gain


class _Block(nn.Module):
    """One pre-norm transformer block (causal self-attention + MLP)."""

    def __init__(self, cfg: ModelConfig) -> None:
        """Allocate parameters; values are filled in by ``from_numpy``."""
        super().__init__()
        d, f = cfg.d_model, cfg.d_ff
        self.n_heads = cfg.n_heads
        self.wq = nn.Parameter(torch.zeros(d, d))
        self.wk = nn.Parameter(torch.zeros(d, d))
        self.wv = nn.Parameter(torch.zeros(d, d))
        self.wo = nn.Parameter(torch.zeros(d, d))
        self.w1 = nn.Parameter(torch.zeros(d, f))
        self.w2 = nn.Parameter(torch.zeros(f, d))
        self.g1 = nn.Parameter(torch.ones(d))
        self.g2 = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the block to a (T, D) sequence."""
        t, d = x.shape

        def heads(y: torch.Tensor) -> torch.Tensor:
            return y.reshape(t, self.n_heads, -1).transpose(0, 1)

        h = _rms_norm(x, self.g1)
        q, k, v = heads(h @ self.wq), heads(h @ self.wk), heads(h @ self.wv)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + a.transpose(0, 1).reshape(t, d) @ self.wo

        h = _rms_norm(x, self.g2)
        return x + F.gelu(h @ self.w1, approximate="tanh") @ self.w2


class TorchDecoder(nn.Module):
    """Trainable PyTorch twin of :class:`TinyDecoder` (no KV cache)."""

    def __init__(self, cfg: ModelConfig) -> None:
        """Allocate an uninitialised decoder with the shapes from ``cfg``."""
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Parameter(torch.zeros(cfg.vocab_size, cfg.d_model))
        self.pos_emb = nn.Parameter(torch.zeros(cfg.max_seq_len, cfg.d_model))
        self.final_gain = nn.Parameter(torch.ones(cfg.d_model))
        self.blocks = nn.ModuleList(_Block(cfg) for _ in range(cfg.n_layers))

    @classmethod
    def from_numpy(cls, src: TinyDecoder) -> TorchDecoder:
        """Copy every weight from a NumPy model (int8 weights are dequantised)."""
        net = cls(src.cfg)
        with torch.no_grad():
            net.tok_emb.copy_(torch.from_numpy(src.tok_emb))
            net.pos_emb.copy_(torch.from_numpy(src.pos_emb))
            net.final_gain.copy_(torch.from_numpy(src.final_gain))
            for block, layer in zip(net.blocks, src.layers):
                for key in BLOCK_KEYS:
                    weight = np.ascontiguousarray(_dense(layer[key]))
                    getattr(block, key).copy_(torch.from_numpy(weight))
        return net

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """Map (T,) token ids to (T, vocab) logits."""
        t = ids.shape[0]
        x = self.tok_emb[ids] + self.pos_emb[:t]
        for block in self.blocks:
            x = block(x)
        return _rms_norm(x, self.final_gain) @ self.tok_emb.T

    def logits(self, tokens: list[int] | np.ndarray) -> np.ndarray:
        """Inference helper: NumPy logits for a token sequence."""
        ids = torch.as_tensor(np.asarray(tokens, dtype=np.int64).reshape(-1))
        with torch.no_grad():
            return self(ids).numpy()


def train_steps(
    net: TorchDecoder, tokens: list[int], steps: int, lr: float = 1e-2
) -> list[float]:
    """Fit next-token prediction on one sequence with Adam.

    Returns the loss before each optimiser step.
    """
    ids = torch.as_tensor(tokens, dtype=torch.long)
    optimiser = torch.optim.Adam(net.parameters(), lr=lr)
    losses: list[float] = []
    net.train()
    for _ in range(steps):
        optimiser.zero_grad()
        loss = F.cross_entropy(net(ids[:-1]), ids[1:])
        loss.backward()
        optimiser.step()
        losses.append(float(loss.detach()))
    return losses
