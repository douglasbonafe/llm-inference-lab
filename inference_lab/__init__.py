"""Inference-engineering lab: attention kernels, KV cache, int8 weights."""

from .attention import blockwise_attention, reference_attention, stable_softmax
from .model import KVCache, ModelConfig, TinyDecoder
from .quantize import QuantizedWeight, dequantize, quantize_per_channel

__version__ = "0.1.0"

__all__ = [
    "KVCache",
    "ModelConfig",
    "QuantizedWeight",
    "TinyDecoder",
    "blockwise_attention",
    "dequantize",
    "quantize_per_channel",
    "reference_attention",
    "stable_softmax",
]
