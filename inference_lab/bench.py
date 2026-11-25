"""Correctness checks and benchmarks for the inference lab.

``python -m inference_lab`` prints a JSON report and exits with status 1 when
a correctness check fails, so it can gate CI.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import jax
import numpy as np
import torch

from .attention import blockwise_attention, reference_attention
from .jax_backend import jax_forward
from .model import ModelConfig, TinyDecoder
from .quantize import QuantizedWeight
from .torch_backend import TorchDecoder, train_steps

TOLERANCES = {
    "blockwise_vs_reference_max_abs": 1e-4,
    "kv_cache_vs_full_max_abs": 1e-4,
    "torch_vs_numpy_max_abs": 1e-4,
    "jax_vs_numpy_max_abs": 1e-4,
    "int8_logits_rel_error": 0.05,
}


def weight_bytes(model: TinyDecoder) -> int:
    """Total bytes of weights, embeddings included."""
    total = model.tok_emb.nbytes + model.pos_emb.nbytes + model.final_gain.nbytes
    for layer in model.layers:
        for w in layer.values():
            if isinstance(w, QuantizedWeight):
                total += w.q.nbytes + w.scale.nbytes
            else:
                total += w.nbytes
    return total


def best_time(fn: Callable[[], object], repeats: int) -> float:
    """Fastest wall-clock time, in seconds, over ``repeats`` calls."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return min(times)


def correctness_checks(model: TinyDecoder) -> dict[str, float | bool]:
    """Compare every fast path against its reference counterpart."""
    rng = np.random.default_rng(model.cfg.seed + 1)

    shape = (model.cfg.n_heads, 37, model.cfg.head_dim)
    q, k, v = (rng.standard_normal(shape).astype(np.float32) for _ in range(3))
    kernel_diff = np.max(
        np.abs(blockwise_attention(q, k, v, 0, 8) - reference_attention(q, k, v, 0))
    )

    tokens = [int(t) for t in rng.integers(0, model.cfg.vocab_size, size=24)]
    full = model.forward(tokens)
    cache = model.new_cache()
    stepwise = np.concatenate([model.forward([t], cache) for t in tokens])
    cache_diff = np.max(np.abs(stepwise - full))

    torch_diff = np.max(np.abs(TorchDecoder.from_numpy(model).logits(tokens) - full))
    jax_diff = np.max(np.abs(jax_forward(model, tokens) - full))

    quant_logits = model.quantized().forward(tokens)
    rel_err = np.linalg.norm(quant_logits - full) / np.linalg.norm(full)

    prompt = tokens[:4]
    same = model.generate(prompt, 12, use_cache=True) == model.generate(
        prompt, 12, use_cache=False
    )
    return {
        "blockwise_vs_reference_max_abs": float(kernel_diff),
        "kv_cache_vs_full_max_abs": float(cache_diff),
        "torch_vs_numpy_max_abs": float(torch_diff),
        "jax_vs_numpy_max_abs": float(jax_diff),
        "int8_logits_rel_error": float(rel_err),
        "cached_generation_matches_uncached": bool(same),
    }


def checks_passed(checks: dict[str, float | bool]) -> bool:
    """True when every metric is within its tolerance."""
    within = all(checks[name] <= tol for name, tol in TOLERANCES.items())
    return bool(within and checks["cached_generation_matches_uncached"])


def generation_benchmark(
    model: TinyDecoder, prompt_len: int, new_tokens: int, repeats: int
) -> dict[str, float | int]:
    """Time cached vs uncached greedy decoding, fp32 vs int8 weights."""
    prompt = [i % model.cfg.vocab_size for i in range(prompt_len)]
    quant = model.quantized()
    cached = best_time(lambda: model.generate(prompt, new_tokens, True), repeats)
    uncached = best_time(lambda: model.generate(prompt, new_tokens, False), repeats)
    cached_int8 = best_time(lambda: quant.generate(prompt, new_tokens, True), repeats)
    return {
        "generate_cached_s": cached,
        "generate_uncached_s": uncached,
        "generate_cached_int8_s": cached_int8,
        "cached_tokens_per_s": new_tokens / cached,
        "kv_cache_speedup_x": uncached / cached,
        "weight_bytes_fp32": weight_bytes(model),
        "weight_bytes_int8": weight_bytes(quant),
    }


def attention_benchmark(cfg: ModelConfig, repeats: int) -> dict[str, dict[str, float]]:
    """Time the two attention kernels at a few sequence lengths."""
    rng = np.random.default_rng(0)
    results: dict[str, dict[str, float]] = {}
    for t in (128, 512):
        shape = (cfg.n_heads, t, cfg.head_dim)
        q, k, v = (rng.standard_normal(shape).astype(np.float32) for _ in range(3))
        results[f"T={t}"] = {
            "reference_s": best_time(lambda: reference_attention(q, k, v, 0), repeats),
            "blockwise_s": best_time(
                lambda: blockwise_attention(q, k, v, 0, 64), repeats
            ),
        }
    return results


def build_report(
    cfg: ModelConfig, prompt_len: int, new_tokens: int, repeats: int
) -> dict[str, object]:
    """Assemble the full JSON-serialisable report."""
    model = TinyDecoder(cfg)
    checks = correctness_checks(model)
    train_seq = [i % cfg.vocab_size for i in range(24)]
    losses = train_steps(TorchDecoder.from_numpy(model), train_seq, steps=20)
    return {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "jax": jax.__version__,
            "platform": platform.platform(),
        },
        "config": asdict(cfg),
        "correctness": checks,
        "correctness_passed": checks_passed(checks),
        "generation": generation_benchmark(model, prompt_len, new_tokens, repeats),
        "attention": attention_benchmark(cfg, repeats),
        "torch_training": {"loss_start": losses[0], "loss_end": losses[-1]},
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns 0 when all correctness checks pass."""
    parser = argparse.ArgumentParser(
        prog="inference_lab", description="Inference correctness and benchmark report."
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prompt-len", type=int, default=32)
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--out", type=Path, help="also write the JSON report here")
    args = parser.parse_args(argv)

    if args.prompt_len + args.new_tokens > args.max_seq_len:
        parser.error("prompt-len + new-tokens must not exceed max-seq-len")
    if args.prompt_len < 4 or args.new_tokens < 1:
        parser.error("prompt-len must be >= 4 and new-tokens must be >= 1")

    cfg = ModelConfig(max_seq_len=args.max_seq_len, seed=args.seed)
    report = build_report(cfg, args.prompt_len, args.new_tokens, args.repeats)
    text = json.dumps(report, indent=2)
    print(text)
    if args.out is not None:
        args.out.write_text(text + "\n")
    return 0 if report["correctness_passed"] else 1
