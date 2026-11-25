# LLM Inference Lab

A small decoder-only transformer, built from scratch in NumPy and then re-implemented
in PyTorch and JAX, used to study the parts of LLM inference that matter in
production: KV-cached decoding, attention kernels, int8 weights, numerical parity
across backends, a tokenizer pipeline, and a serving-latency probe.

Every fast path is checked against a slower reference, and `python -m inference_lab`
exits non-zero if any check drifts outside its tolerance.

## What is in it

| Area | Where | What it shows |
|---|---|---|
| Attention kernels | `inference_lab/attention.py` | Naive reference vs. blockwise online-softmax (FlashAttention-style running max/sum). Stable softmax checked against SciPy. |
| KV cache | `inference_lab/model.py` | Pre-allocated per-layer cache; cached decoding produces the same logits and tokens as full recomputation. |
| int8 quantisation | `inference_lab/quantize.py` | Per-channel symmetric int8 for linear layers, with error bounds and a zero-column edge case. |
| NumPy backend | `inference_lab/model.py` | Reference implementation; learned positions, RMSNorm, GELU, tied embeddings. |
| PyTorch backend | `inference_lab/torch_backend.py` | Same weights in `nn.Module`; uses `scaled_dot_product_attention`; Adam training loop. |
| JAX backend | `inference_lab/jax_backend.py` | `jax.jit`-compiled forward pass matching NumPy. |
| Tokenizer pipeline | `inference_lab/text.py` | Byte-level BPE trained locally with `tokenizers`, wrapped as a `transformers` fast tokenizer, feeding the decoder. |
| Serving probe | `inference_lab/serve_bench.py` | Stdlib client for OpenAI-compatible `/v1/completions` endpoints (vLLM, SGLang, llama.cpp `llama-server`). |
| Benchmark CLI | `inference_lab/bench.py` | Correctness gate, timing, memory, JSON report. |

## Results

Measured on this repo's CPU-only WSL2 machine, seed 0, model with `d_model=64`,
2 layers, 4 heads, vocab 256 (`results/benchmark.json`, produced by the command below).

**Correctness (all within tolerance):**

| Check | Max abs / rel diff | Tolerance |
|---|---|---|
| Blockwise vs. reference attention | 6.7e-16 | 1e-4 |
| KV-cached vs. full-sequence logits | 4.0e-7 | 1e-4 |
| PyTorch vs. NumPy logits | 9.0e-7 | 1e-4 |
| JAX vs. NumPy logits | 6.8e-7 | 1e-4 |
| int8 weights vs. fp32 logits (relative) | 1.1% | 5% |
| Cached vs. uncached greedy tokens | identical | required |

**Performance:**

- Greedy decoding, 32-token prompt, 64 new tokens: **~3,300 tokens/s with the KV cache**,
  **7.7x faster** than recomputing the full prefix at every step.
- Attention at T=512 (4 heads, head dim 16): blockwise **8.8 ms** vs. reference **15.8 ms**.
  At T=128 the two are about even, which is expected: the blockwise loop pays Python
  overhead that only amortises on longer sequences.
- Weight memory: **525 KB fp32 → 235 KB** with int8 linear layers. Embeddings stay fp32,
  so the saving is smaller than 4x at this size.
- PyTorch training sanity check: next-token loss falls from **5.72 to 0.016** in 20 Adam
  steps on one 24-token sequence (a memorisation check, not a generalisation result).

## Run it

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt   # pins torch CPU wheels via the PyTorch index
python -m pytest                  # 39 tests
python -m flake8 && python -m black --check .
python -m inference_lab --out results/benchmark.json   # exit 0 = all checks pass
```

Probe a running server (not started by this repo):

```bash
# vLLM:       vllm serve <model> --port 8000
# SGLang:     python -m sglang.launch_server --model-path <model> --port 30000
# llama.cpp:  llama-server -m model.gguf --port 8080
python -m inference_lab.serve_bench --url http://localhost:8000 --requests 20
```

## Design decisions

- **Blockwise attention is the default kernel.** It never builds the full (T, T) score
  matrix. The `reference` kernel stays in the code as the oracle every test compares to.
- **Per-channel int8, scale applied after the matmul.** Because scales are per output
  column, `(x @ q) * scale` equals `x @ (q * scale)`, which is how int8 GEMM kernels
  are usually organised.
- **One seeded model, three backends.** Identical weights make parity tests exact
  rather than statistical.
- **Standard library for the serving probe.** It adds no dependency to talk to any
  OpenAI-compatible server.

## Not covered (deliberately)

- **vLLM, SGLang and llama.cpp are not installed or benchmarked here.** This machine has
  no GPU and no C++ toolchain. `serve_bench` is tested against a stub server, and the
  commands above are the documented way to point it at the real engines. I have not
  measured those engines.
- Batching, continuous batching, paged KV memory, and speculative decoding.
- CUDA or Triton kernels. The JAX path runs on CPU here; the same code runs on GPU
  with a CUDA-enabled `jaxlib`, but that was not tested.
- Real pretrained weights. Models are random and seeded, so the outputs are gibberish;
  the point is the machinery around them.
- Large-scale training. `train_steps` is a loop over one sequence, meant as a gradient
  sanity check.
- Speed tuning of the NumPy and blockwise paths beyond what is needed to show trade-offs.
