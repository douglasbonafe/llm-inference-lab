# LLM Inference Lab

> **Demo project, demo pipeline.** This repository is a portfolio demo, so its CI is a demo too. To save GitHub Actions minutes it does not run on every push or pull request: it runs on a schedule, on the 1st and 16th of each month (about every 15 days), and on demand from the Actions tab. To use it as a real gate, add `push` and `pull_request` triggers back to the workflow. GitHub pauses scheduled workflows after 60 days without repository activity; re-enable them from the Actions tab.

A small decoder-only transformer, built from scratch in NumPy and then re-implemented
in PyTorch and JAX, used to study the parts of LLM inference that matter in
production: KV-cached decoding, attention kernels, int8 weights, numerical parity
across backends, a tokenizer pipeline, and a serving-latency probe.

The scenario: you are about to ship an optimised decode path (KV cache, a blockwise
attention kernel, int8 weights) and need proof that it computes the same thing as the
slow, obviously-correct version. Every fast path is checked against a slower reference,
`python -m inference_lab` exits non-zero if any check drifts outside its tolerance, and
CI runs that gate twice: once on the real kernels, where it must pass, and once on two
deliberately broken kernels, where it must fail.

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
| Fault kernels | `inference_lab/faults.py` | Two realistic attention bugs (causal mask off by one; online softmax without the rescale step) used to prove the gate catches them. |

## Results

One run of `python -m inference_lab --out results/benchmark.json` on a CPU-only WSL2
machine, seed 0, model with `d_model=64`, 2 layers,
4 heads, vocab 256. The correctness numbers are deterministic up to float rounding;
the timings are from one machine that was shared with other jobs and will differ on
yours (a run under heavier load gave 1,900 tokens/s). CI checks
correctness only, never timings.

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

- Greedy decoding, 32-token prompt, 64 new tokens: **~3,400 tokens/s with the KV cache**,
  **8.2x faster** than recomputing the full prefix at every step.
- Attention at T=512 (4 heads, head dim 16): blockwise **9.0 ms** vs. reference **15.5 ms**.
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
python -m pytest                  # 59 tests, about 30 s on CPU
python -m flake8 && python -m black --check .
python -m inference_lab --out results/benchmark.json   # exit 0 = all checks pass

# The same gate with a broken kernel swapped in: exits 1 and names the failed checks
python -m inference_lab --kernel fault-missing-rescale > /dev/null
```

`requirements.txt` pins every package; torch comes from the PyTorch CPU wheel index,
so no CUDA libraries are downloaded. Nothing else is downloaded at run time: the
model weights are random and seeded, and the tokenizer is trained locally on a
nine-sentence corpus.

## Tests and CI

GitHub Actions (`.github/workflows/ci.yml`) runs on the 1st and 16th of each month and on demand, CPU only, Python 3.12, no secrets: flake8 and black, the pytest suite, the
correctness gate on the real kernels, and the gate with each `fault-*` kernel, which
must exit non-zero. The JSON report is uploaded as a build artifact.

What the tests compare against, so a passing test means something:

- Attention: a plain-Python, one-query-at-a-time softmax loop written in the test,
  PyTorch's `scaled_dot_product_attention`, and the naive kernel. A single decode
  step at position T-1 must equal the last row of a full prefill.
- KV cache: logits from cached, chunked decoding must equal full recomputation;
  greedy tokens must be identical; the cache refuses to overflow.
- int8: round-trip error within half a quantisation step per column, zero columns,
  and model logits within 5% relative error; weight bytes are checked against a
  count derived from the layer shapes.
- Backends: PyTorch and JAX logits must match NumPy within 1e-4 for fp32 and int8 weights.
- The gate itself: it passes on `reference` and `blockwise`, fails on each fault kernel,
  treats NaN as a failure, and the CLI exit code follows.
- Serving probe: tested against an in-process stub of `/v1/completions`, with and
  without a `usage` field.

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
