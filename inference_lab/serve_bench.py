"""Client-side latency probe for OpenAI-compatible completion servers.

vLLM, SGLang and llama.cpp's ``llama-server`` all expose ``POST /v1/completions``.
This module uses only the standard library, so you can point it at whichever
server you run. The servers themselves are not started by this project.

Example (after starting a server on port 8000)::

    python -m inference_lab.serve_bench --url http://localhost:8000 \\
        --prompt "Explain the KV cache" --max-tokens 64 --requests 20
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
from dataclasses import dataclass


@dataclass(frozen=True)
class ProbeResult:
    """Latency and output size of one completion request."""

    latency_s: float
    completion_tokens: int

    @property
    def tokens_per_s(self) -> float:
        """Generated tokens per second for this request."""
        return self.completion_tokens / self.latency_s if self.latency_s > 0 else 0.0


def probe_completion(
    base_url: str,
    prompt: str,
    max_tokens: int,
    model: str | None = None,
    timeout: float = 60.0,
) -> ProbeResult:
    """Send one greedy completion request and time it.

    Token counts come from the server's ``usage`` field when present; otherwise
    the whitespace word count is used as a rough stand-in.
    """
    body: dict[str, object] = {
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    if model is not None:
        body["model"] = model
    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read())
    latency = time.perf_counter() - start

    text = payload["choices"][0]["text"]
    usage = payload.get("usage") or {}
    tokens = int(usage.get("completion_tokens", len(text.split())))
    return ProbeResult(latency_s=latency, completion_tokens=tokens)


def summarize(results: list[ProbeResult]) -> dict[str, float | int]:
    """Median and tail latency plus mean throughput over a set of probes."""
    if not results:
        raise ValueError("no results to summarise")
    latencies = sorted(r.latency_s for r in results)
    p95_index = min(len(latencies) - 1, round(0.95 * (len(latencies) - 1)))
    return {
        "requests": len(results),
        "p50_latency_s": statistics.median(latencies),
        "p95_latency_s": latencies[p95_index],
        "mean_tokens_per_s": statistics.fmean(r.tokens_per_s for r in results),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI: run repeated probes against a running server and print a summary."""
    parser = argparse.ArgumentParser(prog="inference_lab.serve_bench")
    parser.add_argument("--url", required=True, help="server base URL")
    parser.add_argument("--prompt", default="Explain the KV cache in one paragraph.")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--requests", type=int, default=10)
    parser.add_argument("--model", default=None, help="model name the server expects")
    args = parser.parse_args(argv)

    results = [
        probe_completion(args.url, args.prompt, args.max_tokens, args.model)
        for _ in range(args.requests)
    ]
    print(json.dumps(summarize(results), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
