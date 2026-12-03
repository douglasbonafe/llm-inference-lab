"""Serving probe: tested against a stub OpenAI-style server, no GPU needed."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from inference_lab.serve_bench import ProbeResult, main, probe_completion, summarize


class _StubHandler(BaseHTTPRequestHandler):
    """Answers POST /v1/completions with a fixed five-word completion."""

    def do_POST(self):  # noqa: N802 (http.server naming)
        length = int(self.headers["Content-Length"])
        request = json.loads(self.rfile.read(length))
        body = {
            "choices": [{"text": " one two three four five"}],
            "usage": {"completion_tokens": request["max_tokens"]},
        }
        payload = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):  # silence request logging
        pass


@pytest.fixture
def stub_url():
    """Run the stub server on a free local port for the duration of a test."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_probe_reads_usage_and_times_request(stub_url):
    result = probe_completion(stub_url, "hello", max_tokens=8)
    assert result.completion_tokens == 8
    assert result.latency_s > 0


def test_summary_aggregates_results():
    results = [ProbeResult(0.5, 10), ProbeResult(1.0, 10), ProbeResult(2.0, 10)]
    stats = summarize(results)
    assert stats["requests"] == 3
    assert stats["p50_latency_s"] == 1.0
    assert stats["mean_tokens_per_s"] == pytest.approx((20 + 10 + 5) / 3)


def test_summary_rejects_empty_input():
    with pytest.raises(ValueError):
        summarize([])


class _NoUsageHandler(_StubHandler):
    """Same stub, but without a ``usage`` field (some servers omit it)."""

    def do_POST(self):  # noqa: N802
        self.rfile.read(int(self.headers["Content-Length"]))
        payload = json.dumps({"choices": [{"text": " a b c"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def test_probe_falls_back_to_word_count_without_usage():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _NoUsageHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        assert probe_completion(url, "hi", max_tokens=8).completion_tokens == 3
    finally:
        server.shutdown()
        server.server_close()


def test_p95_picks_tail_latency():
    results = [ProbeResult(float(i), 1) for i in range(1, 21)]
    assert summarize(results)["p95_latency_s"] == 19.0


def test_cli_prints_summary(stub_url, capsys):
    assert main(["--url", stub_url, "--requests", "3", "--max-tokens", "4"]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["requests"] == 3
    assert stats["p50_latency_s"] > 0
