"""Reproducible OpenAI-compatible SSE streaming benchmarker with SHA-256 manifest."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
from http.server import BaseHTTPRequestHandler, HTTPServer
import hashlib
import json
import math
import threading
import time
from typing import List, Optional
import urllib.request


@dataclass(frozen=True)
class BenchConfig:
    url: str
    model: str
    prompt: str = "Explain paged attention and asymmetric KV-cache quantization concisely."
    max_tokens: int = 64
    num_requests: int = 4
    concurrency: int = 2
    api_key: Optional[str] = None
    timeout_s: float = 30.0


@dataclass(frozen=True)
class RequestMetrics:
    ttft_ms: float
    total_ms: float
    output_tokens: int
    itl_ms: List[float]


@dataclass(frozen=True)
class BenchResult:
    url: str
    model: str
    num_requests: int
    concurrency: int
    succeeded: int
    failed: int
    ttft_p50_ms: float
    ttft_p95_ms: float
    itl_p50_ms: float
    itl_p95_ms: float
    itl_p99_ms: float
    total_output_tokens: int
    throughput_tok_s: float
    wall_time_s: float
    manifest_sha256: str

    def to_dict(self) -> dict:
        return asdict(self)


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(s[int(k)])
    return float(s[f] * (c - k) + s[c] * (k - f))


def _single_sse_request(cfg: BenchConfig) -> RequestMetrics:
    payload = json.dumps({
        "model": cfg.model,
        "messages": [{"role": "user", "content": cfg.prompt}],
        "max_tokens": cfg.max_tokens,
        "stream": True,
    }).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"

    req = urllib.request.Request(cfg.url, data=payload, headers=headers, method="POST")
    t_start = time.perf_counter()
    t_first: Optional[float] = None
    t_prev: Optional[float] = None
    itl_ms: List[float] = []
    tokens = 0

    with urllib.request.urlopen(req, timeout=cfg.timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            content = delta.get("content")
            if content:
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                elif t_prev is not None:
                    itl_ms.append((now - t_prev) * 1000.0)
                t_prev = now
                tokens += 1

    t_end = time.perf_counter()
    ttft_ms = ((t_first - t_start) * 1000.0) if t_first is not None else ((t_end - t_start) * 1000.0)
    total_ms = (t_end - t_start) * 1000.0
    return RequestMetrics(ttft_ms=ttft_ms, total_ms=total_ms, output_tokens=tokens, itl_ms=itl_ms)


def run_benchmark(cfg: BenchConfig) -> BenchResult:
    """Execute concurrent OpenAI-compatible streaming benchmark and emit SHA-256 manifest."""
    if cfg.num_requests <= 0 or cfg.concurrency <= 0:
        raise ValueError("num_requests and concurrency must be > 0")

    t0 = time.perf_counter()
    results: List[RequestMetrics] = []
    failed = 0
    with ThreadPoolExecutor(max_workers=cfg.concurrency) as ex:
        futs = [ex.submit(_single_sse_request, cfg) for _ in range(cfg.num_requests)]
        for f in futs:
            try:
                results.append(f.result())
            except Exception:
                failed += 1
    wall_s = max(1e-6, time.perf_counter() - t0)

    ttfts = [r.ttft_ms for r in results]
    all_itls = [x for r in results for x in r.itl_ms]
    total_toks = sum(r.output_tokens for r in results)

    summary = {
        "url": cfg.url,
        "model": cfg.model,
        "num_requests": cfg.num_requests,
        "concurrency": cfg.concurrency,
        "succeeded": len(results),
        "failed": failed,
        "ttft_p50_ms": round(percentile(ttfts, 50), 3),
        "ttft_p95_ms": round(percentile(ttfts, 95), 3),
        "itl_p50_ms": round(percentile(all_itls, 50), 3),
        "itl_p95_ms": round(percentile(all_itls, 95), 3),
        "itl_p99_ms": round(percentile(all_itls, 99), 3),
        "total_output_tokens": total_toks,
        "throughput_tok_s": round(total_toks / wall_s, 2),
        "wall_time_s": round(wall_s, 4),
    }
    canonical = json.dumps(summary, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest_sha256 = hashlib.sha256(canonical).hexdigest()
    return BenchResult(**summary, manifest_sha256=manifest_sha256)


def run_mock_benchmark(
    num_requests: int = 4,
    concurrency: int = 2,
    tokens_per_req: int = 12,
    token_delay_s: float = 0.005,
) -> BenchResult:
    """Spin up an in-process OpenAI SSE mock server and run a full end-to-end benchmark."""

    class _MockSSEHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            for i in range(tokens_per_req):
                chunk = {
                    "id": f"chatcmpl-mock-{i}",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": f"tok{i} "}}],
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                self.wfile.flush()
                if token_delay_s > 0:
                    time.sleep(token_delay_s)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def log_message(self, format, *args):
            return

    server = HTTPServer(("127.0.0.1", 0), _MockSSEHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        cfg = BenchConfig(
            url=f"http://127.0.0.1:{port}/v1/chat/completions",
            model="mock-llm",
            max_tokens=tokens_per_req,
            num_requests=num_requests,
            concurrency=concurrency,
        )
        return run_benchmark(cfg)
    finally:
        server.shutdown()
        server.server_close()
