"""How much does the app itself cost under concurrent questions? A local test with a fake model.

Usage: python -m evals.load_test [--out evals/results/load-local.json]

The server is the real app on localhost, with real dense retrieval over the committed
vectors and a fake model that waits as long as the real one does. So the figures show the
app's own overhead and its thread limit on this machine. They say nothing about the free
host's CPU, the network to the vector store, or the model provider's rate limits, which are
the real ceiling. Never point this at the public server.
"""

from __future__ import annotations

import argparse
import contextlib
import http.client
import json
import math
import os
import platform
import socket
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
# Taken from a live log line (2026-12-11): about 0.7 s to the first token after retrieval, 0.4 s of streaming.
FIRST_TOKEN_SECONDS, STREAM_SECONDS, PIECES = 0.7, 0.4, 40
LEVELS = (1, 8, 32, 64)


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q / 100 * len(ordered)) - 1)] if ordered else 0


def _ask(address: tuple[str, int], question: str) -> tuple[str, float, float]:
    """(outcome, ms to the first token, ms in total). The outcome is "ok", a status or an error type."""
    began, first = time.perf_counter(), 0.0
    connection = http.client.HTTPConnection(*address, timeout=120)
    try:
        connection.request("POST", "/query", json.dumps({"question": question}), {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            response.read()
            return str(response.status), 0, 0
        last = ""
        for line in response:
            if line.startswith(b"data: "):
                last = json.loads(line[6:])["type"]
                if last == "token" and not first:
                    first = (time.perf_counter() - began) * 1000
        return "ok" if last == "done" else f"ended with {last or 'nothing'}", first, (time.perf_counter() - began) * 1000
    except (OSError, http.client.HTTPException) as e:
        return type(e).__name__, 0, 0
    finally:
        connection.close()


def run_load(url: str, questions: list[str], *, requests: int, concurrency: int) -> dict:
    parts = urlsplit(url)
    address = (parts.hostname, parts.port)
    began = time.perf_counter()
    with ThreadPoolExecutor(concurrency) as pool:
        done = list(pool.map(lambda n: _ask(address, questions[n % len(questions)]), range(requests)))
    seconds = time.perf_counter() - began
    good = [d for d in done if d[0] == "ok"]
    return {
        "concurrency": concurrency,
        "requests": requests,
        "ok": len(good),
        "failed": dict(Counter(d[0] for d in done if d[0] != "ok")),
        "requests_per_second": round(len(good) / seconds, 1),
        **{f"{name}_p{q}": round(percentile([d[i] for d in good], q))
           for i, name in ((1, "first_token_ms"), (2, "total_ms")) for q in (50, 95)},
    }


@contextlib.contextmanager
def serving(app):
    """Run `app` on a free localhost port for the length of the block."""
    import uvicorn

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", access_log=False))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        while not server.started:
            if not thread.is_alive():
                raise RuntimeError("the local server did not start")
            time.sleep(0.05)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)


class SlowFakeLLM:
    def stream(self, messages):
        time.sleep(FIRST_TOKEN_SECONDS)
        for _ in range(PIECES):
            yield "word "
            time.sleep(STREAM_SECONDS / PIECES)
        yield "[1]."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.load_test", description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--requests", type=int, default=128, help="requests at each concurrency level")
    args = parser.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "1")  # as in the image

    from backend.app import create_app
    from evals.golden.schema import read_items
    from rag.bm25 import BM25Index
    from rag.build_chunks import read_chunks
    from rag.config import Settings
    from rag.dense import DenseIndex
    from rag.embed import Embedder
    from rag.hybrid import HybridRetriever

    chunks = read_chunks(ROOT / "data" / "chunks.jsonl")
    dense = DenseIndex.load(ROOT / "data" / "dense", chunks)
    retriever = HybridRetriever(BM25Index.build(chunks), dense, lambda: Embedder(cache_dir=str(ROOT / "models")), fuse=False)
    retriever.load()
    if retriever.status()["retrieval"] != "dense":
        print(f"dense retrieval is not ready: {retriever.status()}", file=sys.stderr)
        return 1
    unlimited = replace(Settings(), per_ip_per_minute=10**6, per_ip_per_day=10**6, daily_cap=10**6)
    questions = [i.question for i in read_items(ROOT / "evals" / "golden" / "v0" / "items.jsonl")]
    with serving(create_app(unlimited, retriever, SlowFakeLLM())) as url:
        run_load(url, questions, requests=8, concurrency=4)  # warm up
        rows = [run_load(url, questions, requests=args.requests, concurrency=c) for c in LEVELS]
    result = {"machine": f"{platform.system()} {platform.machine()}, {os.cpu_count()} logical CPUs",
              "fake_model_seconds": {"first_token": FIRST_TOKEN_SECONDS, "streaming": STREAM_SECONDS},
              "retrieval": "dense (bge-small, committed vectors)", "levels": rows}
    print(json.dumps(result, indent=2))
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
