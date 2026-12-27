#!/usr/bin/env python3
"""Integration tests for vllm_relay.server.gateway (auth, streaming, subprocess, multiprocessing)."""

from __future__ import annotations

__author__     = "Aryanto"
__copyright__  = "Copyright 2026, Masterofray/vllm_relay_kit"
__credits__    = ["aryanto"]
__license__    = "GNU_Public"
__version__    = "1.0.0"
__maintainer__ = "masterofray"
__email__      = "aryanto.dandan@gmail.com"
__status__     = "Development"
__created__    = "2026-12-25"
__modified__   = "2026-12-27"

import json
import os
import socket
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from vllm_relay import GatewayConfig, GatewayProcessManager, create_server, setup_logger

TOKEN = "kilo_test_secret_token_minimum_24_chars"


class FakeUpstream(BaseHTTPRequestHandler):
    """Minimal loopback HTTP mock simulating vLLM OpenAI endpoints."""

    def do_GET(self) -> None:
        if self.path == "/v1/models":
            body = json.dumps({"object": "list", "data": [{"id": "fake-model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    def do_POST(self) -> None:
        if self.path == "/v1/chat/completions":
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode())
            if payload.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"halo"}}]}\n\n')
                self.wfile.write(b"data: [DONE]\n\n")
                return
            body = json.dumps({"choices": [{"message": {"role": "assistant", "content": "halo"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    def log_message(self, *_args) -> None:
        return


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _start_upstream() -> tuple[ThreadingHTTPServer, int]:
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstream)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    return upstream, int(upstream.server_address[1])


def test_gateway_auth_and_proxying() -> None:
    """Gateway enforces auth on API routes and proxies OpenAI/Ollama + SSE streaming."""
    upstream, up_port = _start_upstream()
    cfg = GatewayConfig(
        vllm_host="127.0.0.1",
        vllm_port=up_port,
        gateway_host="127.0.0.1",
        gateway_port=0,
        token=TOKEN,
        vllm_model="fake-model",
    )
    gw = create_server(cfg)
    threading.Thread(target=gw.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{gw.server_address[1]}"
    try:
        # 1. /healthz is unauthenticated
        with urllib.request.urlopen(f"{base}/healthz") as resp:
            assert resp.status == 200

        # 2. /v1/models without token must return 401
        try:
            urllib.request.urlopen(f"{base}/v1/models")
            raise AssertionError("Expected HTTP 401")
        except urllib.error.HTTPError as exc:
            assert exc.code == 401

        # 3. /v1/models with Bearer token succeeds
        req = urllib.request.Request(f"{base}/v1/models", headers={"Authorization": f"Bearer {TOKEN}"})
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            assert json.loads(resp.read())["data"][0]["id"] == "fake-model"

        # 4. /api/tags with X-API-Key succeeds
        req2 = urllib.request.Request(f"{base}/api/tags", headers={"X-API-Key": TOKEN})
        with urllib.request.urlopen(req2) as resp:
            assert resp.status == 200
            assert json.loads(resp.read())["models"][0]["name"] == "fake-model"

        # 5. /v1/chat/completions streaming is forwarded
        req3 = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({"model": "fake-model", "messages": [{"role": "user", "content": "hi"}], "stream": True}).encode(),
            headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req3) as resp:
            assert resp.status == 200
            assert "data: [DONE]" in resp.read().decode()
    finally:
        gw.shutdown()
        gw.server_close()
        upstream.shutdown()
        upstream.server_close()


def test_gateway_subprocess_with_empty_pythonpath(tmp_path: Path) -> None:
    """GatewayProcessManager.start_subprocess works even when PYTHONPATH is unset."""
    upstream, up_port = _start_upstream()
    port = _free_port()
    prev_pp = os.environ.pop("PYTHONPATH", None)
    logger = setup_logger()
    try:
        mgr = GatewayProcessManager(port, TOKEN, tmp_path / "gw_sub.log", logger)
        proc = mgr.start_subprocess(
            env_overrides={
                "VLLM_HOST": "127.0.0.1",
                "VLLM_PORT": str(up_port),
                "VLLM_MODEL": "fake-model",
                "KILO_GATEWAY_HOST": "127.0.0.1",
            }
        )
        try:
            assert proc.poll() is None
        finally:
            proc.terminate()
            proc.wait(timeout=5)
    finally:
        if prev_pp is not None:
            os.environ["PYTHONPATH"] = prev_pp
        upstream.shutdown()
        upstream.server_close()


def test_gateway_multiprocess_spawn(tmp_path: Path) -> None:
    """GatewayProcessManager.start_multiprocess boots cleanly using spawn context."""
    upstream, up_port = _start_upstream()
    port = _free_port()
    logger = setup_logger()
    try:
        mgr = GatewayProcessManager(port, TOKEN, tmp_path / "gw_mp.log", logger)
        cfg = GatewayConfig(
            vllm_host="127.0.0.1",
            vllm_port=up_port,
            gateway_host="127.0.0.1",
            gateway_port=port,
            token=TOKEN,
            vllm_model="fake-model",
        )
        proc = mgr.start_multiprocess(cfg)
        try:
            assert proc.is_alive()
        finally:
            proc.terminate()
            proc.join(timeout=5)
    finally:
        upstream.shutdown()
        upstream.server_close()
