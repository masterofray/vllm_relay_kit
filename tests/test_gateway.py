#!/usr/bin/env python3
from __future__ import annotations

__author__     = "Aryanto"
__copyright__  = "Copyright 2026, Masterofray/vllm_tunnel_kit"
__credits__    = ["aryanto"]
__license__    = "GNU_Public"
__version__    = "1.0.0"
__maintainer__ = "masterofray"
__email__      = "aryanto.dandan@gmail.com"
__status__     = "Development"
__created__    = "2026-12-25"
__modified__   = "2026-12-26"


import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from vllm_relay.server.gateway import GatewayConfig, create_server

TOKEN = "kilo_test_secret_token_minimum_24_chars"


class FakeUpstream(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/v1/models":
            body = json.dumps({"object": "list", "data": [{"id": "fake-model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    def do_POST(self):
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

    def log_message(self, *_args):
        return


def _start_pair():
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstream)
    up_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    up_thread.start()

    cfg = GatewayConfig(
        vllm_host="127.0.0.1",
        vllm_port=upstream.server_address[1],
        gateway_host="127.0.0.1",
        gateway_port=0,
        token=TOKEN,
        vllm_model="fake-model",
    )
    gw = create_server(cfg)
    gw_thread = threading.Thread(target=gw.serve_forever, daemon=True)
    gw_thread.start()
    return upstream, gw, f"http://127.0.0.1:{gw.server_address[1]}"


def test_gateway_auth_and_proxying():
    upstream, gw, base = _start_pair()
    try:
        # 1. /healthz terbuka
        with urllib.request.urlopen(f"{base}/healthz") as resp:
            assert resp.status == 200

        # 2. /v1/models tanpa token wajib 401
        try:
            urllib.request.urlopen(f"{base}/v1/models")
            raise AssertionError("Seharusnya 401")
        except urllib.error.HTTPError as exc:
            assert exc.code == 401

        # 3. /v1/models dengan Bearer token sukses
        req = urllib.request.Request(f"{base}/v1/models", headers={"Authorization": f"Bearer {TOKEN}"})
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            assert json.loads(resp.read())["data"][0]["id"] == "fake-model"

        # 4. /api/tags dengan X-API-Key sukses
        req2 = urllib.request.Request(f"{base}/api/tags", headers={"X-API-Key": TOKEN})
        with urllib.request.urlopen(req2) as resp:
            assert resp.status == 200
            assert json.loads(resp.read())["models"][0]["name"] == "fake-model"

        # 5. /v1/chat/completions streaming diteruskan
        req3 = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({"model": "fake-model", "messages": [{"role": "user", "content": "hi"}], "stream": True}).encode(),
            headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req3) as resp:
            assert resp.status == 200
            text = resp.read().decode()
            assert "data: [DONE]" in text
    finally:
        gw.shutdown()
        gw.server_close()
        upstream.shutdown()
        upstream.server_close()
