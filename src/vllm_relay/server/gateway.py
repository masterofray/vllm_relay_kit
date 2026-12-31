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
__modified__   = "2026-12-27"

"""Authenticated OpenAI- and Ollama-compatible HTTP reverse proxy.

Supports both isolated ``subprocess`` execution (propagating ``PYTHONPATH``) and
``multiprocessing`` (``spawn`` context) worker execution so the gateway stays
decoupled from the notebook kernel.
"""

import asyncio
import hmac
import http.client
import json
import logging
import multiprocessing
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ALLOWED_GET = {"/health", "/healthz", "/v1/models", "/api/tags", "/api/ps"}
ALLOWED_POST = {"/v1/chat/completions", "/v1/completions", "/api/chat", "/api/generate", "/api/show"}


@dataclass
class GatewayConfig:
    """Runtime settings for the authenticated reverse proxy."""

    vllm_host: str = field(default_factory=lambda: os.getenv("VLLM_HOST", "127.0.0.1"))
    vllm_port: int = field(default_factory=lambda: int(os.getenv("VLLM_PORT", "8000")))
    vllm_model: str = field(default_factory=lambda: os.getenv("VLLM_MODEL") or os.getenv("OLLAMA_MODEL", ""))
    gateway_host: str = field(default_factory=lambda: os.getenv("KILO_GATEWAY_HOST", "0.0.0.0"))
    gateway_port: int = field(default_factory=lambda: int(os.getenv("KILO_GATEWAY_PORT", "11435")))
    token: str = field(default_factory=lambda: (os.getenv("KILO_API_KEY") or os.getenv("OLLAMA_GATEWAY_TOKEN") or "").strip())
    enable_openai: bool = field(default_factory=lambda: os.getenv("KILO_ENABLE_OPENAI_COMPAT", "true").lower() == "true")
    enable_thinking: bool = field(default_factory=lambda: os.getenv("KILO_ENABLE_THINKING", "false").lower() == "true")
    max_body_bytes: int = field(default_factory=lambda: int(os.getenv("KILO_MAX_BODY_BYTES", str(8 * 1024 * 1024))))
    upstream_timeout: float = field(default_factory=lambda: float(os.getenv("KILO_UPSTREAM_TIMEOUT", "300")))
    system_prompt_path: Path = field(default_factory=lambda: Path(os.getenv("KILO_SYSTEM_PROMPT_PATH", "")))

    def validate(self) -> None:
        """Validate minimum security requirements before binding the socket."""
        if len(self.token) < 24:
            raise RuntimeError("KILO_API_KEY must be at least 24 characters.")

    def read_optional_system_prompt(self) -> str:
        """Read optional injected system prompt from disk if configured."""
        if not str(self.system_prompt_path) or not self.system_prompt_path.is_file():
            return ""
        try:
            return self.system_prompt_path.read_text(encoding="utf-8").strip()
        except OSError:
            return ""


class VLLMUpstreamClient:
    """Loopback HTTP client that forwards validated requests to vLLM."""

    def __init__(self, host: str, port: int, timeout: float) -> None:
        self.host = host
        self.port = port
        self.timeout = timeout

    def request(self, method: str, path: str, body: bytes | None = None, timeout: float | None = None) -> tuple[int, str, bytes]:
        """Forward an HTTP request to vLLM and return ``(status, content_type, body)``."""
        headers = {"Accept": "application/json"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout or self.timeout)
        try:
            conn.request(method, path, body=body, headers=headers)
            resp = conn.getresponse()
            return resp.status, resp.getheader("Content-Type", "application/json"), resp.read()
        finally:
            conn.close()


class RequestNormalizer:
    """Cleans non-vLLM keys and applies optional model defaults before forwarding."""

    STRIP_FOR_VLLM = {"think", "keep_alive", "options", "num_predict", "repeat_penalty", "format"}

    def __init__(self, cfg: GatewayConfig) -> None:
        self.cfg = cfg

    def prepare_vllm_payload(self, payload: dict[str, Any], is_chat: bool = True) -> dict[str, Any]:
        """Normalize an incoming OpenAI-compatible JSON payload for vLLM."""
        clean = {k: v for k, v in payload.items() if k not in self.STRIP_FOR_VLLM}
        if not clean.get("model") and self.cfg.vllm_model:
            clean["model"] = self.cfg.vllm_model

        if is_chat and "qwen3" in str(clean.get("model", "")).lower():
            caller_think = payload.get("think")
            want_think = self.cfg.enable_thinking if caller_think is None else bool(caller_think)
            ctk = dict(clean.get("chat_template_kwargs") or {})
            ctk.setdefault("enable_thinking", want_think)
            clean["chat_template_kwargs"] = ctk

        if is_chat:
            msgs = clean.get("messages")
            if not isinstance(msgs, list) or not msgs:
                raise ValueError("messages must be a non-empty array")
            extra_sys = self.cfg.read_optional_system_prompt()
            if extra_sys:
                clean["messages"] = [{"role": "system", "content": extra_sys}] + msgs
        return clean


class LegacyOllamaAdapter:
    """Translates Ollama ``/api/chat`` and ``/api/generate`` payloads to vLLM."""

    OPTION_MAP = {
        "temperature": "temperature",
        "top_p": "top_p",
        "top_k": "top_k",
        "num_predict": "max_tokens",
        "repeat_penalty": "repetition_penalty",
        "frequency_penalty": "frequency_penalty",
        "presence_penalty": "presence_penalty",
        "stop": "stop",
        "seed": "seed",
    }

    def __init__(self, cfg: GatewayConfig, normalizer: RequestNormalizer) -> None:
        self.cfg = cfg
        self.normalizer = normalizer

    def to_vllm_request(self, payload: dict[str, Any], is_chat: bool) -> dict[str, Any]:
        """Convert an Ollama request dictionary into a vLLM chat-completions payload."""
        options = payload.get("options") if isinstance(payload.get("options"), dict) else {}
        adapted: dict[str, Any] = {
            "model": payload.get("model") or self.cfg.vllm_model,
            "stream": False,
            "think": payload.get("think"),
        }
        for src, dst in self.OPTION_MAP.items():
            if options.get(src) is not None:
                adapted[dst] = options[src]

        if is_chat:
            adapted["messages"] = payload.get("messages")
        else:
            msgs = []
            sys_text = str(payload.get("system", "")).strip()
            if sys_text:
                msgs.append({"role": "system", "content": sys_text})
            msgs.append({"role": "user", "content": str(payload.get("prompt", ""))})
            adapted["messages"] = msgs

        if payload.get("tools"):
            adapted["tools"] = payload["tools"]
        if payload.get("tool_choice"):
            adapted["tool_choice"] = payload["tool_choice"]

        fmt = payload.get("format")
        if fmt == "json":
            adapted["response_format"] = {"type": "json_object"}
        elif isinstance(fmt, dict):
            adapted["response_format"] = {"type": "json_schema", "json_schema": {"name": "kilo_schema", "schema": fmt}}
        return self.normalizer.prepare_vllm_payload(adapted, is_chat=True)

    @staticmethod
    def from_vllm_response(resp_json: dict[str, Any], model_fallback: str, is_chat: bool) -> dict[str, Any]:
        """Convert a vLLM completion response into Ollama response format."""
        choices = resp_json.get("choices") or []
        first = choices[0] if choices else {}
        msg = first.get("message") or {}
        usage = resp_json.get("usage") or {}
        out: dict[str, Any] = {
            "model": resp_json.get("model") or model_fallback,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "done": True,
            "done_reason": first.get("finish_reason") or "stop",
            "prompt_eval_count": usage.get("prompt_tokens", 0),
            "eval_count": usage.get("completion_tokens", 0),
        }
        if is_chat:
            ollama_msg: dict[str, Any] = {"role": msg.get("role", "assistant"), "content": msg.get("content") or ""}
            if msg.get("tool_calls"):
                ollama_msg["tool_calls"] = msg["tool_calls"]
            out["message"] = ollama_msg
        else:
            out["response"] = msg.get("content") or ""
        return out


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server allowing immediate rebind on the same port."""

    allow_reuse_address = True
    daemon_threads = True


def make_handler(cfg: GatewayConfig):
    """Build a request handler class bound to ``cfg``."""
    upstream = VLLMUpstreamClient(cfg.vllm_host, cfg.vllm_port, cfg.upstream_timeout)
    normalizer = RequestNormalizer(cfg)
    legacy = LegacyOllamaAdapter(cfg, normalizer)

    class GatewayHandler(BaseHTTPRequestHandler):
        """HTTP handler enforcing Bearer/X-API-Key authentication before proxying."""

        protocol_version = "HTTP/1.1"
        server_version = "KiloAIGateway"
        sys_version = ""

        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

        def _add_cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-API-Key")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

        def _reply(self, status: int, body: bytes, content_type: str = "application/json") -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self._add_cors()
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _authorized(self) -> bool:
            auth = self.headers.get("Authorization", "")
            scheme, _, supplied = auth.partition(" ")
            if scheme.lower() == "bearer" and supplied:
                if hmac.compare_digest(supplied.strip().encode("utf-8"), cfg.token.encode("utf-8")):
                    return True
            x_api_key = self.headers.get("X-API-Key", "").strip()
            if x_api_key and hmac.compare_digest(x_api_key.encode("utf-8"), cfg.token.encode("utf-8")):
                return True
            return False

        def _read_payload(self) -> dict[str, Any]:
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                raise ValueError("Content-Length is required")
            if length < 0 or length > cfg.max_body_bytes:
                raise OverflowError("Request body exceeds configured limit")
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ValueError("Incomplete request body")
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise ValueError("Request body must be valid JSON")
            if not isinstance(payload, dict):
                raise ValueError("Request body must be a JSON object")
            return payload

        def _stream_vllm_post(self, path: str, body: bytes) -> None:
            headers = {
                "Accept": self.headers.get("Accept", "text/event-stream"),
                "Content-Type": "application/json",
            }
            conn = http.client.HTTPConnection(cfg.vllm_host, cfg.vllm_port, timeout=cfg.upstream_timeout)
            try:
                conn.request("POST", path, body=body, headers=headers)
                resp = conn.getresponse()
                ctype = resp.getheader("Content-Type", "application/json")
                if resp.status >= 400:
                    self._reply(resp.status, resp.read(), ctype)
                    return
                self.send_response(resp.status)
                self.send_header("Content-Type", ctype)
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("X-Content-Type-Options", "nosniff")
                self._add_cors()
                self.end_headers()
                try:
                    read_fn = getattr(resp, "read1", resp.read)
                    while True:
                        chunk = read_fn(1024)
                        if not chunk:
                            break
                        self.wfile.write(f"{len(chunk):X}\r\n".encode("ascii") + chunk + b"\r\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
            except (OSError, http.client.HTTPException, TimeoutError):
                self._reply(502, b'{"error":"vllm upstream unavailable"}')
            finally:
                conn.close()

        def do_OPTIONS(self) -> None:
            self._reply(204, b"")

        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if path == "/healthz":
                self._reply(200, b'{"status":"ok","service":"kilo-auth-gateway"}')
                return
            if not self._authorized():
                self._reply(401, b'{"error":"unauthorized"}')
                return
            if path not in ALLOWED_GET:
                self._reply(404, b'{"error":"not found"}')
                return
            try:
                if path == "/health":
                    status, ctype, data = upstream.request("GET", "/health", timeout=10)
                    self._reply(status, data or b"ok", ctype)
                    return
                if path == "/v1/models":
                    status, ctype, data = upstream.request("GET", "/v1/models", timeout=15)
                    self._reply(status, data, ctype)
                    return
                status, _, data = upstream.request("GET", "/v1/models", timeout=15)
                if status >= 400:
                    self._reply(502, b'{"error":"vllm upstream unavailable"}')
                    return
                models = [
                    {
                        "name": item.get("id"),
                        "model": item.get("id"),
                        "modified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "size": 0,
                        "details": {"engine": "vllm"},
                    }
                    for item in json.loads(data.decode("utf-8")).get("data", [])
                    if item.get("id")
                ]
                self._reply(200, json.dumps({"models": models}).encode("utf-8"))
            except Exception:
                self._reply(502, b'{"error":"vllm upstream unavailable"}')

        def do_POST(self) -> None:
            if not self._authorized():
                self._reply(401, b'{"error":"unauthorized"}')
                return
            path = urlsplit(self.path).path
            if path not in ALLOWED_POST:
                self._reply(404, b'{"error":"not found"}')
                return
            try:
                payload = self._read_payload()
                if path in ("/v1/chat/completions", "/v1/completions"):
                    if not cfg.enable_openai:
                        self._reply(404, b'{"error":"OpenAI-compatible API disabled"}')
                        return
                    vllm_payload = normalizer.prepare_vllm_payload(payload, is_chat=(path == "/v1/chat/completions"))
                    encoded = json.dumps(vllm_payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                    if vllm_payload.get("stream") is True:
                        self._stream_vllm_post(path, encoded)
                    else:
                        status, ctype, data = upstream.request("POST", path, encoded)
                        self._reply(status, data, ctype)
                    return

                if path == "/api/show":
                    model = payload.get("model") or cfg.vllm_model
                    if not isinstance(model, str) or not model:
                        raise ValueError("model is required")
                    self._reply(200, json.dumps({"model": model, "engine": "vllm"}).encode("utf-8"))
                    return

                is_chat = path == "/api/chat"
                vllm_payload = legacy.to_vllm_request(payload, is_chat=is_chat)
                encoded = json.dumps(vllm_payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                status, ctype, data = upstream.request("POST", "/v1/chat/completions", encoded)
                if status >= 400:
                    self._reply(status, data, ctype)
                    return
                converted = legacy.from_vllm_response(
                    json.loads(data.decode("utf-8")),
                    str(vllm_payload.get("model", cfg.vllm_model)),
                    is_chat=is_chat,
                )
                self._reply(200, json.dumps(converted, ensure_ascii=False).encode("utf-8"))
            except OverflowError as exc:
                self._reply(413, json.dumps({"error": str(exc)}).encode("utf-8"))
            except ValueError as exc:
                self._reply(400, json.dumps({"error": str(exc)}).encode("utf-8"))
            except (OSError, http.client.HTTPException, TimeoutError):
                self._reply(502, b'{"error":"vllm upstream unavailable"}')

        def do_HEAD(self) -> None:
            self._reply(405, b"method not allowed", "text/plain; charset=utf-8")

    return GatewayHandler


def create_server(cfg: GatewayConfig | None = None) -> ReusableThreadingHTTPServer:
    """Create and validate a reusable threaded HTTP gateway server instance."""
    config = cfg or GatewayConfig()
    config.validate()
    return ReusableThreadingHTTPServer((config.gateway_host, config.gateway_port), make_handler(config))


def _serve_worker(cfg: GatewayConfig) -> None:
    """Entrypoint executed inside a spawned ``multiprocessing.Process`` worker."""
    server = create_server(cfg)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def gateway_get_json(base_url: str, path: str, token: str, timeout: float = 5.0) -> dict[str, Any]:
    """Perform an authenticated GET request against the local or tunneled gateway."""
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}{path}",
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}


class GatewayProcessManager:
    """Launches and verifies the gateway via either ``subprocess`` or ``multiprocessing``."""

    def __init__(self, gateway_port: int, token: str, log_path: Path, logger: logging.Logger) -> None:
        self.gateway_port = int(gateway_port)
        self.token = token
        self.log_path = Path(log_path)
        self.logger = logger

    def _build_env(self, env_overrides: dict[str, str] | None = None) -> dict[str, str]:
        env = os.environ.copy()
        src_root = str(Path(__file__).resolve().parents[2])
        existing_pp = env.get("PYTHONPATH", "").strip()
        env["PYTHONPATH"] = f"{src_root}{os.pathsep}{existing_pp}" if existing_pp else src_root
        env["KILO_GATEWAY_PORT"] = str(self.gateway_port)
        env["KILO_API_KEY"] = self.token
        env["OLLAMA_GATEWAY_TOKEN"] = self.token
        if env_overrides:
            env.update(env_overrides)
        return env

    def _verify_ready(self, proc: Any, timeout_sec: float = 20.0) -> None:
        deadline = time.time() + timeout_sec
        last_error = None
        probe_url = f"http://127.0.0.1:{self.gateway_port}/v1/models"
        while time.time() < deadline:
            exited = (proc.poll() is not None) if hasattr(proc, "poll") else (not proc.is_alive())
            if exited:
                try:
                    log_tail = "\n".join(self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
                except OSError:
                    log_tail = "(log unavailable)"
                exit_code = proc.returncode if hasattr(proc, "returncode") else proc.exitcode
                raise RuntimeError(
                    f"Gateway exited during startup (exit={exit_code}). Check {self.log_path}\n--- Log ---\n{log_tail}"
                )
            try:
                with urllib.request.urlopen(urllib.request.Request(probe_url), timeout=3):
                    raise RuntimeError("Security check failed: gateway accepted an unauthenticated request.")
            except urllib.error.HTTPError as exc:
                if exc.code == 401:
                    data = gateway_get_json(f"http://127.0.0.1:{self.gateway_port}", "/v1/models", self.token, timeout=5)
                    self.logger.info(
                        "Gateway active (PID=%s) | Auth 401 OK | /v1/models OK (%d models).",
                        proc.pid,
                        len(data.get("data", [])),
                    )
                    return
                last_error = f"HTTP {exc.code}"
                time.sleep(0.8)
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = type(exc).__name__
                time.sleep(0.8)
        raise RuntimeError(f"Gateway failed readiness checks ({last_error}).")

    def start_subprocess(self, env_overrides: dict[str, str] | None = None) -> subprocess.Popen:
        """Start the gateway in an isolated subprocess with automatic ``PYTHONPATH`` propagation."""
        env = self._build_env(env_overrides)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = open(self.log_path, "a", encoding="utf-8")
        proc = subprocess.Popen(
            [sys.executable, "-m", "vllm_relay.server.gateway"],
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
        )
        try:
            self._verify_ready(proc)
            return proc
        except Exception:
            if proc.poll() is None:
                proc.terminate()
            raise
        finally:
            log_handle.close()

    def start_multiprocess(self, cfg: GatewayConfig | None = None) -> multiprocessing.Process:
        """Start the gateway in a spawned ``multiprocessing.Process`` worker."""
        gw_cfg = cfg or GatewayConfig(gateway_port=self.gateway_port, token=self.token)
        gw_cfg.validate()
        ctx = multiprocessing.get_context("spawn")
        proc = ctx.Process(target=_serve_worker, args=(gw_cfg,), daemon=True, name="kilo-gateway-mp")
        proc.start()
        try:
            self._verify_ready(proc)
            return proc
        except Exception:
            if proc.is_alive():
                proc.terminate()
            raise

    async def astart_subprocess(self, env_overrides: dict[str, str] | None = None) -> subprocess.Popen:
        """Asynchronous wrapper for :meth:`start_subprocess`."""
        return await asyncio.to_thread(self.start_subprocess, env_overrides)


def start_gateway(
    gateway_port: int,
    token: str,
    log_path: Path,
    logger: logging.Logger,
    env_overrides: dict[str, str] | None = None,
) -> subprocess.Popen:
    """Convenience wrapper around :meth:`GatewayProcessManager.start_subprocess`."""
    return GatewayProcessManager(gateway_port, token, log_path, logger).start_subprocess(env_overrides=env_overrides)


def main() -> None:
    """Run the gateway HTTP server in the foreground."""
    cfg = GatewayConfig()
    server = create_server(cfg)
    print(
        f"Kilo AI Gateway listening on {cfg.gateway_host}:{cfg.gateway_port} "
        f"-> vLLM {cfg.vllm_host}:{cfg.vllm_port}",
        flush=True,
    )
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
