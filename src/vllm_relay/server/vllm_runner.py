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

"""vLLM CLI builder, async/sync health checker, and model-fallback process runner."""

import asyncio
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from ..core.config import ModelCatalog, ServerConfig
from ..core.logging_utils import LoggingManager


class VLLMCommandBuilder:
    """Builds version-safe vLLM server commands tailored to hardware and model specs."""

    def __init__(self, cfg: ServerConfig, probe_help: bool = True, catalog: ModelCatalog | None = None) -> None:
        self.cfg = cfg
        self.probe_help = probe_help
        self.catalog = catalog or ModelCatalog()
        self._help_text: str | None = None if probe_help else ""

    def _get_help_text(self) -> str:
        if self._help_text is not None:
            return self._help_text
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--help"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self._help_text = (proc.stdout or "") + (proc.stderr or "")
        except Exception:
            self._help_text = ""
        return self._help_text

    def _supports_flag(self, flag: str) -> bool:
        if not self.probe_help:
            return True
        txt = self._get_help_text()
        return (flag in txt) if txt else True

    def check_fit(self, model_name: str) -> tuple[bool, str]:
        """Check whether free disk space and VRAM satisfy estimated model requirements."""
        spec = self.catalog.infer(model_name)
        disk_path = self.cfg.disk_mount_path
        hf_home = os.getenv("HF_HOME", "").strip()
        if hf_home:
            probe = Path(hf_home)
            while not probe.exists() and probe != probe.parent:
                probe = probe.parent
            if probe.exists():
                disk_path = str(probe)
        free_gb = shutil.disk_usage(disk_path).free / (1024.0 ** 3)
        if free_gb < spec["disk_gb"]:
            return False, f"needs ~{spec['disk_gb']:.1f}GB disk at {disk_path}, free {free_gb:.1f}GB"
        if self.cfg.effective_mode == "gpu" and self.cfg.total_vram_gb < spec["min_vram_gb"]:
            return False, f"needs ~{spec['min_vram_gb']:.1f}GB VRAM, available {self.cfg.total_vram_gb:.1f}GB"
        return True, "ok"

    def resolve_context_len(self, model_name: str) -> int:
        """Return configured ``max_model_len`` verbatim when explicitly set."""
        if self.cfg.max_model_len is not None and self.cfg.max_model_len > 0:
            return int(self.cfg.max_model_len)
        ctx = self.cfg.effective_ctx_len
        spec = self.catalog.infer(model_name)
        low = model_name.lower()
        if self.cfg.effective_mode == "gpu" and self.cfg.gpu_count == 1 and self.cfg.per_gpu_vram_gb < 20:
            spec_cap = spec.get("max_ctx_t4")
            if isinstance(spec_cap, int) and spec_cap > 0:
                ctx = min(ctx, spec_cap)
            if any(k in low for k in ("14b", "24b", "32b", "v2-lite", "moe")):
                ctx = min(ctx, 4096)
        return ctx

    def build_command(self, model_name: str, ctx_len: int | None = None, tp_size: int | None = None, kv_cache_dtype: str | None = None, enforce_eager: bool | None = None) -> list[str]:
        """Construct the ``python -m vllm.entrypoints.openai.api_server`` CLI list."""
        spec = self.catalog.infer(model_name)
        quant = spec.get("quant")
        ctx = ctx_len or self.resolve_context_len(model_name)
        tp = max(1, tp_size or self.cfg.effective_tp_size)

        if self.cfg.effective_mode != "gpu":
            dtype = "float32"
        elif quant in ("awq", "gptq") or (0 < self.cfg.min_compute_cap < 8.0):
            dtype = "half"
        else:
            dtype = "auto"

        cmd = [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", model_name,
            "--served-model-name", model_name,
            "--host", self.cfg.vllm_host,
            "--port", str(self.cfg.vllm_port),
            "--dtype", dtype,
            "--max-model-len", str(ctx),
            "--tensor-parallel-size", str(tp),
        ]
        if self._supports_flag("--disable-log-stats"):
            cmd.append("--disable-log-stats")
        if quant:
            cmd.extend(["--quantization", quant])
        if (self.cfg.trust_remote_code or spec.get("trust_remote_code")) and self._supports_flag("--trust-remote-code"):
            cmd.append("--trust-remote-code")

        if self.cfg.effective_mode == "gpu":
            cmd.extend([
                "--gpu-memory-utilization", f"{self.cfg.effective_gpu_mem_util:.2f}",
                "--max-num-seqs", str(max(1, self.cfg.effective_max_num_seqs)),
            ])
            effective_kv = self.cfg.kv_cache_dtype if kv_cache_dtype is None else kv_cache_dtype
            if effective_kv and effective_kv != "auto" and self._supports_flag("--kv-cache-dtype"):
                cmd.extend(["--kv-cache-dtype", str(effective_kv)])
            if self.cfg.enable_chunked_prefill and self._supports_flag("--enable-chunked-prefill"):
                cmd.append("--enable-chunked-prefill")
            if self.cfg.enable_prefix_caching and self._supports_flag("--enable-prefix-caching"):
                cmd.append("--enable-prefix-caching")
            use_eager = self.cfg.enforce_eager if enforce_eager is None else bool(enforce_eager)
            if use_eager and self._supports_flag("--enforce-eager"):
                cmd.append("--enforce-eager")
        else:
            cmd.extend(["--device", "cpu"])

        raw_parser = (self.cfg.tool_call_parser or "").strip().lower()
        if raw_parser == "auto":
            tool_parser = spec.get("tool_parser")
        elif raw_parser in ("", "none"):
            tool_parser = None
        elif raw_parser == "kilo":
            tool_parser = "hermes"
        else:
            tool_parser = self.cfg.tool_call_parser
        if tool_parser and self._supports_flag("--enable-auto-tool-choice") and self._supports_flag("--tool-call-parser"):
            cmd.extend(["--enable-auto-tool-choice", "--tool-call-parser", tool_parser])
        return cmd


class VLLMHealthClient:
    """Loopback HTTP client that checks readiness of a local vLLM server."""

    def __init__(self, host: str, port: int, log_file_path: Path) -> None:
        self.base_url = f"http://{host}:{port}"
        self.log_file_path = log_file_path

    def request_json(self, path: str, timeout: float = 10.0) -> dict[str, Any]:
        """Issue a GET request and parse JSON from the local vLLM endpoint."""
        with urllib.request.urlopen(f"{self.base_url}{path}", timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}

    def _probe_once(self) -> bool:
        with urllib.request.urlopen(f"{self.base_url}/health", timeout=5) as resp:
            if resp.status == 200:
                self.request_json("/v1/models", timeout=5)
                return True
        return False

    def wait_until_ready(self, timeout_sec: int = 600, process: subprocess.Popen | None = None) -> None:
        """Poll ``/health`` and ``/v1/models`` until vLLM responds with HTTP 200."""
        deadline = time.time() + timeout_sec
        last_error = None
        while time.time() < deadline:
            if process is not None and process.poll() is not None:
                raise RuntimeError(
                    f"vLLM exited early (code={process.returncode}).\n{LoggingManager.tail(self.log_file_path)}"
                )
            try:
                if self._probe_once():
                    return
            except Exception as exc:
                last_error = type(exc).__name__
                time.sleep(3)
        raise RuntimeError(f"vLLM did not become ready within {timeout_sec}s ({last_error}).\n{LoggingManager.tail(self.log_file_path)}")

    async def await_until_ready(self, timeout_sec: int = 600, process: subprocess.Popen | None = None) -> None:
        """Asynchronously wait until vLLM passes ``/health`` and ``/v1/models`` checks."""
        deadline = time.monotonic() + timeout_sec
        last_error = None
        while time.monotonic() < deadline:
            if process is not None and process.poll() is not None:
                tail = await LoggingManager.atail(self.log_file_path)
                raise RuntimeError(f"vLLM exited early (code={process.returncode}).\n{tail}")
            try:
                ready = await asyncio.to_thread(self._probe_once)
                if ready:
                    return
            except Exception as exc:
                last_error = type(exc).__name__
                await asyncio.sleep(3)
        tail = await LoggingManager.atail(self.log_file_path)
        raise RuntimeError(f"vLLM did not become ready within {timeout_sec}s ({last_error}).\n{tail}")


def _extract_root_cause(log_path: Path, n_lines: int = 200) -> str:
    """Extract a concise one-line root cause from a vLLM log, skipping wrapper tracebacks."""
    tail = LoggingManager.tail(log_path, n_lines=n_lines)
    if not tail:
        return "log kosong atau tidak terbaca"
    ignore = (
        "Engine core initialization failed. See root cause above.",
        "Failed core proc(s):",
    )
    error_prefixes = (
        "ValueError:",
        "RuntimeError:",
        "torch.OutOfMemoryError:",
        "OutOfMemoryError:",
        "ImportError:",
        "ModuleNotFoundError:",
        "FileNotFoundError:",
        "KeyError:",
        "TypeError:",
        "OSError:",
        "AssertionError:",
        "CUDA out of memory",
    )
    candidates = []
    for raw in tail.splitlines():
        line = raw.strip()
        if not line or any(tok in line for tok in ignore):
            continue
        if any(line.startswith(p) or p in line for p in error_prefixes):
            candidates.append(line)
    if candidates:
        return candidates[-1][:240]
    for raw in reversed(tail.splitlines()):
        line = raw.strip()
        if line and not any(tok in line for tok in ignore):
            return line[:240]
    return "error tidak teridentifikasi (cek file log)"


class VLLMProcessRunner:
    """Manages launching vLLM subprocesses with smart failover and concise error logging."""

    def __init__(self, cfg: ServerConfig, log_path: Path, logger: logging.Logger) -> None:
        self.cfg = cfg
        self.log_path = log_path
        self.logger = logger
        self.catalog = ModelCatalog()
        self.builder = VLLMCommandBuilder(cfg, catalog=self.catalog)
        self.health = VLLMHealthClient(cfg.vllm_host, cfg.vllm_port, log_path)

    def _build_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        if self.cfg.effective_mode == "gpu" and 0 < self.cfg.min_compute_cap < 8.0:
            env.setdefault("VLLM_USE_V1", "0")
        return env

    def _attempt_profiles(self, model_name: str) -> list[tuple[int, str, bool]]:
        """Build deduplicated (ctx_len, kv_cache_dtype, enforce_eager) failover profiles."""
        primary_ctx = self.builder.resolve_context_len(model_name)
        primary_kv = str(self.cfg.kv_cache_dtype or "auto").strip().lower()
        primary_eager = self.cfg.enforce_eager
        raw_profiles: list[tuple[int, str, bool]] = [
            (primary_ctx, primary_kv, primary_eager),
            (primary_ctx, "auto", primary_eager),
            (primary_ctx, "auto", True),
            (min(primary_ctx, 16384), "auto", True),
            (min(primary_ctx, 8192), "auto", True),
        ]
        seen: set[tuple[int, str, bool]] = set()
        profiles: list[tuple[int, str, bool]] = []
        for ctx, kv, eager in raw_profiles:
            if ctx <= 0:
                continue
            key = (ctx, kv, eager)
            if key not in seen:
                seen.add(key)
                profiles.append(key)
        return profiles

    def _report_failure(self, candidate: str, ctx_len: int, kv_dtype: str, exc: Exception, send_alert: bool = False) -> str:
        """Log only the concise root cause and optionally send the full log tail via alert/email."""
        summary = _extract_root_cause(self.log_path, n_lines=220)
        if not summary or summary == "log kosong atau tidak terbaca":
            first_line = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
            summary = first_line[:240]
        self.logger.error(
            "Gagal menjalankan %s (ctx=%d, kv=%s): %s | log=%s",
            candidate, ctx_len, kv_dtype, summary, self.log_path.name,
        )
        if send_alert:
            tail = LoggingManager.tail(self.log_path, n_lines=60)
            body = (
                f"Model: {candidate}\n"
                f"Config: ctx={ctx_len}, kv_cache_dtype={kv_dtype}\n"
                f"Root cause: {summary}\n\n"
                f"--- Tail {self.log_path.name} ---\n{tail}"
            )
            LoggingManager.alert(self.logger, f"vLLM error: {candidate}", body, level="ERROR")
        return summary

    def start(
        self,
        model_name: str,
        timeout_sec: int = 600,
        ctx_len: int | None = None,
        kv_cache_dtype: str | None = None,
        enforce_eager: bool | None = None,
    ) -> subprocess.Popen:
        """Start vLLM synchronously on loopback and block until healthy."""
        resolved_ctx = ctx_len or self.builder.resolve_context_len(model_name)
        resolved_kv = self.cfg.kv_cache_dtype if kv_cache_dtype is None else kv_cache_dtype
        cmd = self.builder.build_command(model_name, ctx_len=resolved_ctx, kv_cache_dtype=resolved_kv, enforce_eager=enforce_eager)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = open(self.log_path, "a", encoding="utf-8")
        self.logger.info(
            "Starting vLLM: model=%s | ctx=%d | kv=%s | tp=%d",
            model_name, resolved_ctx, resolved_kv, self.cfg.effective_tp_size,
        )
        process = subprocess.Popen(cmd, env=self._build_env(), stdout=log_handle, stderr=subprocess.STDOUT)
        try:
            self.health.wait_until_ready(timeout_sec=timeout_sec, process=process)
        except Exception:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
            raise
        finally:
            log_handle.close()
        self.logger.info("vLLM active (PID=%s, model=%s, ctx=%d, kv=%s).", process.pid, model_name, resolved_ctx, resolved_kv)
        return process

    async def astart(
        self,
        model_name: str,
        timeout_sec: int = 600,
        ctx_len: int | None = None,
        kv_cache_dtype: str | None = None,
        enforce_eager: bool | None = None,
    ) -> subprocess.Popen:
        """Start vLLM asynchronously without blocking the notebook event loop."""
        resolved_ctx = ctx_len or self.builder.resolve_context_len(model_name)
        resolved_kv = self.cfg.kv_cache_dtype if kv_cache_dtype is None else kv_cache_dtype
        cmd = self.builder.build_command(model_name, ctx_len=resolved_ctx, kv_cache_dtype=resolved_kv, enforce_eager=enforce_eager)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = open(self.log_path, "a", encoding="utf-8")
        self.logger.info(
            "Starting vLLM (async): model=%s | ctx=%d | kv=%s | tp=%d",
            model_name, resolved_ctx, resolved_kv, self.cfg.effective_tp_size,
        )
        process = subprocess.Popen(cmd, env=self._build_env(), stdout=log_handle, stderr=subprocess.STDOUT)
        try:
            await self.health.await_until_ready(timeout_sec=timeout_sec, process=process)
        except Exception:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
            raise
        finally:
            log_handle.close()
        self.logger.info("vLLM active (PID=%s, model=%s, ctx=%d, kv=%s).", process.pid, model_name, resolved_ctx, resolved_kv)
        return process

    def launch_best_model(self, timeout_sec: int = 600) -> tuple[subprocess.Popen, str, dict[str, Any]]:
        """Try ordered model candidates with automatic (kv_cache_dtype, ctx_len) failover."""
        errors: list[str] = []
        for candidate in self.cfg.model_candidates():
            fits, reason = self.builder.check_fit(candidate)
            if not fits:
                self.logger.warning("Skipping %s: %s.", candidate, reason)
                continue
            for ctx_len, kv_dtype, eager in self._attempt_profiles(candidate):
                try:
                    proc = self.start(candidate, timeout_sec=timeout_sec, ctx_len=ctx_len, kv_cache_dtype=kv_dtype, enforce_eager=eager)
                    return proc, candidate, self.catalog.infer(candidate)
                except Exception as exc:
                    summary = self._report_failure(candidate, ctx_len, kv_dtype, exc, send_alert=False)
                    errors.append(f"{candidate} (ctx={ctx_len}, kv={kv_dtype}): {summary}")
        detail = "\n".join(errors[-10:]) or "no candidates fit"
        LoggingManager.alert(self.logger, "All vLLM launches failed", f"{detail}\n\n{LoggingManager.tail(self.log_path, n_lines=60)}", level="ERROR")
        raise RuntimeError(f"Ada error saat menjalankan seluruh kandidat model vLLM. Cek email atau {self.log_path}")

    async def alaunch_best_model(self, timeout_sec: int = 600) -> tuple[subprocess.Popen, str, dict[str, Any]]:
        """Async variant of :meth:`launch_best_model` with smart failover and concise logs."""
        errors: list[str] = []
        for candidate in self.cfg.model_candidates():
            fits, reason = self.builder.check_fit(candidate)
            if not fits:
                self.logger.warning("Skipping %s: %s.", candidate, reason)
                continue
            for ctx_len, kv_dtype, eager in self._attempt_profiles(candidate):
                try:
                    proc = await self.astart(candidate, timeout_sec=timeout_sec, ctx_len=ctx_len, kv_cache_dtype=kv_dtype, enforce_eager=eager)
                    return proc, candidate, self.catalog.infer(candidate)
                except Exception as exc:
                    summary = self._report_failure(candidate, ctx_len, kv_dtype, exc, send_alert=False)
                    errors.append(f"{candidate} (ctx={ctx_len}, kv={kv_dtype}): {summary}")
        detail = "\n".join(errors[-10:]) or "no candidates fit"
        tail = await LoggingManager.atail(self.log_path, n_lines=60)
        LoggingManager.alert(self.logger, "All vLLM launches failed", f"{detail}\n\n{tail}", level="ERROR")
        raise RuntimeError(f"Ada error saat menjalankan seluruh kandidat model vLLM. Cek email atau {self.log_path}")

def start_vllm(
    cfg: ServerConfig,
    model_name: str,
    log_path: Path,
    logger: logging.Logger,
    builder: VLLMCommandBuilder | None = None,
    timeout_sec: int = 600,
) -> subprocess.Popen:
    """Convenience wrapper around :meth:`VLLMProcessRunner.start`."""
    runner = VLLMProcessRunner(cfg, log_path, logger)
    if builder is not None:
        runner.builder = builder
    return runner.start(model_name, timeout_sec=timeout_sec)


def launch_best_model(
    cfg: ServerConfig,
    log_path: Path,
    logger: logging.Logger,
    timeout_sec: int = 600,
) -> tuple[subprocess.Popen, str, dict[str, Any]]:
    """Convenience wrapper around :meth:`VLLMProcessRunner.launch_best_model`."""
    return VLLMProcessRunner(cfg, log_path, logger).launch_best_model(timeout_sec=timeout_sec)
