"""vLLM CLI builder, health checker, and model-fallback launcher."""
from __future__ import annotations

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

from kilo_server.core.config import ServerConfig, infer_model_spec
from kilo_server.core.logging_utils import send_alert, tail_file


class VLLMCommandBuilder:
    """Menyusun perintah CLI vLLM yang aman terhadap perbedaan versi flag & kapasitas GPU."""

    def __init__(self, cfg: ServerConfig, probe_help: bool = True) -> None:
        self.cfg = cfg
        self.probe_help = probe_help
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
        spec = infer_model_spec(model_name)
        free_gb = shutil.disk_usage(self.cfg.disk_mount_path).free / (1024.0 ** 3)
        if free_gb < spec["disk_gb"]:
            return False, f"butuh ~{spec['disk_gb']:.1f}GB disk di {self.cfg.disk_mount_path}, tersedia {free_gb:.1f}GB"
        if self.cfg.effective_mode == "gpu" and self.cfg.total_vram_gb < spec["min_vram_gb"]:
            return False, f"butuh ~{spec['min_vram_gb']:.1f}GB VRAM, tersedia {self.cfg.total_vram_gb:.1f}GB"
        return True, "ok"

    def resolve_context_len(self, model_name: str) -> int:
        ctx = self.cfg.effective_ctx_len
        low = model_name.lower()
        if self.cfg.effective_mode == "gpu" and self.cfg.gpu_count == 1 and self.cfg.per_gpu_vram_gb < 20:
            if any(k in low for k in ("14b", "24b", "32b")):
                return min(ctx, 4096)
        return ctx

    def build_command(self, model_name: str, ctx_len: int | None = None, tp_size: int | None = None) -> list[str]:
        spec = infer_model_spec(model_name)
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

        if self.cfg.effective_mode == "gpu":
            cmd.extend([
                "--gpu-memory-utilization", f"{self.cfg.effective_gpu_mem_util:.2f}",
                "--max-num-seqs", str(max(1, self.cfg.effective_max_num_seqs)),
            ])
            if self.cfg.enable_chunked_prefill and self._supports_flag("--enable-chunked-prefill"):
                cmd.append("--enable-chunked-prefill")
            if self.cfg.enforce_eager and self._supports_flag("--enforce-eager"):
                cmd.append("--enforce-eager")
        else:
            cmd.extend(["--device", "cpu"])

        tool_parser = (
            spec.get("tool_parser")
            if self.cfg.tool_call_parser == "auto"
            else (None if self.cfg.tool_call_parser == "none" else self.cfg.tool_call_parser)
        )
        if tool_parser and self._supports_flag("--enable-auto-tool-choice") and self._supports_flag("--tool-call-parser"):
            cmd.extend(["--enable-auto-tool-choice", "--tool-call-parser", tool_parser])
        return cmd


class VLLMHealthClient:
    def __init__(self, host: str, port: int, log_file_path: Path) -> None:
        self.base_url = f"http://{host}:{port}"
        self.log_file_path = log_file_path

    def request_json(self, path: str, timeout: float = 10.0) -> dict[str, Any]:
        with urllib.request.urlopen(f"{self.base_url}{path}", timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}

    def wait_until_ready(self, timeout_sec: int = 420, process: subprocess.Popen | None = None) -> None:
        deadline = time.time() + timeout_sec
        last_error = None
        while time.time() < deadline:
            if process is not None and process.poll() is not None:
                raise RuntimeError(
                    f"vLLM berhenti lebih awal (exit={process.returncode}).\n{tail_file(self.log_file_path)}"
                )
            try:
                with urllib.request.urlopen(f"{self.base_url}/health", timeout=5) as resp:
                    if resp.status == 200:
                        self.request_json("/v1/models", timeout=5)
                        return
            except Exception as exc:
                last_error = type(exc).__name__
                time.sleep(3)
        raise RuntimeError(f"vLLM tidak siap dalam {timeout_sec}s ({last_error}).\n{tail_file(self.log_file_path)}")


def start_vllm(
    cfg: ServerConfig,
    model_name: str,
    log_path: Path,
    logger: logging.Logger,
    builder: VLLMCommandBuilder | None = None,
    timeout_sec: int = 420,
) -> subprocess.Popen:
    """Jalankan server vLLM pada loopback privat dan tunggu hingga endpoint /health & /v1/models siap."""
    cmd_builder = builder or VLLMCommandBuilder(cfg)
    ctx_len = cmd_builder.resolve_context_len(model_name)
    cmd = cmd_builder.build_command(model_name, ctx_len=ctx_len)

    env = os.environ.copy()
    env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    if cfg.effective_mode == "gpu" and 0 < cfg.min_compute_cap < 8.0:
        env.setdefault("VLLM_USE_V1", "0")

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_handle = open(log_path, "a", encoding="utf-8")
    logger.info("Memulai vLLM: model=%s | ctx=%d | tp=%d", model_name, ctx_len, cfg.effective_tp_size)
    process = subprocess.Popen(cmd, env=env, stdout=log_handle, stderr=subprocess.STDOUT)
    health = VLLMHealthClient(cfg.vllm_host, cfg.vllm_port, log_path)
    try:
        health.wait_until_ready(timeout_sec=timeout_sec, process=process)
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

    logger.info("vLLM aktif (PID=%s, model=%s).", process.pid, model_name)
    return process


def launch_best_model(
    cfg: ServerConfig,
    log_path: Path,
    logger: logging.Logger,
    timeout_sec: int = 420,
) -> tuple[subprocess.Popen, str, dict[str, Any]]:
    """Mencoba daftar kandidat model secara berurutan sampai salah satu berhasil dijalankan."""
    builder = VLLMCommandBuilder(cfg)
    for candidate in cfg.model_candidates():
        fits, reason = builder.check_fit(candidate)
        if not fits:
            logger.warning("Lewati %s: %s.", candidate, reason)
            continue
        try:
            proc = start_vllm(cfg, candidate, log_path, logger, builder=builder, timeout_sec=timeout_sec)
            return proc, candidate, infer_model_spec(candidate)
        except Exception as exc:
            logger.warning("Gagal meluncurkan %s (%s). Mencoba fallback berikutnya...", candidate, type(exc).__name__)

    send_alert(logger, "All vLLM launches failed", f"Candidates: {cfg.model_candidates()}", level="ERROR")
    raise RuntimeError(f"Tidak ada model vLLM yang berhasil dijalankan. Cek log: {log_path}")
