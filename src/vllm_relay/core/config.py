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


"""Hardware detection, model catalog metadata, and centralized server configuration."""

import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .secrets import PlatformDetector

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct-AWQ"

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "Qwen/Qwen2.5-Coder-7B-Instruct-AWQ": {
        "family": "qwen2.5-coder",
        "quant": "awq",
        "disk_gb": 7.5,
        "min_vram_gb": 8.0,
        "tool_parser": "hermes",
    },
    "Qwen/Qwen3-8B-AWQ": {
        "family": "qwen3",
        "quant": "awq",
        "disk_gb": 8.5,
        "min_vram_gb": 9.0,
        "tool_parser": "hermes",
    },
    "Qwen/Qwen2.5-7B-Instruct-AWQ": {
        "family": "qwen2.5",
        "quant": "awq",
        "disk_gb": 7.5,
        "min_vram_gb": 8.0,
        "tool_parser": "hermes",
    },
    "Qwen/Qwen2.5-Coder-3B-Instruct-AWQ": {
        "family": "qwen2.5-coder",
        "quant": "awq",
        "disk_gb": 4.0,
        "min_vram_gb": 4.5,
        "tool_parser": "hermes",
    },
    "Qwen/Qwen2.5-1.5B-Instruct": {
        "family": "qwen2.5",
        "quant": None,
        "disk_gb": 4.0,
        "min_vram_gb": 4.0,
        "tool_parser": "hermes",
    },
}


@dataclass(frozen=True)
class GPUInfo:
    """Immutable metadata for a single detected NVIDIA GPU."""

    name: str
    vram_gb: float
    compute_cap: float


class ModelCatalog:
    """Catalog and heuristic estimator for Hugging Face model requirements."""

    def __init__(self, specs: dict[str, dict[str, Any]] | None = None) -> None:
        self._specs = dict(specs if specs is not None else MODEL_SPECS)

    def infer(self, model_name: str) -> dict[str, Any]:
        """Return known or inferred disk/VRAM/parser metadata for ``model_name``.

        Args:
            model_name: Hugging Face repository identifier.

        Returns:
            Dictionary with ``family``, ``quant``, ``disk_gb``, ``min_vram_gb``,
            and ``tool_parser`` keys.
        """
        if model_name in self._specs:
            return dict(self._specs[model_name])

        low = model_name.lower()
        quant = "awq" if "awq" in low else ("gptq" if "gptq" in low else None)
        if "14b" in low:
            disk_gb, min_vram = (11.0, 12.0) if quant else (30.0, 30.0)
        elif "24b" in low or "32b" in low:
            disk_gb, min_vram = (20.0, 20.0) if quant else (52.0, 50.0)
        elif "7b" in low or "8b" in low:
            disk_gb, min_vram = (7.5, 8.0) if quant else (18.0, 17.0)
        elif "3b" in low:
            disk_gb, min_vram = (4.0, 4.5) if quant else (7.5, 7.5)
        else:
            disk_gb, min_vram = (6.0, 6.0)

        family = (
            "qwen3" if "qwen3" in low else
            ("qwen2.5" if "qwen2.5" in low else ("mistral" if "mistral" in low else "generic"))
        )
        tool_parser = "hermes" if family.startswith("qwen") else ("mistral" if family == "mistral" else None)
        return {
            "family": family,
            "quant": quant,
            "disk_gb": disk_gb,
            "min_vram_gb": min_vram,
            "tool_parser": tool_parser,
        }


class HardwareDetector:
    """Queries NVIDIA GPU inventory via ``nvidia-smi`` without requiring PyTorch."""

    @staticmethod
    def detect_gpus() -> list[GPUInfo]:
        """Return detected NVIDIA GPUs, or an empty list on CPU-only machines."""
        if not shutil.which("nvidia-smi"):
            return []
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=10,
            ).strip()
            if not out:
                return []
            gpus: list[GPUInfo] = []
            for line in out.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 2:
                    continue
                name = parts[0]
                vram_gb = float(parts[1]) / 1024.0
                try:
                    cc = float(parts[2])
                except (IndexError, ValueError):
                    cc = 7.5
                gpus.append(GPUInfo(name=name, vram_gb=round(vram_gb, 2), compute_cap=cc))
            return gpus
        except Exception:
            return []


def infer_model_spec(model_name: str) -> dict[str, Any]:
    """Convenience wrapper around :meth:`ModelCatalog.infer`."""
    return ModelCatalog().infer(model_name)


def detect_gpus() -> list[GPUInfo]:
    """Convenience wrapper around :meth:`HardwareDetector.detect_gpus`."""
    return HardwareDetector.detect_gpus()


@dataclass
class ServerConfig:
    """Central configuration object shared across all ``vllm_relay`` layers.

    Attributes:
        primary_model: Preferred Hugging Face model ID to serve.
        default_ctx_len: Desired maximum context window length.
        enable_openai_compat: Enable ``/v1/*`` OpenAI-compatible routes on gateway.
        enable_thinking: Default thinking toggle for Qwen3 models.
        tool_call_parser: Parser choice (``auto``, ``none``, or explicit vLLM parser).
        enable_chunked_prefill: Pass ``--enable-chunked-prefill`` when supported.
        vllm_host: Loopback bind host for vLLM (should stay ``127.0.0.1``).
        vllm_port: Loopback bind port for vLLM.
        gateway_host: Bind host for the authenticated gateway.
        gateway_port: Bind port for the authenticated gateway.
        auto_generate_api_key: Auto-generate a CSPRNG key when no secret exists.
        api_key_length: Total length of generated API keys (minimum 24).
        show_api_key: Controls whether notebooks display the full key or masked text.
        tunnel_order: Ordered tuple of tunnel providers to try.
        keep_tunnel_on_min: Auto-stop countdown duration in minutes.
        hard_kill_on_timeout: Unassign Colab / SIGKILL kernel when timer expires.
        keep_alive_refresh_sec: Dashboard refresh interval in seconds.
        send_shutdown_email: Email metrics and log tails on shutdown when configured.
        shutdown_email_to: Optional recipient email address override.
    """

    primary_model: str = DEFAULT_MODEL_ID
    default_ctx_len: int = 8192
    enable_openai_compat: bool = True
    enable_thinking: bool = False
    tool_call_parser: str = "auto"
    enable_chunked_prefill: bool = True

    vllm_host: str = "127.0.0.1"
    vllm_port: int = 8000
    gateway_host: str = "0.0.0.0"
    gateway_port: int = 11435

    auto_generate_api_key: bool = True
    api_key_length: int = 36
    show_api_key: bool = True

    tunnel_order: tuple[str, ...] = ("cloudflare", "ngrok", "zrok")

    keep_tunnel_on_min: int = 70
    hard_kill_on_timeout: bool = True
    keep_alive_refresh_sec: float = 30.0
    send_shutdown_email: bool = False
    shutdown_email_to: str = ""

    platform: dict[str, Any] = field(default_factory=PlatformDetector.detect)
    gpus: list[GPUInfo] = field(default_factory=HardwareDetector.detect_gpus)

    def __post_init__(self) -> None:
        if self.keep_tunnel_on_min <= 0:
            raise ValueError("keep_tunnel_on_min must be greater than 0 minutes.")
        if self.api_key_length < 24:
            raise ValueError("api_key_length must be at least 24 characters.")
        if not self.tunnel_order:
            self.tunnel_order = ("cloudflare", "ngrok", "zrok")

    @property
    def platform_name(self) -> str:
        """Human-readable runtime platform name."""
        return str(self.platform["name"])

    @property
    def is_colab(self) -> bool:
        """Return ``True`` when running inside Google Colab."""
        return bool(self.platform["is_colab"])

    @property
    def is_kaggle(self) -> bool:
        """Return ``True`` when running inside Kaggle."""
        return bool(self.platform["is_kaggle"])

    @property
    def work_dir(self) -> Path:
        """Working directory for logs, downloaded tunnel binaries, and token files."""
        p = Path(self.platform["work_dir"])
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def log_dir(self) -> Path:
        """Directory storing server, gateway, and tunnel logs."""
        p = self.work_dir / "logs"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def bin_dir(self) -> Path:
        """Directory storing lazily downloaded tunnel executables."""
        p = self.work_dir / "bin"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def disk_mount_path(self) -> str:
        """Filesystem mount path used for free-disk checks."""
        return str(self.platform["disk_mount"])

    @property
    def effective_mode(self) -> str:
        """Execution mode: ``'gpu'`` if NVIDIA GPUs are present, else ``'cpu'``."""
        return "gpu" if self.gpus else "cpu"

    @property
    def gpu_count(self) -> int:
        """Total number of detected GPUs."""
        return len(self.gpus)

    @property
    def per_gpu_vram_gb(self) -> float:
        """Smallest VRAM capacity across detected GPUs in GB."""
        return min((g.vram_gb for g in self.gpus), default=0.0)

    @property
    def total_vram_gb(self) -> float:
        """Combined VRAM capacity across all detected GPUs in GB."""
        return sum(g.vram_gb for g in self.gpus)

    @property
    def min_compute_cap(self) -> float:
        """Lowest CUDA compute capability across detected GPUs."""
        return min((g.compute_cap for g in self.gpus), default=0.0)

    @property
    def effective_tp_size(self) -> int:
        """Tensor-parallel size derived from available multi-GPU VRAM."""
        return 2 if (self.gpu_count >= 2 and self.total_vram_gb >= 28.0) else 1

    @property
    def effective_gpu_mem_util(self) -> float:
        """Safe ``--gpu-memory-utilization`` fraction based on GPU memory."""
        if not self.gpus:
            return 0.0
        if self.effective_tp_size >= 2:
            return 0.88
        return 0.90 if self.per_gpu_vram_gb >= 14.0 else 0.85

    @property
    def effective_max_num_seqs(self) -> int:
        """Concurrent sequence limit suited for available VRAM."""
        if not self.gpus:
            return 2
        return 16 if self.effective_tp_size >= 2 else 8

    @property
    def effective_ctx_len(self) -> int:
        """Context window capped automatically for smaller GPUs or CPU."""
        if not self.gpus:
            return min(self.default_ctx_len, 2048)
        if self.effective_tp_size >= 2:
            return min(self.default_ctx_len, 16384)
        return min(self.default_ctx_len, 8192)

    @property
    def enforce_eager(self) -> bool:
        """Enable eager mode on Turing (T4) GPUs or CPU for runtime stability."""
        return (not self.gpus) or (0 < self.min_compute_cap < 8.0)

    def model_candidates(self) -> list[str]:
        """Return deduplicated ordered model fallback candidates."""
        return list(
            dict.fromkeys(
                [
                    self.primary_model,
                    "Qwen/Qwen2.5-Coder-7B-Instruct-AWQ",
                    "Qwen/Qwen2.5-7B-Instruct-AWQ",
                    "Qwen/Qwen2.5-Coder-3B-Instruct-AWQ",
                    "Qwen/Qwen2.5-1.5B-Instruct",
                ]
            )
        )
