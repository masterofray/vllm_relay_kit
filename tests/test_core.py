#!/usr/bin/env python3
"""Unit tests for vllm_relay.core (config, catalog, secrets, logging, and tokens)."""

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

import asyncio
from pathlib import Path

from vllm_relay import (
    ApiTokenGenerator,
    GPUInfo,
    LoggingManager,
    ModelCatalog,
    PlatformDetector,
    ServerConfig,
    TokenConfig,
    TokenService,
    infer_model_spec,
)


def test_token_generator_length_and_url_safety() -> None:
    """Sync token generator produces URL-safe tokens with exact requested length."""
    gen = ApiTokenGenerator(TokenConfig(length=36, prefix="kilo_"))
    tok = gen.generate()
    assert tok.startswith("kilo_")
    assert len(tok) == 36
    assert all(ch.isalnum() or ch in "-_" for ch in tok)


def test_token_generator_and_service_async(tmp_path: Path) -> None:
    """Async token generation and TokenService resolution persist key with secure mode."""
    async def _run() -> tuple[str, str, str]:
        gen = ApiTokenGenerator(TokenConfig(length=32, prefix="kilo_"))
        tok = await gen.agenerate()
        svc = TokenService(length=36, auto_generate=True, token_file=tmp_path / ".kilo_api_key")
        resolved, source = await svc.aresolve()
        return tok, resolved, source

    tok, resolved, source = asyncio.run(_run())
    assert tok.startswith("kilo_") and len(tok) == 32
    assert len(resolved) >= 24
    assert source
    assert (tmp_path / ".kilo_api_key").read_text(encoding="utf-8") == resolved


def test_model_catalog_and_infer_spec() -> None:
    """Known and custom Hugging Face model names resolve expected specs."""
    spec = infer_model_spec("Qwen/Qwen2.5-Coder-7B-Instruct-AWQ")
    assert spec["quant"] == "awq"
    assert spec["tool_parser"] == "hermes"

    unknown = ModelCatalog().infer("org/custom-14b-awq")
    assert unknown["quant"] == "awq"
    assert unknown["min_vram_gb"] == 12.0


def test_server_config_defaults_and_hardware_properties() -> None:
    """ServerConfig computes safe T4 and dual-GPU settings."""
    cfg_cpu = ServerConfig(keep_tunnel_on_min=45, api_key_length=32, gpus=[])
    assert cfg_cpu.tunnel_order == ("cloudflare", "ngrok", "zrok")
    assert cfg_cpu.effective_mode == "cpu"
    assert cfg_cpu.effective_tp_size == 1
    assert cfg_cpu.model_candidates()[0] == cfg_cpu.primary_model

    cfg_2xt4 = ServerConfig(gpus=[GPUInfo("T4", 15.0, 7.5), GPUInfo("T4", 15.0, 7.5)])
    assert cfg_2xt4.effective_mode == "gpu"
    assert cfg_2xt4.effective_tp_size == 2
    assert cfg_2xt4.enforce_eager is True


def test_platform_detector_and_logging_tail(tmp_path: Path) -> None:
    """PlatformDetector returns required keys and LoggingManager tails safely."""
    info = PlatformDetector.detect()
    assert {"name", "is_kaggle", "is_colab", "work_dir", "disk_mount"} <= set(info.keys())

    log_file = tmp_path / "sample.log"
    log_file.write_text("\n".join(f"line-{i}" for i in range(10)), encoding="utf-8")
    assert LoggingManager.tail(log_file, n_lines=3) == "line-7\nline-8\nline-9"
