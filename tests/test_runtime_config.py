#!/usr/bin/env python3
"""Unit tests for vLLM command builder, async tunnel fallback, watchdog, and keepalive."""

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
    ColabKeepAliveDisplay,
    GPUInfo,
    KeepAliveConfig,
    ServerConfig,
    ServiceWatchdog,
    TunnelManager,
    TunnelProvider,
    VLLMCommandBuilder,
    gateway_get_json,
    setup_logger,
)


def test_vllm_command_builder_cpu_and_awq() -> None:
    """CPU mode passes --device cpu and preserves AWQ quantization flags."""
    cfg = ServerConfig(primary_model="Qwen/Qwen2.5-Coder-7B-Instruct-AWQ", gpus=[])
    builder = VLLMCommandBuilder(cfg, probe_help=False)
    cmd = builder.build_command(cfg.primary_model, ctx_len=4096)
    assert "--model" in cmd
    assert cmd[cmd.index("--model") + 1] == "Qwen/Qwen2.5-Coder-7B-Instruct-AWQ"
    assert cmd[cmd.index("--quantization") + 1] == "awq"
    assert "--device" in cmd and "cpu" in cmd


def test_vllm_command_builder_t4_half_dtype() -> None:
    """Turing T4 GPU selects half dtype and eager mode automatically."""
    cfg = ServerConfig(
        primary_model="Qwen/Qwen2.5-Coder-7B-Instruct-AWQ",
        gpus=[GPUInfo("Tesla T4", 15.0, 7.5)],
    )
    builder = VLLMCommandBuilder(cfg, probe_help=False)
    cmd = builder.build_command(cfg.primary_model, ctx_len=8192)
    assert cmd[cmd.index("--dtype") + 1] == "half"
    assert "--enforce-eager" in cmd


def test_tunnel_manager_async_fallback(tmp_path: Path) -> None:
    """TunnelManager.astart skips failing providers and activates the next healthy one."""
    class FailProvider(TunnelProvider):
        name = "fail"

        def start(self) -> str:
            raise RuntimeError("simulated error")

    class OkProvider(TunnelProvider):
        name = "ok"

        def start(self) -> str:
            return "https://ok-tunnel.example.com"

        def is_alive(self) -> bool:
            return True

    logger = setup_logger()
    tm = TunnelManager(
        target_port=11435,
        order=("fail", "ok"),
        bin_dir=tmp_path / "bin",
        log_dir=tmp_path / "logs",
        logger=logger,
        providers={"fail": FailProvider, "ok": OkProvider},
    )

    prov, url = asyncio.run(tm.astart())
    assert prov == "ok"
    assert url == "https://ok-tunnel.example.com"
    assert tm.is_alive()
    tm.stop()
    assert not tm.is_alive()


def test_watchdog_async_start_and_stop() -> None:
    """ServiceWatchdog.arun enters running state and exits cleanly when stopped."""
    async def _run() -> None:
        wd = ServiceWatchdog(logger=setup_logger(), check_interval_sec=5.0)
        task = asyncio.create_task(wd.arun())
        await asyncio.sleep(0.05)
        assert wd.is_running()
        wd.stop()
        await asyncio.wait_for(task, timeout=2.0)
        assert not wd.is_running()

    asyncio.run(_run())


def test_keepalive_countdown_formatting() -> None:
    """KeepAlive helper formats remaining seconds into HH:MM:SS."""
    ka = ColabKeepAliveDisplay(
        config=KeepAliveConfig(refresh_sec=30.0, use_html_card=False),
        platform_name="Local/Other",
        is_colab=False,
        gateway_base_url="http://127.0.0.1:11435",
        gateway_token="kilo_dummy_token_at_least_24_chars",
        active_model="fake-model",
        public_url_getter=lambda: "https://demo.example.com",
        tunnel_provider_getter=lambda: "cloudflare",
        probe_get_json=gateway_get_json,
        keep_tunnel_on_min=10,
    )
    assert ka._format_countdown(3661) == "01:01:01"
