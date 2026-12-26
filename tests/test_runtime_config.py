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

from vllm_relay.core.config import ServerConfig
from vllm_relay.server.vllm_runner import VLLMCommandBuilder


def test_vllm_command_builder_cpu_and_awq():
    cfg = ServerConfig(
        primary_model="Qwen/Qwen2.5-Coder-7B-Instruct-AWQ",
        gpus=[],
    )
    builder = VLLMCommandBuilder(cfg, probe_help=False)
    cmd = builder.build_command(cfg.primary_model, ctx_len=4096)
    assert "--model" in cmd
    assert cmd[cmd.index("--model") + 1] == "Qwen/Qwen2.5-Coder-7B-Instruct-AWQ"
    assert cmd[cmd.index("--quantization") + 1] == "awq"
    assert "--device" in cmd and "cpu" in cmd
