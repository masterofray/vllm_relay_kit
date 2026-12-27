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

"""Server layer: vLLM installer, runner, and authenticated API gateway."""

from .gateway import (
    GatewayConfig,
    GatewayProcessManager,
    LegacyOllamaAdapter,
    RequestNormalizer,
    ReusableThreadingHTTPServer,
    VLLMUpstreamClient,
    create_server,
    gateway_get_json,
    start_gateway,
)
from .vllm_installer import VLLMPackageInstaller
from .vllm_runner import (
    VLLMCommandBuilder,
    VLLMHealthClient,
    VLLMProcessRunner,
    launch_best_model,
    start_vllm,
)

__all__ = [
    "VLLMPackageInstaller",
    "VLLMCommandBuilder",
    "VLLMHealthClient",
    "VLLMProcessRunner",
    "start_vllm",
    "launch_best_model",
    "GatewayConfig",
    "VLLMUpstreamClient",
    "RequestNormalizer",
    "LegacyOllamaAdapter",
    "ReusableThreadingHTTPServer",
    "GatewayProcessManager",
    "create_server",
    "gateway_get_json",
    "start_gateway",
]
