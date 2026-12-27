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

"""vllm_relay: Modular vLLM inference server, authenticated gateway, and tunnel kit.

Provides layered components designed for Google Colab and Kaggle GPU runtimes:
- ``core``: Platform detection, secrets, logging, hardware/model config, and API keys.
- ``server``: vLLM installer, command builder/launcher, and authenticated HTTP gateway.
- ``network``: Multi-provider HTTPS tunnel manager with fallback (cloudflare -> ngrok -> zrok).
- ``monitor``: Watchdog auto-restarter and keep-alive dashboard with runtime auto-stop.
"""

from .core import (
    DEFAULT_MODEL_ID,
    FALLBACK_MODEL,
    MAX_MODEL_LEN,
    KV_CACHE_DTYPE,
    DEFAULT_TOOL_CALL_PARSER,
    MODEL_SPECS,
    ApiTokenGenerator,
    GPUInfo,
    HardwareDetector,
    LoggingManager,
    ModelCatalog,
    PlatformDetector,
    SecretResolver,
    ServerConfig,
    TokenConfig,
    TokenService,
    detect_gpus,
    detect_platform,
    infer_model_spec,
    read_secret,
    resolve_gateway_token,
    send_alert,
    setup_logger,
    tail_file,
)
from .monitor import ColabKeepAliveDisplay, KeepAliveConfig, ServiceWatchdog
from .network import (
    CloudflareTunnelProvider,
    NgrokTunnelProvider,
    TunnelManager,
    TunnelProvider,
    ZrokTunnelProvider,
)
from .server import (
    GatewayConfig,
    GatewayProcessManager,
    LegacyOllamaAdapter,
    RequestNormalizer,
    ReusableThreadingHTTPServer,
    VLLMCommandBuilder,
    VLLMHealthClient,
    VLLMPackageInstaller,
    VLLMProcessRunner,
    VLLMUpstreamClient,
    create_server,
    gateway_get_json,
    launch_best_model,
    start_gateway,
    start_vllm,
)

__version__ = "0.4.0"

__all__ = [
    "__version__",
    # core
    "DEFAULT_MODEL_ID",
    "FALLBACK_MODEL",
    "MAX_MODEL_LEN",
    "KV_CACHE_DTYPE",
    "DEFAULT_TOOL_CALL_PARSER",
    "MODEL_SPECS",
    "PlatformDetector",
    "SecretResolver",
    "LoggingManager",
    "HardwareDetector",
    "ModelCatalog",
    "GPUInfo",
    "ServerConfig",
    "TokenConfig",
    "ApiTokenGenerator",
    "TokenService",
    "detect_platform",
    "read_secret",
    "setup_logger",
    "send_alert",
    "tail_file",
    "detect_gpus",
    "infer_model_spec",
    "resolve_gateway_token",
    # server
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
    # network
    "TunnelProvider",
    "CloudflareTunnelProvider",
    "NgrokTunnelProvider",
    "ZrokTunnelProvider",
    "TunnelManager",
    # monitor
    "ServiceWatchdog",
    "KeepAliveConfig",
    "ColabKeepAliveDisplay",
]
