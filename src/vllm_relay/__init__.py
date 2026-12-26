"""Kilo AI Server modular package for Google Colab & Kaggle GPU runtimes."""
from __future__ import annotations

from vllm_relay.core.config import MODEL_SPECS, GPUInfo, ServerConfig, infer_model_spec
from vllm_relay.core.logging_utils import send_alert, setup_logger
from vllm_relay.core.secrets import detect_platform, read_secret
from vllm_relay.core.token import ApiTokenGenerator, TokenConfig, resolve_gateway_token
from vllm_relay.monitor.keepalive import ColabKeepAliveDisplay, KeepAliveConfig
from vllm_relay.monitor.watchdog import ServiceWatchdog
from vllm_relay.network.tunnel import TunnelManager
from vllm_relay.server.gateway import GatewayConfig, gateway_get_json, start_gateway
from vllm_relay.server.vllm_installer import VLLMPackageInstaller
from vllm_relay.server.vllm_runner import VLLMCommandBuilder, VLLMHealthClient, start_vllm

__version__ = "0.3.0"

__all__ = [
    "__version__",
    "ServerConfig",
    "GPUInfo",
    "MODEL_SPECS",
    "infer_model_spec",
    "detect_platform",
    "read_secret",
    "setup_logger",
    "send_alert",
    "TokenConfig",
    "ApiTokenGenerator",
    "resolve_gateway_token",
    "VLLMPackageInstaller",
    "VLLMCommandBuilder",
    "VLLMHealthClient",
    "start_vllm",
    "GatewayConfig",
    "gateway_get_json",
    "start_gateway",
    "TunnelManager",
    "ServiceWatchdog",
    "KeepAliveConfig",
    "ColabKeepAliveDisplay",
]
