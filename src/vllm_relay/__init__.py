"""Kilo AI Server modular package for Google Colab & Kaggle GPU runtimes."""
from __future__ import annotations

from kilo_server.core.config import MODEL_SPECS, GPUInfo, ServerConfig, infer_model_spec
from kilo_server.core.logging_utils import send_alert, setup_logger
from kilo_server.core.secrets import detect_platform, read_secret
from kilo_server.core.token import ApiTokenGenerator, TokenConfig, resolve_gateway_token
from kilo_server.monitor.keepalive import ColabKeepAliveDisplay, KeepAliveConfig
from kilo_server.monitor.watchdog import ServiceWatchdog
from kilo_server.network.tunnel import TunnelManager
from kilo_server.server.gateway import GatewayConfig, gateway_get_json, start_gateway
from kilo_server.server.vllm_installer import VLLMPackageInstaller
from kilo_server.server.vllm_runner import VLLMCommandBuilder, VLLMHealthClient, start_vllm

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
