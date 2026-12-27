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


"""Core foundation layer for ``vllm_relay``.

Exports platform detection, secret resolution, logging utilities, hardware/model
configuration, and cryptographically secure API key generation.
"""

from .config import (
    DEFAULT_MODEL_ID,
    FALLBACK_MODEL,
    MAX_MODEL_LEN,
    KV_CACHE_DTYPE,
    DEFAULT_TOOL_CALL_PARSER,
    MODEL_SPECS,
    GPUInfo,
    HardwareDetector,
    ModelCatalog,
    ServerConfig,
    detect_gpus,
    infer_model_spec,
)
from .logging_utils import LoggingManager, send_alert, setup_logger, tail_file
from .secrets import PlatformDetector, SecretResolver, detect_platform, read_secret
from .token import ApiTokenGenerator, TokenConfig, TokenService, resolve_gateway_token

__all__ = [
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
]
