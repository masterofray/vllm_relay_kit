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


"""Platform detection and multi-source secret resolution utilities."""

import os
import sys
from pathlib import Path
from typing import Any


class PlatformDetector:
    """Detects whether code is running on Kaggle, Google Colab, or a local host."""

    @staticmethod
    def detect() -> dict[str, Any]:
        """Inspect runtime indicators and return platform metadata.

        Returns:
            Dictionary containing ``name``, ``is_kaggle``, ``is_colab``,
            ``work_dir``, and ``disk_mount`` paths.
        """
        is_kaggle = bool(os.getenv("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").exists())
        is_colab = ("google.colab" in sys.modules) or Path("/content").exists()
        name = "Kaggle" if is_kaggle else ("Colab" if is_colab else "Local/Other")

        if is_kaggle and Path("/kaggle/working").exists():
            work_dir = Path("/kaggle/working/kilo_ai_server")
            disk_mount = "/kaggle/working"
        elif is_colab and Path("/content").exists():
            work_dir = Path("/content/kilo_ai_server")
            disk_mount = "/content"
        else:
            work_dir = Path.cwd() / "kilo_ai_server"
            disk_mount = "/"

        return {
            "name": name,
            "is_kaggle": is_kaggle,
            "is_colab": is_colab,
            "work_dir": work_dir,
            "disk_mount": disk_mount,
        }


class SecretResolver:
    """Resolves secrets from Colab Secrets, Kaggle Secrets, or environment variables."""

    @staticmethod
    def get(key: str, default: str | None = None) -> str | None:
        """Retrieve a secret value using platform-aware fallback ordering.

        Lookup order:
            1. Google Colab ``userdata`` secrets.
            2. Kaggle ``UserSecretsClient`` secrets.
            3. OS environment variables.

        Args:
            key: Secret variable name.
            default: Fallback value returned if the secret is missing or empty.

        Returns:
            Stripped secret string, or ``default`` when unavailable.
        """
        try:
            from google.colab import userdata  # type: ignore

            val = userdata.get(key)
            if val is not None and str(val).strip():
                return str(val).strip()
        except Exception:
            pass

        try:
            from kaggle_secrets import UserSecretsClient  # type: ignore

            val = UserSecretsClient().get_secret(key)
            if val is not None and str(val).strip():
                return str(val).strip()
        except Exception:
            pass

        env_val = os.getenv(key)
        if env_val is not None and env_val.strip():
            return env_val.strip()

        return default


def detect_platform() -> dict[str, Any]:
    """Convenience wrapper around :meth:`PlatformDetector.detect`."""
    return PlatformDetector.detect()


def read_secret(key: str, default: str | None = None) -> str | None:
    """Convenience wrapper around :meth:`SecretResolver.get`."""
    return SecretResolver.get(key, default=default)
