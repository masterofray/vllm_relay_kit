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


"""Platform detection (Colab/Kaggle/Local) and secret resolution helpers."""

import os
import sys
from pathlib import Path
from typing import Any


def detect_platform() -> dict[str, Any]:
    """Deteksi platform eksekusi (Kaggle, Google Colab, atau lokal)."""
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


def read_secret(key: str, default: str | None = None) -> str | None:
    """Ambil secret dengan urutan: Colab Secrets -> Kaggle Secrets -> Environment Variable."""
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
