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

"""Quiet vLLM dependency installer supporting Colab (uv pip) and Kaggle (pip)."""

import asyncio
import importlib
import logging
import os
import shutil
import subprocess
import sys
import time


class VLLMPackageInstaller:
    """Installs required and optional vLLM packages inside Colab or Kaggle runtimes."""

    REQUIRED_PACKAGES: list[tuple[str, str]] = [
        ("vllm", "vllm"),
        ("huggingface_hub", "huggingface_hub"),
        ("pyyaml", "yaml"),
        ("openai", "openai"),
        ("mistral_common", "mistral_common"),
    ]
    OPTIONAL_PACKAGES: list[tuple[str, str]] = [
        ("hf_transfer", "hf_transfer"),
        ("autoawq", "awq"),
    ]

    def __init__(self, logger: logging.Logger, is_kaggle: bool = False) -> None:
        self.logger = logger
        self.is_kaggle = is_kaggle
        self.installer_cmd = self._detect_installer()

    def _detect_installer(self) -> list[str]:
        if shutil.which("uv") and not self.is_kaggle:
            return ["uv", "pip", "install", "--system", "--quiet"]
        return [sys.executable, "-m", "pip", "install", "--quiet"]

    @staticmethod
    def _is_importable(module_name: str) -> bool:
        try:
            importlib.import_module(module_name)
            return True
        except Exception:
            return False

    def _install_group(self, packages: list[str], label: str, optional: bool = False) -> bool:
        if not packages:
            return True
        cmd = self.installer_cmd + packages
        started = time.time()
        self.logger.info("Installing %s (%s)...", label, ", ".join(packages))
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            self.logger.info("Finished installing %s in %.1fs.", label, time.time() - started)
            return True
        tail = (result.stderr or result.stdout or "")[-600:].strip()
        if optional:
            self.logger.warning("Skipping optional package %s: %s", label, tail[:220])
            return False
        raise RuntimeError(f"Failed installing {label} (exit={result.returncode}): {tail}")

    def ensure_full_stack(self) -> str:
        """Ensure all required vLLM packages are installed and return the active version."""
        missing = [pkg for pkg, mod in self.REQUIRED_PACKAGES if not self._is_importable(mod)]
        if missing:
            self._install_group(missing, label="full vLLM stack", optional=False)
        else:
            self.logger.info("All required vLLM packages are already installed.")

        for pkg, mod in self.OPTIONAL_PACKAGES:
            if not self._is_importable(mod):
                self._install_group([pkg], label=f"optional ({pkg})", optional=True)

        if self._is_importable("hf_transfer"):
            os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

        vllm_mod = importlib.import_module("vllm")
        version = getattr(vllm_mod, "__version__", "unknown")
        self.logger.info("vLLM ready: v%s.", version)
        return version

    async def aensure_full_stack(self) -> str:
        """Asynchronous wrapper for :meth:`ensure_full_stack`."""
        return await asyncio.to_thread(self.ensure_full_stack)
