"""Quiet vLLM package installer for Colab (uv pip) and Kaggle (pip)."""
from __future__ import annotations

import importlib
import logging
import os
import shutil
import subprocess
import sys
import time


class VLLMPackageInstaller:
    REQUIRED_PACKAGES = [
        ("vllm", "vllm"),
        ("huggingface_hub", "huggingface_hub"),
        ("pyyaml", "yaml"),
        ("openai", "openai"),
        ("mistral_common", "mistral_common"),
    ]
    OPTIONAL_PACKAGES = [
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
        self.logger.info("Instalasi %s (%s) dimulai...", label, ", ".join(packages))
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            self.logger.info("Instalasi %s selesai dalam %.1fs.", label, time.time() - started)
            return True
        tail = (result.stderr or result.stdout or "")[-600:].strip()
        if optional:
            self.logger.warning("Paket opsional %s dilewati: %s", label, tail[:220])
            return False
        raise RuntimeError(f"Instalasi {label} gagal (exit={result.returncode}): {tail}")

    def ensure_full_stack(self) -> str:
        missing = [pkg for pkg, mod in self.REQUIRED_PACKAGES if not self._is_importable(mod)]
        if missing:
            self._install_group(missing, label="full vLLM stack", optional=False)
        else:
            self.logger.info("Seluruh paket wajib vLLM sudah tersedia.")

        for pkg, mod in self.OPTIONAL_PACKAGES:
            if not self._is_importable(mod):
                self._install_group([pkg], label=f"opsional ({pkg})", optional=True)

        if self._is_importable("hf_transfer"):
            os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

        vllm_mod = importlib.import_module("vllm")
        version = getattr(vllm_mod, "__version__", "unknown")
        self.logger.info("vLLM siap digunakan: v%s.", version)
        return version
