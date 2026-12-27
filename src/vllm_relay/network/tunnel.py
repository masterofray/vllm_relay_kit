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

"""Multi-provider HTTPS tunnel manager with fallback: cloudflare -> ngrok -> zrok."""

import asyncio
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from ..core.secrets import SecretResolver


class TunnelProvider(ABC):
    """Abstract base class for tunnel provider implementations."""

    name: str = "base"

    def __init__(self, target_port: int, bin_dir: Path, log_dir: Path, logger: logging.Logger) -> None:
        self.target_port = int(target_port)
        self.bin_dir = Path(bin_dir)
        self.log_dir = Path(log_dir)
        self.logger = logger
        self.process: subprocess.Popen | None = None

    @abstractmethod
    def start(self) -> str:
        """Start the tunnel and return its public HTTPS URL."""

    def stop(self) -> None:
        """Terminate any managed tunnel subprocess."""
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.process = None

    def is_alive(self) -> bool:
        """Return ``True`` while the underlying tunnel process is running."""
        return self.process is not None and self.process.poll() is None

    def _download_file(self, url: str, dest: Path, timeout: int = 60) -> None:
        req = urllib.request.Request(url, headers={"User-Agent": "VllmRelay/0.4"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as out:
            shutil.copyfileobj(resp, out)

    def verify_public_url(self, url: str, timeout_sec: int = 20) -> bool:
        """Confirm that ``url/v1/models`` responds (HTTP 401 without token means healthy)."""
        probe_url = f"{url.rstrip('/')}/v1/models"
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            try:
                req = urllib.request.Request(probe_url, headers={"User-Agent": "VllmRelay-Probe/0.4"})
                with urllib.request.urlopen(req, timeout=6) as resp:
                    return resp.status in (200, 401)
            except urllib.error.HTTPError as exc:
                if exc.code == 401:
                    return True
                time.sleep(1.5)
            except Exception:
                time.sleep(1.5)
        return False


class CloudflareTunnelProvider(TunnelProvider):
    """Temporary Cloudflare Quick Tunnel provider (no account or secret required)."""

    name = "cloudflare"

    def _ensure_binary(self) -> str:
        existing = shutil.which("cloudflared")
        if existing:
            return existing
        bin_path = self.bin_dir / "cloudflared"
        if not bin_path.exists():
            url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
            self.logger.info("Downloading cloudflared...")
            self._download_file(url, bin_path)
            os.chmod(bin_path, 0o755)
        return str(bin_path)

    def start(self) -> str:
        binary = self._ensure_binary()
        log_path = self.log_dir / "cloudflared.log"
        log_handle = open(log_path, "w", encoding="utf-8")
        self.process = subprocess.Popen(
            [binary, "tunnel", "--url", f"http://127.0.0.1:{self.target_port}", "--no-autoupdate"],
            stdout=log_handle,
            stderr=subprocess.STDOUT,
        )
        log_handle.close()

        pattern = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
        deadline = time.time() + 45
        while time.time() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"cloudflared exited early (code={self.process.returncode}).")
            txt = log_path.read_text(encoding="utf-8", errors="replace")
            match = pattern.search(txt)
            if match:
                url = match.group(0).rstrip("/")
                self.verify_public_url(url, timeout_sec=20)
                return url
            time.sleep(1.0)
        raise RuntimeError("Timed out waiting for *.trycloudflare.com URL.")


class NgrokTunnelProvider(TunnelProvider):
    """HTTPS tunnel provider backed by ``pyngrok`` (requires ``NGROK_AUTHTOKEN``)."""

    name = "ngrok"

    def __init__(self, target_port: int, bin_dir: Path, log_dir: Path, logger: logging.Logger) -> None:
        super().__init__(target_port, bin_dir, log_dir, logger)
        self._ngrok_tunnel: Any | None = None

    def _ensure_pyngrok(self) -> None:
        try:
            import pyngrok  # noqa: F401
        except ImportError:
            self.logger.info("Installing pyngrok...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "pyngrok"])

    def start(self) -> str:
        token = SecretResolver.get("NGROK_AUTHTOKEN") or SecretResolver.get("NGROK_TOKEN")
        if not token:
            raise RuntimeError("NGROK_AUTHTOKEN not found in secrets or environment.")
        self._ensure_pyngrok()
        from pyngrok import ngrok  # type: ignore

        ngrok.set_auth_token(token)
        tunnel = ngrok.connect(self.target_port, "http", bind_tls=True)
        self._ngrok_tunnel = tunnel
        url = str(tunnel.public_url).rstrip("/")
        if url.startswith("http://"):
            url = "https://" + url[len("http://"):]
        self.verify_public_url(url, timeout_sec=15)
        return url

    def stop(self) -> None:
        if self._ngrok_tunnel is not None:
            try:
                from pyngrok import ngrok  # type: ignore

                ngrok.disconnect(self._ngrok_tunnel.public_url)
                ngrok.kill()
            except Exception:
                pass
            self._ngrok_tunnel = None
        super().stop()

    def is_alive(self) -> bool:
        return self._ngrok_tunnel is not None


class ZrokTunnelProvider(TunnelProvider):
    """Headless public zrok tunnel provider (requires ``ZROK_TOKEN``)."""

    name = "zrok"

    def _ensure_binary(self) -> str:
        existing = shutil.which("zrok")
        if existing:
            return existing
        bin_path = self.bin_dir / "zrok"
        if not bin_path.exists():
            self.logger.info("Fetching latest zrok Linux amd64 release...")
            api_url = "https://api.github.com/repos/openziti/zrok/releases/latest"
            req = urllib.request.Request(api_url, headers={"User-Agent": "VllmRelay/0.4"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                release = json.loads(resp.read().decode("utf-8"))
            asset_url = next(
                (
                    asset.get("browser_download_url")
                    for asset in release.get("assets", [])
                    if "linux_amd64" in str(asset.get("name", "")).lower()
                    and str(asset.get("name", "")).lower().endswith(".tar.gz")
                ),
                None,
            )
            if not asset_url:
                raise RuntimeError("zrok linux_amd64.tar.gz release asset not found.")
            tgz_path = self.bin_dir / "zrok_linux_amd64.tar.gz"
            self._download_file(asset_url, tgz_path)
            with tarfile.open(tgz_path, "r:gz") as tf:
                for member in tf.getmembers():
                    if Path(member.name).name == "zrok" and member.isfile():
                        f_in = tf.extractfile(member)
                        if f_in is not None:
                            bin_path.write_bytes(f_in.read())
                            break
            tgz_path.unlink(missing_ok=True)
            if not bin_path.exists():
                raise RuntimeError("zrok binary not found inside release archive.")
            os.chmod(bin_path, 0o755)
        return str(bin_path)

    def start(self) -> str:
        token = SecretResolver.get("ZROK_TOKEN") or SecretResolver.get("ZROK_ENABLE_TOKEN")
        if not token:
            raise RuntimeError("ZROK_TOKEN not found in secrets or environment.")
        binary = self._ensure_binary()
        subprocess.run([binary, "disable"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
        en = subprocess.run([binary, "enable", "--headless", token], capture_output=True, text=True, timeout=30)
        if en.returncode != 0:
            raise RuntimeError(f"zrok enable failed: {(en.stderr or en.stdout)[:200]}")

        log_path = self.log_dir / "zrok.log"
        log_handle = open(log_path, "w", encoding="utf-8")
        self.process = subprocess.Popen(
            [binary, "share", "public", "--headless", f"http://127.0.0.1:{self.target_port}"],
            stdout=log_handle,
            stderr=subprocess.STDOUT,
        )
        log_handle.close()

        pattern = re.compile(r"https://[a-zA-Z0-9._-]*zrok\.io[^\s\"']*")
        deadline = time.time() + 45
        while time.time() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"zrok exited early (code={self.process.returncode}).")
            txt = log_path.read_text(encoding="utf-8", errors="replace")
            match = pattern.search(txt)
            if match:
                url = match.group(0).rstrip("/.,;)")
                self.verify_public_url(url, timeout_sec=15)
                return url
            time.sleep(1.0)
        raise RuntimeError("Timed out waiting for *.zrok.io URL.")


class TunnelManager:
    """Orchestrates ordered tunnel fallback across Cloudflare, ngrok, and zrok."""

    DEFAULT_PROVIDERS: dict[str, type[TunnelProvider]] = {
        "cloudflare": CloudflareTunnelProvider,
        "ngrok": NgrokTunnelProvider,
        "zrok": ZrokTunnelProvider,
    }

    def __init__(
        self,
        target_port: int,
        order: tuple[str, ...],
        bin_dir: Path,
        log_dir: Path,
        logger: logging.Logger,
        providers: dict[str, type[TunnelProvider]] | None = None,
    ) -> None:
        self.target_port = int(target_port)
        self.order = order
        self.bin_dir = Path(bin_dir)
        self.log_dir = Path(log_dir)
        self.logger = logger
        self.bin_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._provider_classes = dict(providers if providers is not None else self.DEFAULT_PROVIDERS)

        self._active: TunnelProvider | None = None
        self.active_provider: str | None = None
        self.public_url: str | None = None

    def stop(self) -> None:
        """Stop the currently active tunnel provider if any."""
        if self._active is not None:
            self._active.stop()
            self._active = None

    def is_alive(self) -> bool:
        """Return ``True`` if the active tunnel provider is still healthy."""
        return self._active is not None and self._active.is_alive()

    def start(self) -> tuple[str, str]:
        """Try each provider in ``order`` and return ``(provider_name, public_url)``."""
        self.stop()
        errors: list[str] = []
        for provider_name in self.order:
            cls = self._provider_classes.get(provider_name)
            if cls is None:
                errors.append(f"{provider_name}: unknown provider")
                continue
            provider = cls(self.target_port, self.bin_dir, self.log_dir, self.logger)
            try:
                self.logger.info("Trying tunnel provider: %s...", provider_name)
                url = provider.start()
                self._active = provider
                self.active_provider = provider_name
                self.public_url = url
                self.logger.info("Tunnel active via %s -> %s", provider_name, url)
                return provider_name, url
            except Exception as exc:
                provider.stop()
                msg = f"{provider_name}: {type(exc).__name__} - {exc}"
                errors.append(msg)
                self.logger.warning("Tunnel %s failed (%s). Falling back...", provider_name, msg)
        raise RuntimeError("All tunnel providers failed:\n- " + "\n- ".join(errors))

    async def astart(self) -> tuple[str, str]:
        """Asynchronous wrapper around :meth:`start`."""
        return await asyncio.to_thread(self.start)
