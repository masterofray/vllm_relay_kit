"""Multi-provider tunnel manager with automatic fallback: cloudflare -> ngrok -> zrok."""
from __future__ import annotations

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
from pathlib import Path
from typing import Any

from kilo_server.core.secrets import read_secret


class TunnelManager:
    """Mengelola instalasi lazy, startup, verifikasi, dan cleanup tunnel."""

    def __init__(
        self,
        target_port: int,
        order: tuple[str, ...],
        bin_dir: Path,
        log_dir: Path,
        logger: logging.Logger,
    ) -> None:
        self.target_port = int(target_port)
        self.order = order
        self.bin_dir = Path(bin_dir)
        self.log_dir = Path(log_dir)
        self.logger = logger
        self.bin_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.active_provider: str | None = None
        self.public_url: str | None = None
        self.process: subprocess.Popen | None = None
        self._ngrok_tunnel: Any | None = None

    def stop(self) -> None:
        if self._ngrok_tunnel is not None:
            try:
                from pyngrok import ngrok  # type: ignore

                ngrok.disconnect(self._ngrok_tunnel.public_url)
                ngrok.kill()
            except Exception:
                pass
            self._ngrok_tunnel = None

        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.process = None

    def is_alive(self) -> bool:
        if self.active_provider == "ngrok":
            return self._ngrok_tunnel is not None
        return self.process is not None and self.process.poll() is None

    def _download_file(self, url: str, dest: Path, timeout: int = 60) -> None:
        req = urllib.request.Request(url, headers={"User-Agent": "KiloAIServer/0.3"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as out:
            shutil.copyfileobj(resp, out)

    def _verify_public_url(self, url: str, timeout_sec: int = 20) -> bool:
        probe_url = f"{url.rstrip('/')}/v1/models"
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            try:
                req = urllib.request.Request(probe_url, headers={"User-Agent": "KiloAIServer-Probe/0.3"})
                with urllib.request.urlopen(req, timeout=6) as resp:
                    return resp.status in (200, 401)
            except urllib.error.HTTPError as exc:
                if exc.code == 401:
                    return True
                time.sleep(1.5)
            except Exception:
                time.sleep(1.5)
        return False

    # ---------- Cloudflare Quick Tunnel ----------
    def _ensure_cloudflared(self) -> str:
        existing = shutil.which("cloudflared")
        if existing:
            return existing
        bin_path = self.bin_dir / "cloudflared"
        if not bin_path.exists():
            url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
            self.logger.info("Mengunduh cloudflared...")
            self._download_file(url, bin_path)
            os.chmod(bin_path, 0o755)
        return str(bin_path)

    def _start_cloudflare(self) -> str:
        binary = self._ensure_cloudflared()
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
                self._verify_public_url(url, timeout_sec=20)
                return url
            time.sleep(1.0)
        raise RuntimeError("Timeout mendapatkan URL *.trycloudflare.com.")

    # ---------- ngrok ----------
    def _ensure_pyngrok(self) -> None:
        try:
            import pyngrok  # noqa: F401
        except ImportError:
            self.logger.info("Memasang pyngrok...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "pyngrok"])

    def _start_ngrok(self) -> str:
        token = read_secret("NGROK_AUTHTOKEN") or read_secret("NGROK_TOKEN")
        if not token:
            raise RuntimeError("NGROK_AUTHTOKEN tidak ditemukan di Secrets/Env.")
        self._ensure_pyngrok()
        from pyngrok import ngrok  # type: ignore

        ngrok.set_auth_token(token)
        tunnel = ngrok.connect(self.target_port, "http", bind_tls=True)
        self._ngrok_tunnel = tunnel
        url = str(tunnel.public_url).rstrip("/")
        if url.startswith("http://"):
            url = "https://" + url[len("http://"):]
        self._verify_public_url(url, timeout_sec=15)
        return url

    # ---------- zrok ----------
    def _ensure_zrok(self) -> str:
        existing = shutil.which("zrok")
        if existing:
            return existing
        bin_path = self.bin_dir / "zrok"
        if not bin_path.exists():
            self.logger.info("Mencari rilis terbaru zrok Linux amd64...")
            api_url = "https://api.github.com/repos/openziti/zrok/releases/latest"
            req = urllib.request.Request(api_url, headers={"User-Agent": "KiloAIServer/0.3"})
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
                raise RuntimeError("Asset zrok linux_amd64.tar.gz tidak ditemukan.")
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
                raise RuntimeError("Binary zrok tidak ditemukan di arsip.")
            os.chmod(bin_path, 0o755)
        return str(bin_path)

    def _start_zrok(self) -> str:
        token = read_secret("ZROK_TOKEN") or read_secret("ZROK_ENABLE_TOKEN")
        if not token:
            raise RuntimeError("ZROK_TOKEN tidak ditemukan di Secrets/Env.")
        binary = self._ensure_zrok()
        subprocess.run([binary, "disable"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
        en = subprocess.run([binary, "enable", "--headless", token], capture_output=True, text=True, timeout=30)
        if en.returncode != 0:
            raise RuntimeError(f"zrok enable gagal: {(en.stderr or en.stdout)[:200]}")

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
                self._verify_public_url(url, timeout_sec=15)
                return url
            time.sleep(1.0)
        raise RuntimeError("Timeout mendapatkan URL *.zrok.io.")

    # ---------- Orchestration ----------
    def start(self) -> tuple[str, str]:
        self.stop()
        errors: list[str] = []
        starters = {
            "cloudflare": self._start_cloudflare,
            "ngrok": self._start_ngrok,
            "zrok": self._start_zrok,
        }
        for provider in self.order:
            fn = starters.get(provider)
            if fn is None:
                errors.append(f"{provider}: provider tidak dikenal")
                continue
            try:
                self.logger.info("Mencoba tunnel provider: %s ...", provider)
                url = fn()
                self.active_provider = provider
                self.public_url = url
                self.logger.info("Tunnel aktif via %s -> %s", provider, url)
                return provider, url
            except Exception as exc:
                self.stop()
                msg = f"{provider}: {type(exc).__name__} - {exc}"
                errors.append(msg)
                self.logger.warning("Tunnel %s gagal (%s). Lanjut fallback...", provider, msg)
        raise RuntimeError("Semua tunnel provider gagal:\n- " + "\n- ".join(errors))
