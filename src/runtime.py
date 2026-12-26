from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

DEFAULT_MODEL_ID = "Qwen/Qwen3-8B-AWQ"
DEFAULT_MODEL_ALIAS = "qwen3-8b-awq"


@dataclass
class GPUInfo:
    name: str
    capability: tuple[int, int]
    memory_gb: float


def detect_gpus() -> list[GPUInfo]:
    try:
        import torch
    except Exception as exc:
        raise RuntimeError(
            "PyTorch tidak dapat di-import. Pilih runtime GPU, lalu jalankan ulang notebook."
        ) from exc
    if not torch.cuda.is_available():
        raise RuntimeError(
            "GPU CUDA tidak terdeteksi. Aktifkan GPU accelerator pada Colab/Kaggle."
        )
    items: list[GPUInfo] = []
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        items.append(
            GPUInfo(
                name=props.name,
                capability=torch.cuda.get_device_capability(index),
                memory_gb=round(props.total_memory / (1024**3), 2),
            )
        )
    return items


def _tail(path: Path, lines: int = 50) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except OSError:
        return "(log file not available)"


def _terminate_process(proc: subprocess.Popen | None, label: str, timeout: float = 8.0) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(proc.pid, 15)
        else:
            proc.terminate()
        proc.wait(timeout=timeout)
    except Exception:
        try:
            if os.name == "posix":
                os.killpg(proc.pid, 9)
            else:
                proc.kill()
            proc.wait(timeout=3)
        except Exception:
            pass


class KiloServerRuntime:
    """Manage vLLM, the authenticated reverse proxy, and the public tunnel."""

    def __init__(self, work_dir: str | Path = ".") -> None:
        self.work_dir = Path(work_dir).resolve()
        self.log_dir = self.work_dir / "logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.model_id = os.getenv("KILO_MODEL_ID", DEFAULT_MODEL_ID)
        self.model_alias = os.getenv("KILO_MODEL_ALIAS", DEFAULT_MODEL_ALIAS)
        self.context_length = int(os.getenv("KILO_MAX_MODEL_LEN", "8192"))
        self.gpu_memory_utilization = float(os.getenv("KILO_GPU_MEMORY_UTILIZATION", "0.88"))
        self.max_num_seqs = int(os.getenv("KILO_MAX_NUM_SEQS", "1"))
        self.tool_call_parser = os.getenv("KILO_TOOL_CALL_PARSER", "qwen3")
        self.vllm_host = "127.0.0.1"
        self.vllm_port = int(os.getenv("KILO_VLLM_PORT", "8000"))
        self.gateway_host = "127.0.0.1"
        self.gateway_port = int(os.getenv("KILO_GATEWAY_PORT", "8765"))
        self.api_key = os.getenv("KILO_SERVER_API_KEY", "")
        self.vllm_proc: subprocess.Popen | None = None
        self.gateway_proc: subprocess.Popen | None = None
        self.tunnel_proc: subprocess.Popen | None = None
        self.ngrok_tunnel: Any = None
        self.tunnel_provider: str | None = None
        self.public_url: str | None = None
        self.gpus: list[GPUInfo] = []

    def inspect_hardware(self) -> list[GPUInfo]:
        self.gpus = detect_gpus()
        minimum = min(gpu.capability for gpu in self.gpus)
        if minimum < (7, 5):
            gpu_names = ", ".join(
                f"{gpu.name} (compute {gpu.capability[0]}.{gpu.capability[1]}, {gpu.memory_gb} GB)"
                for gpu in self.gpus
            )
            raise RuntimeError(
                "GPU tidak kompatibel dengan wheel vLLM saat ini. Terdeteksi: "
                f"{gpu_names}. vLLM saat ini meminta NVIDIA compute capability >= 7.5; "
                "Tesla P100 (6.0) dan V100 (7.0) tidak didukung. Gunakan runtime dengan T4/L4/A100 "
                "atau GPU yang lebih baru, atau ganti backend di luar notebook ini."
            )
        return self.gpus

    def _vllm_command(self) -> list[str]:
        command = [
            "vllm", "serve", self.model_id,
            "--host", self.vllm_host,
            "--port", str(self.vllm_port),
            "--served-model-name", self.model_alias,
            "--dtype", "half",
            "--max-model-len", str(self.context_length),
            "--gpu-memory-utilization", str(self.gpu_memory_utilization),
            "--max-num-seqs", str(self.max_num_seqs),
            "--enable-auto-tool-choice",
            "--tool-call-parser", self.tool_call_parser,
        ]
        if "-awq" in self.model_id.lower() or self.model_id.lower().endswith("awq"):
            command.extend(["--quantization", "awq"])
        return command

    @staticmethod
    def _wait_http(url: str, timeout: int, proc: subprocess.Popen | None = None,
                   headers: dict[str, str] | None = None) -> None:
        deadline = time.monotonic() + timeout
        last_error = "not started"
        while time.monotonic() < deadline:
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(f"Process exited early (exit={proc.returncode}).")
            try:
                response = requests.get(url, headers=headers or {}, timeout=5)
                if response.status_code == 200:
                    return
                last_error = f"HTTP {response.status_code}"
            except requests.RequestException as exc:
                last_error = type(exc).__name__
            time.sleep(2)
        raise TimeoutError(f"Endpoint not ready after {timeout}s ({last_error}): {url}")

    def start_vllm(self, timeout: int = 900) -> None:
        if sys.version_info < (3, 11):
            raise RuntimeError(
                f"vLLM saat ini membutuhkan Python 3.11 atau lebih baru; terdeteksi {sys.version.split()[0]}."
            )
        if shutil.which("vllm") is None:
            raise RuntimeError("Perintah vllm tidak ditemukan. Jalankan cell instalasi vLLM terlebih dahulu.")
        log_path = self.log_dir / "vllm.log"
        log_handle = log_path.open("a", encoding="utf-8")
        env = os.environ.copy()
        env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        env.setdefault("TOKENIZERS_PARALLELISM", "false")
        try:
            self.vllm_proc = subprocess.Popen(
                self._vllm_command(),
                cwd=self.work_dir,
                env=env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=(os.name == "posix"),
            )
        finally:
            # The child process inherits the descriptor; closing it here is safe.
            log_handle.close()
        try:
            self._wait_http(
                f"http://{self.vllm_host}:{self.vllm_port}/v1/models",
                timeout=timeout,
                proc=self.vllm_proc,
            )
        except Exception as exc:
            _terminate_process(self.vllm_proc, "vllm")
            raise RuntimeError(
                f"vLLM gagal siap. Periksa {log_path}.\n\nLog terakhir:\n{_tail(log_path)}"
            ) from exc

    def start_gateway(self, timeout: int = 45) -> None:
        if len(self.api_key) < 24:
            raise RuntimeError("KILO_SERVER_API_KEY harus berisi minimal 24 karakter.")
        env = os.environ.copy()
        env.update({
            "KILO_SERVER_API_KEY": self.api_key,
            "KILO_UPSTREAM_BASE_URL": f"http://{self.vllm_host}:{self.vllm_port}",
            "KILO_GATEWAY_HOST": self.gateway_host,
            "KILO_GATEWAY_PORT": str(self.gateway_port),
        })
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{self.work_dir / 'src'}{os.pathsep}{existing}" if existing else str(self.work_dir / "src")
        log_path = self.log_dir / "gateway.log"
        log_handle = log_path.open("a", encoding="utf-8")
        try:
            self.gateway_proc = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "kilo_server.gateway:app",
                 "--host", self.gateway_host, "--port", str(self.gateway_port), "--no-access-log"],
                cwd=self.work_dir,
                env=env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=(os.name == "posix"),
            )
        finally:
            log_handle.close()
        try:
            self._wait_http(
                f"http://{self.gateway_host}:{self.gateway_port}/healthz",
                timeout=timeout,
                proc=self.gateway_proc,
            )
            # Security smoke test: no token must be rejected before a tunnel is created.
            unauth = requests.get(
                f"http://{self.gateway_host}:{self.gateway_port}/v1/models", timeout=5
            )
            if unauth.status_code != 401:
                raise RuntimeError(f"Gateway security check expected HTTP 401, got {unauth.status_code}.")
            auth = requests.get(
                f"http://{self.gateway_host}:{self.gateway_port}/v1/models",
                headers={"Authorization": f"Bearer {self.api_key}"}, timeout=10,
            )
            if auth.status_code != 200:
                raise RuntimeError(f"Gateway authenticated check failed: HTTP {auth.status_code}.")
        except Exception as exc:
            _terminate_process(self.gateway_proc, "gateway")
            raise RuntimeError(f"Gateway tidak siap. Periksa {log_path}: {_tail(log_path)}") from exc

    @staticmethod
    def _install_cloudflared() -> str:
        existing = shutil.which("cloudflared")
        if existing:
            return existing
        machine = platform.machine().lower()
        asset = "cloudflared-linux-arm64" if machine in {"aarch64", "arm64"} else "cloudflared-linux-amd64"
        url = f"https://github.com/cloudflare/cloudflared/releases/latest/download/{asset}"
        # Colab/Kaggle notebook users may not have write access to /usr/local/bin.
        target = Path.home() / ".local" / "bin" / "cloudflared"
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(url, target)
            target.chmod(0o755)
            return str(target)
        except Exception as exc:
            raise RuntimeError(f"Tidak dapat mengunduh cloudflared: {type(exc).__name__}") from exc

    def _start_cloudflare(self, timeout: int = 60) -> str:
        binary = self._install_cloudflared()
        log_path = self.log_dir / "cloudflared.log"
        log_handle = log_path.open("w", encoding="utf-8")
        try:
            self.tunnel_proc = subprocess.Popen(
                [binary, "tunnel", "--url", f"http://127.0.0.1:{self.gateway_port}", "--no-autoupdate"],
                cwd=self.work_dir,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=(os.name == "posix"),
            )
        finally:
            log_handle.close()
        pattern = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com", re.IGNORECASE)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.tunnel_proc.poll() is not None:
                raise RuntimeError(f"cloudflared exit={self.tunnel_proc.returncode}: {_tail(log_path)}")
            match = pattern.search(_tail(log_path, 120))
            if match:
                return match.group(0)
            time.sleep(1)
        raise TimeoutError(f"cloudflared tidak menghasilkan URL dalam {timeout}s: {_tail(log_path)}")

    def _start_ngrok(self) -> str:
        token = os.getenv("NGROK_AUTHTOKEN", "").strip()
        if not token:
            raise RuntimeError("NGROK_AUTHTOKEN tidak tersedia di Colab/Kaggle Secrets.")
        try:
            from pyngrok import conf, ngrok
        except ImportError as exc:
            raise RuntimeError("pyngrok belum terpasang. Jalankan cell dependency installer.") from exc
        conf.get_default().auth_token = token
        self.ngrok_tunnel = ngrok.connect(addr=f"127.0.0.1:{self.gateway_port}", proto="http")
        return self.ngrok_tunnel.public_url

    def _start_zrok(self, timeout: int = 60) -> str:
        token = os.getenv("ZROK_ENABLE_TOKEN", "").strip()
        binary = shutil.which("zrok2") or shutil.which("zrok")
        if not binary:
            if not token:
                raise RuntimeError("zrok belum terpasang dan ZROK_ENABLE_TOKEN tidak tersedia.")
            install = subprocess.run(
                ["bash", "-lc", "curl -sSf https://get.openziti.io/install.bash | bash -s zrok2"],
                capture_output=True, text=True, timeout=180,
            )
            binary = shutil.which("zrok2") or shutil.which("zrok")
            if install.returncode != 0 or not binary:
                raise RuntimeError(f"Gagal memasang zrok2: {(install.stderr or install.stdout)[-1200:]}")
        status = subprocess.run([binary, "status"], capture_output=True, text=True)
        status_text = f"{status.stdout}\n{status.stderr}"
        environment_ready = (
            status.returncode == 0
            and "Account Token" in status_text
            and "<<SET>>" in status_text
        )
        if not environment_ready:
            if not token:
                raise RuntimeError(
                    "Environment zrok belum aktif. Tambahkan ZROK_ENABLE_TOKEN ke Colab/Kaggle Secrets."
                )
            enabled = subprocess.run([binary, "enable", token], capture_output=True, text=True, timeout=60)
            if enabled.returncode != 0:
                details = (enabled.stderr or enabled.stdout or "")[-1200:]
                if token:
                    details = details.replace(token, "[REDACTED]")
                raise RuntimeError(f"zrok enable gagal: {details}")
        log_path = self.log_dir / "zrok.log"
        log_handle = log_path.open("w", encoding="utf-8")
        try:
            self.tunnel_proc = subprocess.Popen(
                [binary, "share", "public", "--headless", f"http://127.0.0.1:{self.gateway_port}"],
                cwd=self.work_dir,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=(os.name == "posix"),
            )
        finally:
            log_handle.close()
        pattern = re.compile(r"https://[a-zA-Z0-9-]+\.(?:share|shares)\.zrok\.io")
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.tunnel_proc.poll() is not None:
                raise RuntimeError(f"zrok share exited: {_tail(log_path)}")
            match = pattern.search(_tail(log_path, 120))
            if match:
                return match.group(0)
            time.sleep(1)
        raise TimeoutError(f"zrok tidak menghasilkan URL dalam {timeout}s: {_tail(log_path)}")

    def start_tunnel(self) -> tuple[str, str]:
        preference = os.getenv("KILO_TUNNEL_PROVIDER", "auto").strip().lower()
        providers = ["cloudflare", "ngrok", "zrok"] if preference == "auto" else [preference]
        errors: list[str] = []
        for provider in providers:
            try:
                if provider == "cloudflare":
                    url = self._start_cloudflare()
                elif provider == "ngrok":
                    url = self._start_ngrok()
                elif provider == "zrok":
                    url = self._start_zrok()
                else:
                    raise RuntimeError(f"Provider tunnel tidak dikenal: {provider}")
                # Verify the public path with the API token before declaring success.
                self._wait_http(
                    f"{url.rstrip('/')}/v1/models", timeout=45,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                )
                self.public_url = url.rstrip("/")
                self.tunnel_provider = provider
                return self.public_url, provider
            except Exception as exc:
                errors.append(f"{provider}: {type(exc).__name__}: {str(exc)[:240]}")
                if provider == "cloudflare":
                    _terminate_process(self.tunnel_proc, "cloudflared")
                elif provider == "zrok":
                    _terminate_process(self.tunnel_proc, "zrok")
                elif provider == "ngrok" and self.ngrok_tunnel is not None:
                    try:
                        from pyngrok import ngrok
                        ngrok.disconnect(self.ngrok_tunnel.public_url)
                        ngrok.kill()
                    except Exception:
                        pass
                    self.ngrok_tunnel = None
        raise RuntimeError("Semua provider tunnel gagal:\n- " + "\n- ".join(errors))

    def start(self) -> tuple[str, str]:
        try:
            if self.gpus == []:
                self.inspect_hardware()
            if not self.api_key:
                raise RuntimeError("KILO_SERVER_API_KEY belum diset.")
            self.start_vllm()
            self.start_gateway()
            return self.start_tunnel()
        except Exception:
            self.stop()
            raise

    def stop(self) -> None:
        # Stop public ingress first, then the authenticated gateway, then the model server.
        if self.ngrok_tunnel is not None:
            try:
                from pyngrok import ngrok
                ngrok.disconnect(self.ngrok_tunnel.public_url)
                ngrok.kill()
            except Exception:
                pass
            self.ngrok_tunnel = None
        _terminate_process(self.tunnel_proc, "tunnel")
        self.tunnel_proc = None
        _terminate_process(self.gateway_proc, "gateway")
        self.gateway_proc = None
        _terminate_process(self.vllm_proc, "vllm")
        self.vllm_proc = None
