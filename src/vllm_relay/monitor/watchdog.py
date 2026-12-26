"""Background watchdog to auto-restart crashed vLLM, gateway, or tunnel processes."""
from __future__ import annotations

import logging
import subprocess
import threading
import time
from typing import Any, Callable


class ServiceWatchdog:
    """Memantau proses vLLM, gateway, dan tunnel serta melakukan restart terbatas saat crash."""

    def __init__(
        self,
        logger: logging.Logger,
        check_interval_sec: float = 20.0,
        max_restarts_per_service: int = 3,
        get_vllm_proc: Callable[[], subprocess.Popen | None] | None = None,
        restart_vllm: Callable[[], Any] | None = None,
        get_gateway_proc: Callable[[], subprocess.Popen | None] | None = None,
        restart_gateway: Callable[[], Any] | None = None,
        is_tunnel_alive: Callable[[], bool] | None = None,
        restart_tunnel: Callable[[], Any] | None = None,
    ) -> None:
        self.logger = logger
        self.check_interval_sec = max(5.0, float(check_interval_sec))
        self.max_restarts_per_service = max(0, int(max_restarts_per_service))
        self._get_vllm_proc = get_vllm_proc
        self._restart_vllm = restart_vllm
        self._get_gateway_proc = get_gateway_proc
        self._restart_gateway = restart_gateway
        self._is_tunnel_alive = is_tunnel_alive
        self._restart_tunnel = restart_tunnel

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._start_mono = time.monotonic()
        self.restart_counts: dict[str, int] = {"vllm": 0, "gateway": 0, "tunnel": 0}

    def start(self) -> None:
        if self.is_running():
            return
        self._stop_event.clear()
        self._start_mono = time.monotonic()
        self._thread = threading.Thread(target=self._loop, name="kilo-watchdog", daemon=True)
        self._thread.start()
        self.logger.info("ServiceWatchdog aktif (interval=%.0fs).", self.check_interval_sec)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop_event.is_set()

    def _can_restart(self, name: str) -> bool:
        return self.restart_counts.get(name, 0) < self.max_restarts_per_service

    def _loop(self) -> None:
        while not self._stop_event.wait(timeout=self.check_interval_sec):
            if self._get_vllm_proc and self._restart_vllm:
                proc = self._get_vllm_proc()
                if proc is not None and proc.poll() is not None and self._can_restart("vllm"):
                    self.restart_counts["vllm"] += 1
                    self.logger.warning("Watchdog: vLLM berhenti, restart #%d...", self.restart_counts["vllm"])
                    try:
                        self._restart_vllm()
                    except Exception as exc:
                        self.logger.error("Watchdog: gagal restart vLLM (%s).", type(exc).__name__)

            if self._get_gateway_proc and self._restart_gateway:
                proc = self._get_gateway_proc()
                if proc is not None and proc.poll() is not None and self._can_restart("gateway"):
                    self.restart_counts["gateway"] += 1
                    self.logger.warning("Watchdog: Gateway berhenti, restart #%d...", self.restart_counts["gateway"])
                    try:
                        self._restart_gateway()
                    except Exception as exc:
                        self.logger.error("Watchdog: gagal restart Gateway (%s).", type(exc).__name__)

            if self._is_tunnel_alive and self._restart_tunnel:
                if not self._is_tunnel_alive() and self._can_restart("tunnel"):
                    self.restart_counts["tunnel"] += 1
                    self.logger.warning("Watchdog: Tunnel berhenti, restart #%d...", self.restart_counts["tunnel"])
                    try:
                        self._restart_tunnel()
                    except Exception as exc:
                        self.logger.error("Watchdog: gagal restart Tunnel (%s).", type(exc).__name__)
