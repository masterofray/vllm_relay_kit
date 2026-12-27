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

"""Background watchdog (sync thread and async task) for auto-restarting services."""

import time
import asyncio
import logging
import threading
import subprocess
from typing import Any, Callable


class ServiceWatchdog:
    """Monitors vLLM, gateway, and tunnel health with bounded restart attempts."""

    def __init__(
        self,
        logger: logging.Logger,
        check_interval_sec: float = 20.0,
        max_restarts_per_service: int = 3,
        get_vllm_proc: Callable[[], subprocess.Popen | None] | None = None,
        restart_vllm: Callable[[], Any] | None = None,
        get_gateway_proc: Callable[[], Any] | None = None,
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
        self._async_stop: asyncio.Event | None = None
        self._thread: threading.Thread | None = None
        self._start_mono = time.monotonic()
        self.restart_counts: dict[str, int] = {"vllm": 0, "gateway": 0, "tunnel": 0}

    def start(self) -> None:
        """Start the watchdog inside a daemon background thread."""
        if self.is_running():
            return
        self._stop_event.clear()
        self._start_mono = time.monotonic()
        self._thread = threading.Thread(target=self._loop, name="kilo-watchdog", daemon=True)
        self._thread.start()
        self.logger.info("ServiceWatchdog active (interval=%.0fs).", self.check_interval_sec)

    def stop(self) -> None:
        """Signal both sync and async monitoring loops to stop."""
        self._stop_event.set()
        if self._async_stop is not None:
            self._async_stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None

    def is_running(self) -> bool:
        """Return ``True`` when the watchdog monitor is active."""
        thread_alive = self._thread is not None and self._thread.is_alive() and not self._stop_event.is_set()
        async_alive = self._async_stop is not None and not self._async_stop.is_set()
        return thread_alive or async_alive

    def _can_restart(self, name: str) -> bool:
        return self.restart_counts.get(name, 0) < self.max_restarts_per_service

    @staticmethod
    def _proc_exited(proc: Any) -> bool:
        if proc is None:
            return False
        if hasattr(proc, "poll"):
            return proc.poll() is not None
        if hasattr(proc, "is_alive"):
            return not proc.is_alive()
        return False

    def check_once(self) -> None:
        """Perform a single health check and restart crashed services if allowed."""
        if self._get_vllm_proc and self._restart_vllm:
            if self._proc_exited(self._get_vllm_proc()) and self._can_restart("vllm"):
                self.restart_counts["vllm"] += 1
                self.logger.warning("Watchdog: vLLM stopped, restart #%d...", self.restart_counts["vllm"])
                try:
                    self._restart_vllm()
                except Exception as exc:
                    self.logger.error("Watchdog: vLLM restart failed (%s).", type(exc).__name__)

        if self._get_gateway_proc and self._restart_gateway:
            if self._proc_exited(self._get_gateway_proc()) and self._can_restart("gateway"):
                self.restart_counts["gateway"] += 1
                self.logger.warning("Watchdog: gateway stopped, restart #%d...", self.restart_counts["gateway"])
                try:
                    self._restart_gateway()
                except Exception as exc:
                    self.logger.error("Watchdog: gateway restart failed (%s).", type(exc).__name__)

        if self._is_tunnel_alive and self._restart_tunnel:
            if not self._is_tunnel_alive() and self._can_restart("tunnel"):
                self.restart_counts["tunnel"] += 1
                self.logger.warning("Watchdog: tunnel stopped, restart #%d...", self.restart_counts["tunnel"])
                try:
                    self._restart_tunnel()
                except Exception as exc:
                    self.logger.error("Watchdog: tunnel restart failed (%s).", type(exc).__name__)

    def _loop(self) -> None:
        while not self._stop_event.wait(timeout=self.check_interval_sec):
            self.check_once()

    async def arun(self) -> None:
        """Run the watchdog loop asynchronously using ``asyncio``."""
        self._start_mono = time.monotonic()
        self._async_stop = asyncio.Event()
        self.logger.info("ServiceWatchdog (async) active (interval=%.0fs).", self.check_interval_sec)
        try:
            while not self._async_stop.is_set():
                try:
                    await asyncio.wait_for(self._async_stop.wait(), timeout=self.check_interval_sec)
                except asyncio.TimeoutError:
                    await asyncio.to_thread(self.check_once)
        finally:
            self._async_stop = None
