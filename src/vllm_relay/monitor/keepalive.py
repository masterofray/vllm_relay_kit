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

"""Keep-alive HTML dashboard, cleanup, optional email report, and runtime auto-stop."""

import asyncio
import html
import os
import shutil
import signal
import smtplib
import subprocess
import threading
import time
from dataclasses import dataclass
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Callable

from ..core.secrets import SecretResolver


@dataclass
class KeepAliveConfig:
    """Display and probing configuration for :class:`ColabKeepAliveDisplay`."""

    refresh_sec: float = 30.0
    probe_timeout_sec: float = 5.0
    history_limit: int = 8
    mount_path: str = "/"
    use_html_card: bool = True


class ColabKeepAliveDisplay:
    """Timed keep-alive dashboard with cleanup, optional email logs, and SIGKILL stop."""

    def __init__(
        self,
        config: KeepAliveConfig,
        platform_name: str,
        is_colab: bool,
        gateway_base_url: str,
        gateway_token: str,
        active_model: str,
        public_url_getter: Callable[[], str],
        tunnel_provider_getter: Callable[[], str],
        probe_get_json: Callable[[str, str, str, float], dict[str, Any]],
        keep_tunnel_on_min: int,
        watchdog: Any | None = None,
        start_mono: float | None = None,
        anchor_to_start_mono: bool = False,
        hard_kill_on_timeout: bool = True,
        cleanup_services: bool = True,
        cleanup_patterns: tuple[str, ...] = ("vllm", "vllm_relay.server.gateway", "cloudflared", "ngrok", "zrok"),
        cleanup_callbacks: list[Callable[[], Any]] | None = None,
        send_email_on_stop: bool = False,
        email_to: str = "",
        email_from: str | None = None,
        smtp_password: str | None = None,
        smtp_password_secret: str = "SMTP_PASSWORD",
        smtp_host: str = "smtp.gmail.com",
        smtp_port: int = 465,
        log_files: list[str | Path] | None = None,
    ) -> None:
        if not isinstance(keep_tunnel_on_min, int) or keep_tunnel_on_min <= 0:
            raise ValueError("keep_tunnel_on_min must be a positive integer (minutes).")

        self.config = config
        self.platform_name = platform_name
        self.is_colab = is_colab
        self.gateway_base_url = gateway_base_url.rstrip("/")
        self.gateway_token = gateway_token
        self.active_model = active_model
        self._public_url_getter = public_url_getter
        self._tunnel_provider_getter = tunnel_provider_getter
        self._probe_get_json = probe_get_json
        self.keep_tunnel_on_min = keep_tunnel_on_min
        self.watchdog = watchdog
        self._start_mono = time.monotonic() if start_mono is None else start_mono
        self.anchor_to_start_mono = anchor_to_start_mono
        self.hard_kill_on_timeout = hard_kill_on_timeout

        self.cleanup_services = cleanup_services
        self.cleanup_patterns = cleanup_patterns
        self.cleanup_callbacks = list(cleanup_callbacks) if cleanup_callbacks else []

        self.send_email_on_stop = bool(send_email_on_stop)
        self.email_to = (email_to or SecretResolver.get("SMTP_TO") or "").strip()
        self.email_from = email_from
        self.smtp_password = smtp_password
        self.smtp_password_secret = smtp_password_secret
        self.smtp_host = smtp_host
        self.smtp_port = int(smtp_port)
        self.log_files = [Path(p) for p in log_files] if log_files else []

        self._stop_event = threading.Event()
        self._shutdown_lock = threading.Lock()
        self._terminated = False
        self._failsafe_timer: threading.Timer | None = None
        self._handle: Any | None = None
        self._history: list[dict[str, str]] = []

    def run(self) -> None:
        """Run the blocking keep-alive loop until timeout or manual stop."""
        self._stop_event.clear()
        self._terminated = False
        interval = max(10.0, float(self.config.refresh_sec))
        duration_sec = float(self.keep_tunnel_on_min) * 60.0
        base_mono = self._start_mono if self.anchor_to_start_mono else time.monotonic()
        deadline = base_mono + duration_sec
        initial_remaining = max(0.0, deadline - time.monotonic())
        shutdown_clock = time.strftime("%H:%M:%S", time.localtime(time.time() + initial_remaining))

        self._start_failsafe(delay_sec=initial_remaining + 10.0)
        try:
            while not self._stop_event.is_set():
                remaining_sec = deadline - time.monotonic()
                if remaining_sec <= 0:
                    self._terminate_runtime(
                        reason=f"Timeout limit reached ({self.keep_tunnel_on_min} min)."
                    )
                    break

                row = self._collect_row(remaining_sec=remaining_sec)
                self._push_history(row)
                self._render(row, remaining_sec=remaining_sec, shutdown_clock=shutdown_clock)

                remaining_sec = deadline - time.monotonic()
                if remaining_sec <= 0:
                    self._terminate_runtime(
                        reason=f"Timeout limit reached ({self.keep_tunnel_on_min} min)."
                    )
                    break

                if self._stop_event.wait(timeout=min(interval, remaining_sec)):
                    break
        except KeyboardInterrupt:
            self._cancel_failsafe()
            self._render_stopped()
        finally:
            self._cancel_failsafe()

    async def arun(self) -> None:
        """Run the keep-alive dashboard asynchronously without blocking the event loop."""
        self._stop_event.clear()
        self._terminated = False
        interval = max(10.0, float(self.config.refresh_sec))
        duration_sec = float(self.keep_tunnel_on_min) * 60.0
        base_mono = self._start_mono if self.anchor_to_start_mono else time.monotonic()
        deadline = base_mono + duration_sec
        initial_remaining = max(0.0, deadline - time.monotonic())
        shutdown_clock = time.strftime("%H:%M:%S", time.localtime(time.time() + initial_remaining))

        self._start_failsafe(delay_sec=initial_remaining + 10.0)
        try:
            while not self._stop_event.is_set():
                remaining_sec = deadline - time.monotonic()
                if remaining_sec <= 0:
                    await asyncio.to_thread(
                        self._terminate_runtime,
                        f"Timeout limit reached ({self.keep_tunnel_on_min} min).",
                    )
                    break

                row = await asyncio.to_thread(self._collect_row, remaining_sec)
                self._push_history(row)
                self._render(row, remaining_sec=remaining_sec, shutdown_clock=shutdown_clock)

                remaining_sec = deadline - time.monotonic()
                if remaining_sec <= 0:
                    await asyncio.to_thread(
                        self._terminate_runtime,
                        f"Timeout limit reached ({self.keep_tunnel_on_min} min).",
                    )
                    break

                await asyncio.sleep(min(interval, remaining_sec))
        except (KeyboardInterrupt, asyncio.CancelledError):
            self._cancel_failsafe()
            self._render_stopped()
        finally:
            self._cancel_failsafe()

    def stop(self) -> None:
        """Cancel the auto-stop timer and exit the loop without killing the kernel."""
        self._cancel_failsafe()
        self._stop_event.set()

    def test_email(self) -> tuple[bool, str]:
        """Send a test email report without stopping the runtime."""
        return self._send_shutdown_email(
            reason="Test email notification (runtime NOT stopped).",
            cleanup_report=["No cleanup (test mode)."],
            is_test=True,
        )

    def _start_failsafe(self, delay_sec: float) -> None:
        self._cancel_failsafe()
        timer = threading.Timer(
            max(1.0, delay_sec),
            self._terminate_runtime,
            kwargs={"reason": f"Fail-safe timer ({self.keep_tunnel_on_min} min) triggered hard stop."},
        )
        timer.daemon = True
        timer.start()
        self._failsafe_timer = timer

    def _cancel_failsafe(self) -> None:
        if self._failsafe_timer is not None:
            self._failsafe_timer.cancel()
            self._failsafe_timer = None

    def _terminate_runtime(self, reason: str) -> None:
        with self._shutdown_lock:
            if self._terminated:
                return
            self._terminated = True

        self._stop_event.set()
        self._cancel_failsafe()
        cleanup_report = self._run_cleanup()

        if self.send_email_on_stop:
            email_ok, email_status = self._send_shutdown_email(reason=reason, cleanup_report=cleanup_report)
        else:
            email_ok, email_status = True, "Disabled"

        try:
            self._render_terminating(
                reason=reason,
                cleanup_summary="; ".join(cleanup_report) if cleanup_report else "No processes stopped.",
                email_status=f"{'OK' if email_ok else 'FAILED'} - {email_status}",
            )
        except Exception:
            pass

        if not self.hard_kill_on_timeout:
            return

        time.sleep(1.5)
        if self.is_colab:
            try:
                from google.colab import runtime  # type: ignore

                runtime.unassign()
                time.sleep(3.0)
            except Exception:
                pass
        try:
            os.kill(os.getpid(), signal.SIGKILL)
        except Exception:
            os._exit(1)

    def _run_cleanup(self) -> list[str]:
        report: list[str] = []
        if self.watchdog is not None:
            for method_name in ("stop", "shutdown", "close"):
                stop_fn = getattr(self.watchdog, method_name, None)
                if callable(stop_fn):
                    try:
                        stop_fn()
                        report.append(f"watchdog.{method_name}() OK")
                    except Exception as exc:
                        report.append(f"watchdog.{method_name}() err: {type(exc).__name__}")
                    break

        if not self.cleanup_services:
            report.append("cleanup_services=False")
            return report

        for idx, cb in enumerate(self.cleanup_callbacks, start=1):
            cb_name = getattr(cb, "__name__", f"callback_{idx}")
            try:
                cb()
                report.append(f"callback:{cb_name} OK")
            except Exception as exc:
                report.append(f"callback:{cb_name} err: {type(exc).__name__}")

        matched_pids = self._find_matching_pids(self.cleanup_patterns)
        if matched_pids:
            for pid, _ in matched_pids:
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass
            deadline = time.monotonic() + 2.5
            survivors = list(matched_pids)
            while survivors and time.monotonic() < deadline:
                survivors = [(pid, lbl) for pid, lbl in survivors if self._pid_alive(pid)]
                if survivors:
                    time.sleep(0.2)
            forced = 0
            for pid, _ in survivors:
                try:
                    os.kill(pid, signal.SIGKILL)
                    forced += 1
                except OSError:
                    pass
            names = ", ".join(f"{lbl}({pid})" for pid, lbl in matched_pids[:8])
            report.append(f"terminated {len(matched_pids)} proc [{names}] (SIGKILL={forced})")
        else:
            report.append("no matching processes found")
        return report

    @staticmethod
    def _find_matching_pids(patterns: tuple[str, ...]) -> list[tuple[int, str]]:
        if not patterns:
            return []
        lowered = tuple(p.lower() for p in patterns if p)
        protected = {1, os.getpid(), os.getppid()}
        matches: list[tuple[int, str]] = []
        proc_dir = Path("/proc")
        if not proc_dir.exists():
            return matches
        for entry in proc_dir.iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            if pid in protected:
                continue
            try:
                raw = (entry / "cmdline").read_bytes()
                if not raw:
                    continue
                cmdline = raw.replace(b"\x00", b" ").decode("utf-8", errors="ignore").strip().lower()
                for pat in lowered:
                    if pat in cmdline:
                        matches.append((pid, pat))
                        break
            except OSError:
                continue
        return matches

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    def _send_shutdown_email(
        self,
        reason: str,
        cleanup_report: list[str],
        is_test: bool = False,
    ) -> tuple[bool, str]:
        if not self.email_to:
            return False, "SHUTDOWN_EMAIL_TO is empty (set in config or SMTP_TO secret)."
        sender = self.email_from or SecretResolver.get("SMTP_USER") or self.email_to
        password = (self.smtp_password or SecretResolver.get(self.smtp_password_secret) or "").strip()
        if not password:
            return False, f'Secret "{self.smtp_password_secret}" not found.'
        if "gmail.com" in self.smtp_host.lower():
            password = "".join(password.split())

        uptime_min = (time.monotonic() - self._start_mono) / 60.0
        tag = "TEST" if is_test else "HARD-STOP"
        history_lines = [
            f"{h['clock']} | GW={h['gw_state']} | WD={h['watchdog']} | RAM={h['ram']} | VRAM={h['vram']} | Disk={h['disk']} | Left={h['remaining']}"
            for h in self._history
        ] or ["(No metric history recorded)"]

        body_parts = [
            f"Status       : {tag}",
            f"Platform     : {self.platform_name}",
            f"Reason       : {reason}",
            f"Active Model : {self.active_model}",
            f"Tunnel       : {self._tunnel_provider_getter()} -> {self._public_url_getter()}",
            f"Total Uptime : {uptime_min:.1f} min",
            "",
            "=== Cleanup Services ===",
            *(f"- {item}" for item in cleanup_report),
            "",
            "=== Metric History ===",
            *history_lines,
        ]
        attachments: list[tuple[str, bytes]] = []
        for path in self.log_files:
            if path.is_file():
                try:
                    raw_text = path.read_text(encoding="utf-8", errors="replace")
                    body_parts.append(f"\n=== Tail {path.name} ===\n" + "\n".join(raw_text.splitlines()[-50:]))
                    raw_bytes = path.read_bytes()
                    if len(raw_bytes) <= 5 * 1024 * 1024:
                        attachments.append((path.name, raw_bytes))
                except Exception:
                    pass

        msg = EmailMessage()
        msg["Subject"] = f"[Kilo AI {self.platform_name} {tag}] {self.active_model} ({self.keep_tunnel_on_min}m)"
        msg["From"] = sender
        msg["To"] = self.email_to
        msg.set_content("\n".join(body_parts))
        for fname, data in attachments:
            msg.add_attachment(data, maintype="text", subtype="plain", filename=fname)

        try:
            if self.smtp_port == 465:
                with smtplib.SMTP_SSL(self.smtp_host, self.smtp_port, timeout=15) as server:
                    server.login(sender, password)
                    server.send_message(msg)
            else:
                with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=15) as server:
                    server.starttls()
                    server.login(sender, password)
                    server.send_message(msg)
            return True, f"Sent to {self.email_to}"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"

    def _collect_row(self, remaining_sec: float) -> dict[str, str]:
        t0 = time.monotonic()
        try:
            payload = self._probe_get_json(
                self.gateway_base_url,
                "/v1/models",
                self.gateway_token,
                float(self.config.probe_timeout_sec),
            )
            latency_ms = (time.monotonic() - t0) * 1000.0
            n_models = len(payload.get("data", []))
            gw_state = f"OK ({n_models}m, {latency_ms:.0f}ms)"
            gw_ok = "true"
        except Exception as exc:
            gw_state = f"DOWN ({type(exc).__name__})"
            gw_ok = "false"

        wd_running = self.watchdog.is_running() if self.watchdog and hasattr(self.watchdog, "is_running") else False
        return {
            "clock": time.strftime("%H:%M:%S"),
            "gw_state": gw_state,
            "gw_ok": gw_ok,
            "ram": f"{self._get_ram_pct():.1f}%",
            "vram": f"{self._get_gpu_vram_pct():.1f}%",
            "disk": f"{self._get_disk_pct(self.config.mount_path):.1f}%",
            "uptime": f"{(time.monotonic() - self._start_mono) / 60.0:.1f}m",
            "remaining": self._format_countdown(remaining_sec),
            "watchdog": "RUNNING" if wd_running else "OFF",
        }

    def _push_history(self, row: dict[str, str]) -> None:
        self._history.append(row)
        limit = max(1, int(self.config.history_limit))
        if len(self._history) > limit:
            self._history = self._history[-limit:]

    def _display(self, obj: Any, update: bool = False) -> None:
        try:
            from IPython.display import display

            if not update or self._handle is None:
                self._handle = display(obj, display_id=True)
            else:
                self._handle.update(obj)
        except Exception:
            print(obj)

    def _render(self, row: dict[str, str], remaining_sec: float, shutdown_clock: str) -> None:
        if not self.config.use_html_card:
            text = (
                f"[{row['clock']}] GW={row['gw_state']} | WD={row['watchdog']} | "
                f"RAM={row['ram']} | VRAM={row['vram']} | Disk={row['disk']} | Left={row['remaining']}"
            )
            self._display(text, update=True)
            return

        from IPython.display import HTML

        cur_url = self._public_url_getter()
        cur_prov = self._tunnel_provider_getter().upper()
        badge_color = "#16a34a" if row["gw_ok"] == "true" else "#dc2626"
        ttl_color = "#d97706" if remaining_sec <= 300 else "#2563eb"
        rows_html = "".join(
            f"<tr>"
            f"<td style='padding:4px 8px;border-bottom:1px solid #27272a;'>{item['clock']}</td>"
            f"<td style='padding:4px 8px;border-bottom:1px solid #27272a;'>{item['gw_state']}</td>"
            f"<td style='padding:4px 8px;border-bottom:1px solid #27272a;'>{item['watchdog']}</td>"
            f"<td style='padding:4px 8px;border-bottom:1px solid #27272a;'>{item['ram']}</td>"
            f"<td style='padding:4px 8px;border-bottom:1px solid #27272a;'>{item['vram']}</td>"
            f"<td style='padding:4px 8px;border-bottom:1px solid #27272a;'>{item['disk']}</td>"
            f"<td style='padding:4px 8px;border-bottom:1px solid #27272a;'>{item['uptime']}</td>"
            f"<td style='padding:4px 8px;border-bottom:1px solid #27272a;'>{item['remaining']}</td>"
            f"</tr>"
            for item in reversed(self._history)
        )
        card = HTML(
            '<div style="font-family:ui-monospace,monospace;background:#09090b;color:#e4e4e7;'
            'border:1px solid #27272a;border-radius:10px;padding:12px 14px;max-width:960px;">'
            '<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;flex-wrap:wrap;">'
            f'<div><strong style="color:#fafafa;">Kilo AI Keep-Alive ({html.escape(self.platform_name)})</strong> '
            f'<span style="color:#a1a1aa;">| {html.escape(self.active_model)}</span></div>'
            '<div style="display:flex;gap:6px;align-items:center;">'
            f'<span style="background:{ttl_color};color:#fff;padding:2px 8px;border-radius:999px;font-size:12px;">'
            f'Auto-Kill: {row["remaining"]} (~{shutdown_clock})</span>'
            f'<span style="background:{badge_color};color:#fff;padding:2px 8px;border-radius:999px;font-size:12px;">'
            f'{html.escape(row["gw_state"])}</span>'
            '</div></div>'
            f'<div style="color:#a1a1aa;font-size:12px;margin-bottom:8px;word-break:break-all;">'
            f'Tunnel [{html.escape(cur_prov)}]: <span style="color:#4ade80;">{html.escape(cur_url)}</span> | '
            f'Limit: {self.keep_tunnel_on_min}m | Hard-Kill: {"ON" if self.hard_kill_on_timeout else "OFF"}</div>'
            '<table style="width:100%;border-collapse:collapse;font-size:12px;text-align:left;">'
            '<thead><tr style="color:#a1a1aa;">'
            '<th style="padding:4px 8px;">Time</th><th style="padding:4px 8px;">Gateway</th>'
            '<th style="padding:4px 8px;">Watchdog</th><th style="padding:4px 8px;">RAM</th>'
            '<th style="padding:4px 8px;">VRAM</th><th style="padding:4px 8px;">Disk</th>'
            '<th style="padding:4px 8px;">Uptime</th><th style="padding:4px 8px;">Left</th>'
            f'</tr></thead><tbody>{rows_html}</tbody></table></div>'
        )
        self._display(card, update=True)

    def _render_stopped(self) -> None:
        from IPython.display import HTML

        self._display(
            HTML(
                '<div style="font-family:ui-monospace,monospace;padding:8px 12px;'
                'border-left:3px solid #eab308;color:#e4e4e7;background:#18181b;">'
                'Display stopped manually. Auto-stop timer canceled; vLLM, gateway, and tunnel remain active.'
                '</div>'
            ),
            update=True,
        )

    def _render_terminating(self, reason: str, cleanup_summary: str, email_status: str) -> None:
        from IPython.display import HTML

        now_str = time.strftime("%H:%M:%S")
        self._display(
            HTML(
                '<div style="font-family:ui-monospace,monospace;padding:10px 12px;'
                'border-left:3px solid #dc2626;color:#fafafa;background:#18181b;font-size:12px;">'
                f'<strong>[{now_str}] HARD STOP RUNTIME ({html.escape(self.platform_name)})</strong><br/>'
                f'<span style="color:#fca5a5;">Reason: {html.escape(reason)}</span><br/>'
                f'<span style="color:#d4d4d8;">Cleanup: {html.escape(cleanup_summary)}</span><br/>'
                f'<span style="color:#d4d4d8;">Email: {html.escape(email_status)}</span><br/>'
                f'<span style="color:#a1a1aa;">{"Running Colab unassign + SIGKILL on kernel..." if self.is_colab else "Terminating kernel (SIGKILL)..."}</span>'
                '</div>'
            ),
            update=True,
        )

    @staticmethod
    def _format_countdown(seconds: float) -> str:
        total = max(0, int(seconds))
        hrs, rem = divmod(total, 3600)
        mins, secs = divmod(rem, 60)
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"

    @staticmethod
    def _get_gpu_vram_pct() -> float:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5,
            ).strip()
            if not out:
                return 0.0
            used_total = 0.0
            cap_total = 0.0
            for line in out.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2:
                    used_total += float(parts[0])
                    cap_total += float(parts[1])
            return (used_total / cap_total) * 100.0 if cap_total > 0 else 0.0
        except Exception:
            return 0.0

    @staticmethod
    def _get_ram_pct() -> float:
        try:
            info: dict[str, float] = {}
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) >= 2:
                    info[parts[0].rstrip(":")] = float(parts[1])
            total = info.get("MemTotal", 0.0)
            avail = info.get("MemAvailable", 0.0)
            return ((total - avail) / total) * 100.0 if total > 0 else 0.0
        except Exception:
            return 0.0

    @staticmethod
    def _get_disk_pct(mount_path: str = "/") -> float:
        try:
            usage = shutil.disk_usage(mount_path)
            return (usage.used / usage.total) * 100.0 if usage.total > 0 else 0.0
        except Exception:
            return 0.0
