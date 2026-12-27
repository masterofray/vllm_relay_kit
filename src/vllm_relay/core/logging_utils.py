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


"""Structured logging, alert dispatch, and log-tailing helpers."""

import sys
import asyncio
import logging
from pathlib import Path


class LoggingManager:
    """Creates idempotent loggers and provides safe log-reading utilities."""

    DEFAULT_FORMAT = "[%(asctime)s] [%(levelname)s] %(message)s"
    DEFAULT_DATEFMT = "%H:%M:%S"

    @classmethod
    def get_logger(cls, log_file: Path | None = None, name: str = "kilo_ai_server") -> logging.Logger:
        """Configure and return a logger without duplicating handlers on reruns.

        Args:
            log_file: Optional file path where logs are appended as UTF-8.
            name: Logger channel name.

        Returns:
            Configured :class:`logging.Logger` instance.
        """
        logger = logging.getLogger(name)
        logger.setLevel(logging.INFO)
        if logger.handlers:
            return logger

        formatter = logging.Formatter(cls.DEFAULT_FORMAT, datefmt=cls.DEFAULT_DATEFMT)
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

        if log_file is not None:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

        return logger

    @staticmethod
    def alert(logger: logging.Logger, title: str, message: str, level: str = "INFO") -> None:
        """Log a structured alert message at the requested severity level.

        Args:
            logger: Active logger instance.
            title: Short alert summary.
            message: Detailed alert context.
            level: Log level name (``INFO``, ``WARNING``, or ``ERROR``).
        """
        lvl = level.upper()
        fn = logger.error if lvl == "ERROR" else (logger.warning if lvl == "WARNING" else logger.info)
        fn("[ALERT:%s] %s | %s", lvl, title, message)

    @staticmethod
    def tail(path: Path, n_lines: int = 35) -> str:
        """Return the last ``n_lines`` of a UTF-8 log file safely.

        Args:
            path: Target log file path.
            n_lines: Maximum number of trailing lines to read.

        Returns:
            Joined trailing lines, or an empty string if unreadable.
        """
        if not path.is_file():
            return ""
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            return "\n".join(lines[-n_lines:])
        except OSError:
            return ""

    @classmethod
    async def atail(cls, path: Path, n_lines: int = 35) -> str:
        """Asynchronous wrapper for :meth:`tail`."""
        return await asyncio.to_thread(cls.tail, path, n_lines)


def setup_logger(log_file: Path | None = None, name: str = "kilo_ai_server") -> logging.Logger:
    """Convenience wrapper around :meth:`LoggingManager.get_logger`."""
    return LoggingManager.get_logger(log_file=log_file, name=name)


def send_alert(logger: logging.Logger, title: str, message: str, level: str = "INFO") -> None:
    """Convenience wrapper around :meth:`LoggingManager.alert`."""
    LoggingManager.alert(logger, title, message, level=level)


def tail_file(path: Path, n_lines: int = 35) -> str:
    """Convenience wrapper around :meth:`LoggingManager.tail`."""
    return LoggingManager.tail(path, n_lines=n_lines)
