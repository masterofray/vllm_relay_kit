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

"""Logging configuration and small helper functions."""

import sys
import logging
from pathlib import Path


def setup_logger(log_file: Path | None = None, name: str = "kilo_ai_server") -> logging.Logger:
    """Inisialisasi logger yang tidak menduplikasi handler saat cell notebook dijalankan ulang."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if logger.handlers:
        return logger

    formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def send_alert(logger: logging.Logger, title: str, message: str, level: str = "INFO") -> None:
    """Catat alert terstruktur ke logger aktif."""
    lvl = level.upper()
    fn = logger.error if lvl == "ERROR" else (logger.warning if lvl == "WARNING" else logger.info)
    fn("[ALERT:%s] %s | %s", lvl, title, message)


def tail_file(path: Path, n_lines: int = 35) -> str:
    """Baca beberapa baris terakhir dari file log secara aman."""
    if not path.is_file():
        return ""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-n_lines:])
    except OSError:
        return ""
