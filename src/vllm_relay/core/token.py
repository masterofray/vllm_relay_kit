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

"""URL-safe CSPRNG API key generator and secret resolver."""
import getpass
import logging
import os
import secrets
import string
from dataclasses import dataclass
from pathlib import Path

from kilo_server.core.secrets import read_secret


@dataclass(frozen=True)
class TokenConfig:
    length: int = 36
    prefix: str = "kilo_"
    use_uppercase: bool = True
    use_lowercase: bool = True
    use_digits: bool = True
    use_url_safe_symbols: bool = True

    def active_groups(self) -> list[str]:
        groups: list[str] = []
        if self.use_uppercase:
            groups.append(string.ascii_uppercase)
        if self.use_lowercase:
            groups.append(string.ascii_lowercase)
        if self.use_digits:
            groups.append(string.digits)
        if self.use_url_safe_symbols:
            groups.append("-_")
        if not groups:
            raise ValueError("Minimal satu kelompok karakter harus aktif.")
        return groups


class ApiTokenGenerator:
    """Membuat API key acak URL-safe menggunakan modul secrets."""

    def __init__(self, config: TokenConfig | None = None) -> None:
        self.config = config or TokenConfig()

    def generate(self) -> str:
        groups = self.config.active_groups()
        body_len = max(len(groups), self.config.length - len(self.config.prefix))
        pool = "".join(dict.fromkeys("".join(groups)))
        chars = [secrets.choice(g) for g in groups]
        while len(chars) < body_len:
            chars.append(secrets.choice(pool))
        for i in range(len(chars) - 1, 0, -1):
            j = secrets.randbelow(i + 1)
            chars[i], chars[j] = chars[j], chars[i]
        return f"{self.config.prefix}{''.join(chars)}"


def resolve_gateway_token(
    length: int = 36,
    auto_generate: bool = True,
    token_file: Path | None = None,
    logger: logging.Logger | None = None,
) -> tuple[str, str]:
    """Ambil API key dari Secrets/Env atau buat baru secara otomatis."""
    for secret_name in ("KILO_API_KEY", "OLLAMA_GATEWAY_TOKEN"):
        val = read_secret(secret_name)
        if val and len(val) >= 24:
            token, source = val, f"Secret ({secret_name})"
            break
        if val and logger is not None:
            logger.warning("Secret %s terlalu pendek (%d < 24), dilewati.", secret_name, len(val))
    else:
        if auto_generate:
            token = ApiTokenGenerator(TokenConfig(length=length)).generate()
            source = "Auto-Generated (CSPRNG)"
        else:
            entered = getpass.getpass("Masukkan KILO_API_KEY (minimal 24 karakter): ").strip()
            if len(entered) < 24:
                raise RuntimeError("KILO_API_KEY minimal 24 karakter.")
            token, source = entered, "Manual Input"

    os.environ["KILO_API_KEY"] = token
    os.environ["OLLAMA_GATEWAY_TOKEN"] = token
    os.environ["OLLAMA_API_KEY"] = token

    if token_file is not None:
        token_file.parent.mkdir(parents=True, exist_ok=True)
        token_file.write_text(token, encoding="utf-8")
        try:
            os.chmod(token_file, 0o600)
        except OSError:
            pass

    return token, source
