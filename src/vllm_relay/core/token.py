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

"""URL-safe CSPRNG API key generator and secret-aware token resolver."""

import asyncio
import getpass
import logging
import os
import secrets
import string
from dataclasses import dataclass
from pathlib import Path

from .secrets import SecretResolver


@dataclass(frozen=True)
class TokenConfig:
    """Character-set and length constraints for generated API keys."""

    length: int = 36
    prefix: str = "kilo_"
    use_uppercase: bool = True
    use_lowercase: bool = True
    use_digits: bool = True
    use_url_safe_symbols: bool = True

    def active_groups(self) -> list[str]:
        """Return enabled character groups used to guarantee diversity."""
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
            raise ValueError("At least one character group must be enabled.")
        return groups


class ApiTokenGenerator:
    """Generates URL-safe API keys using Python's CSPRNG (``secrets``)."""

    def __init__(self, config: TokenConfig | None = None) -> None:
        self.config = config or TokenConfig()

    def generate(self) -> str:
        """Generate a single cryptographically random API key synchronously."""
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

    async def agenerate(self) -> str:
        """Generate an API key asynchronously without blocking the event loop."""
        return await asyncio.to_thread(self.generate)


class TokenService:
    """Resolves an API key from secrets/env, auto-generates one, and persists it securely."""

    SECRET_NAMES = ("KILO_API_KEY", "OLLAMA_GATEWAY_TOKEN")

    def __init__(
        self,
        length: int = 36,
        auto_generate: bool = True,
        token_file: Path | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.generator = ApiTokenGenerator(TokenConfig(length=length))
        self.auto_generate = auto_generate
        self.token_file = token_file
        self.logger = logger

    def resolve(self) -> tuple[str, str]:
        """Load or generate the gateway API key, export env vars, and save with mode 0600.

        Returns:
            Tuple of ``(api_key, source_description)``.
        """
        for secret_name in self.SECRET_NAMES:
            val = SecretResolver.get(secret_name)
            if val and len(val) >= 24:
                token, source = val, f"Secret ({secret_name})"
                break
            if val and self.logger is not None:
                self.logger.warning("Secret %s is too short (%d < 24); ignoring.", secret_name, len(val))
        else:
            if self.auto_generate:
                token = self.generator.generate()
                source = "Auto-Generated (CSPRNG)"
            else:
                entered = getpass.getpass("Enter KILO_API_KEY (minimum 24 characters): ").strip()
                if len(entered) < 24:
                    raise RuntimeError("KILO_API_KEY must be at least 24 characters.")
                token, source = entered, "Manual Input"

        os.environ["KILO_API_KEY"] = token
        os.environ["OLLAMA_GATEWAY_TOKEN"] = token
        os.environ["OLLAMA_API_KEY"] = token

        if self.token_file is not None:
            self.token_file.parent.mkdir(parents=True, exist_ok=True)
            self.token_file.write_text(token, encoding="utf-8")
            try:
                os.chmod(self.token_file, 0o600)
            except OSError:
                pass

        return token, source

    async def aresolve(self) -> tuple[str, str]:
        """Asynchronous wrapper for :meth:`resolve`."""
        return await asyncio.to_thread(self.resolve)


def resolve_gateway_token(
    length: int = 36,
    auto_generate: bool = True,
    token_file: Path | None = None,
    logger: logging.Logger | None = None,
) -> tuple[str, str]:
    """Convenience wrapper around :meth:`TokenService.resolve`."""
    return TokenService(
        length=length,
        auto_generate=auto_generate,
        token_file=token_file,
        logger=logger,
    ).resolve()
