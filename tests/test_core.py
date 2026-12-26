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


from vllm_relay.core.config import ServerConfig, infer_model_spec
from vllm_relay.core.token import ApiTokenGenerator, TokenConfig


def test_token_generator_length_and_url_safety():
    gen = ApiTokenGenerator(TokenConfig(length=36, prefix="kilo_"))
    tok = gen.generate()
    assert tok.startswith("kilo_")
    assert len(tok) == 36
    assert all(ch.isalnum() or ch in "-_" for ch in tok)


def test_infer_model_spec_awq_and_fallback():
    spec = infer_model_spec("Qwen/Qwen2.5-Coder-7B-Instruct-AWQ")
    assert spec["quant"] == "awq"
    assert spec["tool_parser"] == "hermes"

    unknown = infer_model_spec("org/custom-14b-awq")
    assert unknown["quant"] == "awq"
    assert unknown["min_vram_gb"] == 12.0


def test_server_config_defaults():
    cfg = ServerConfig(keep_tunnel_on_min=45, api_key_length=32)
    assert cfg.tunnel_order == ("cloudflare", "ngrok", "zrok")
    assert cfg.model_candidates()[0] == cfg.primary_model
