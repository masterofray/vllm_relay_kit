#!/usr/bin/env python3
"""Unit tests for Kaggle GPU T4 x2 support, speed optimizations, trigger CLI, and email template."""

from __future__ import annotations

import ast
import html as _html
import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

from vllm_relay import (
    ColabKeepAliveDisplay,
    GPUInfo,
    ServerConfig,
    VLLMCommandBuilder,
    VLLMProcessRunner,
    infer_model_spec,
    setup_logger,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CLIENT_DIR = REPO_ROOT / "client"
if str(CLIENT_DIR) not in sys.path:
    sys.path.insert(0, str(CLIENT_DIR))

import trigger_kaggle_server as tks  # noqa: E402


def test_kaggle_2xt4_model_specs() -> None:
    """All added Kaggle 2x T4 AWQ models expose expected quant and tool parser."""
    for model_id in (
        "Qwen/Qwen3-14B-AWQ",
        "Qwen/Qwen2.5-Coder-32B-Instruct-AWQ",
        "Qwen/Qwen3-32B-AWQ",
        "casperhansen/deepseek-r1-distill-qwen-32b-awq",
    ):
        spec = infer_model_spec(model_id)
        assert spec["quant"] == "awq", model_id
        assert spec["tool_parser"] == "hermes", model_id


def test_dual_t4_optimization_flags_and_failover(tmp_path: Path) -> None:
    """Prefix caching, GPU util 0.92, and CUDA-graph-first failover work cleanly."""
    cfg = ServerConfig(
        primary_model="Qwen/Qwen3-14B-AWQ",
        max_model_len=16384,
        kv_cache_dtype="auto",
        enable_prefix_caching=True,
        enforce_eager_override=False,
        gpu_memory_utilization=0.92,
        gpus=[GPUInfo("Tesla T4", 15.0, 7.5), GPUInfo("Tesla T4", 15.0, 7.5)],
    )
    assert cfg.effective_tp_size == 2
    assert cfg.enforce_eager is False
    assert cfg.effective_gpu_mem_util == 0.92

    cmd = VLLMCommandBuilder(cfg, probe_help=False).build_command(cfg.primary_model)
    assert "--enable-prefix-caching" in cmd
    assert "--enforce-eager" not in cmd
    assert cmd[cmd.index("--gpu-memory-utilization") + 1] == "0.92"

    profiles = VLLMProcessRunner(cfg, tmp_path / "vllm.log", setup_logger())._attempt_profiles(cfg.primary_model)
    assert profiles[0] == (16384, "auto", False)
    assert (16384, "auto", True) in profiles


def test_check_fit_respects_hf_home(tmp_path: Path) -> None:
    """check_fit() measures free disk on HF_HOME rather than disk_mount_path."""
    cfg = ServerConfig(
        primary_model="Qwen/Qwen2.5-Coder-32B-Instruct-AWQ",
        gpus=[GPUInfo("Tesla T4", 15.0, 7.5), GPUInfo("Tesla T4", 15.0, 7.5)],
    )
    with patch.dict(os.environ, {"HF_HOME": str(tmp_path)}), patch("shutil.disk_usage") as mock_du:
        mock_du.return_value = type("DU", (), {"free": 50 * 1024**3})()
        ok, reason = VLLMCommandBuilder(cfg, probe_help=False).check_fit(cfg.primary_model)
        assert ok, reason
        assert mock_du.call_args[0][0] == str(tmp_path)


def test_multigpu_vram_aggregation() -> None:
    """_get_gpu_vram_pct() aggregates memory across both T4 GPUs."""
    with patch("subprocess.check_output", return_value="7500, 15000\n15000, 15000\n"):
        pct = ColabKeepAliveDisplay._get_gpu_vram_pct()
        assert abs(pct - 75.0) < 0.01


def test_trigger_kaggle_metadata_and_overrides() -> None:
    """trigger_kaggle_server pins T4 x2 metadata and maps KAGGLE_TOKEN safely."""
    meta = tks.build_metadata("demo/kilo-kaggle-server", "Kilo Kaggle Server", "Kilo_Kaggle_Server.ipynb")
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is True
    assert meta["machine_shape"] == "NvidiaTeslaT4"

    with patch.dict(os.environ, {"KAGGLE_TOKEN": "KGAT_dummy_token"}, clear=False):
        env = tks.build_cli_env()
        assert env["KAGGLE_API_TOKEN"] == "KGAT_dummy_token"

    nb_path = REPO_ROOT / "notebook" / "Kilo_Kaggle_Server.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    patched = tks.patch_notebook_overrides(
        nb,
        model="Qwen/Qwen2.5-Coder-32B-Instruct-AWQ",
        ctx_len=8192,
        thinking=True,
        minutes=90,
        branch="main",
    )
    step0 = "".join(next(c["source"] for c in patched["cells"] if c.get("id") == "kg-step0-code"))
    step1 = "".join(next(c["source"] for c in patched["cells"] if c.get("id") == "kg-step1-code"))
    assert 'REPO_BRANCH = "main"' in step0
    assert 'PRIMARY_MODEL          = "Qwen/Qwen2.5-Coder-32B-Instruct-AWQ"' in step1
    assert "MAX_MODEL_LEN          = 8192" in step1
    assert "ENABLE_THINKING        = True" in step1
    assert "KEEP_TUNNEL_ON_MIN     = 90" in step1


def test_kaggle_notebook_contract_and_email_template() -> None:
    """Kilo_Kaggle_Server.ipynb compiles cleanly and matches branding/email requirements."""
    nb_path = REPO_ROOT / "notebook" / "Kilo_Kaggle_Server.ipynb"
    raw = nb_path.read_text(encoding="utf-8")
    assert "\u2014" not in raw, "Unexpected em dash in Kaggle notebook"
    assert "OpenAI Base URL" not in raw, "OpenAI Base URL should be removed"

    nb = json.loads(raw)
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            if src.strip():
                compile(src, f"{nb_path.name}:cell-{idx}", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT | ast.PyCF_ONLY_AST)

    email_src = "".join(next(c["source"] for c in nb["cells"] if c.get("id") == "kg-step5-email"))
    ns = {"html": _html, "read_secret": lambda k: "abcd efgh ijkl mnop" if k == "SMTP_PASSWORD" else None}
    exec(email_src, ns)

    mock_smtp = MagicMock()
    with patch("smtplib.SMTP_SSL") as mock_cls:
        mock_cls.return_value.__enter__.return_value = mock_smtp
        ok, info = ns["send_server_ready_email"](
            recipient="test@example.com",
            public_url="https://demo.trycloudflare.com",
            provider="cloudflare",
            api_key="kilo_test_token_12345678901234567890",
            model_name="Qwen/Qwen3-14B-AWQ",
            tp_size=2,
            max_model_len=16384,
            enable_thinking=False,
            keep_alive_min=45,
            platform_name="Kaggle",
        )
        assert ok, info
        msg = mock_smtp.send_message.call_args[0][0]
        plain = msg.get_body(preferencelist=("plain",)).get_content()
        html_body = msg.get_body(preferencelist=("html",)).get_content()
        assert "\u2014" not in msg["Subject"]
        assert "\u2014" not in plain and "\u2014" not in html_body
        assert "OpenAI Base URL" not in plain and "OpenAI Base URL" not in html_body
        assert "Arydatalabs AI Server &bull; Kaggle Engine" in html_body
        assert "Your Own AI models is still running!" in html_body
        assert "Sent automatically by <strong>OOccupy</strong> &bull; Powered by AryDataLabs" in html_body
