from __future__ import annotations

from kilo_server.runtime import KiloServerRuntime


def test_vllm_command_uses_awq_and_qwen3_parser(tmp_path, monkeypatch):
    monkeypatch.setenv("KILO_MODEL_ID", "Qwen/Qwen3-8B-AWQ")
    monkeypatch.setenv("KILO_MODEL_ALIAS", "qwen3-8b-awq")
    monkeypatch.setenv("KILO_MAX_MODEL_LEN", "4096")
    monkeypatch.setenv("KILO_TOOL_CALL_PARSER", "qwen3")
    runtime = KiloServerRuntime(work_dir=tmp_path)

    command = runtime._vllm_command()
    assert command[:3] == ["vllm", "serve", "Qwen/Qwen3-8B-AWQ"]
    assert command[command.index("--served-model-name") + 1] == "qwen3-8b-awq"
    assert command[command.index("--max-model-len") + 1] == "4096"
    assert command[command.index("--tool-call-parser") + 1] == "qwen3"
    assert command[command.index("--quantization") + 1] == "awq"
    assert "--disable-log-requests" not in command
