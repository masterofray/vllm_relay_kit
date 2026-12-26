from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
TEST_TOKEN = "launcher-test-token-with-at-least-24-characters"


class ModelHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/v1/models":
            self.send_error(404)
            return
        if self.headers.get("Authorization") != f"Bearer {TEST_TOKEN}":
            self.send_error(401)
            return
        body = json.dumps({"object": "list", "data": [{"id": "qwen3-8b-awq"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        return


def test_launcher_builds_private_kilo_config_and_runs(tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), ModelHandler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    port = server.server_address[1]

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_kilo = fake_bin / "kilo"
    fake_kilo.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, pathlib, sys\n"
        "config_path = pathlib.Path(os.environ['KILO_CONFIG'])\n"
        "config = json.loads(config_path.read_text())\n"
        "provider = config['provider']['vllm']\n"
        "assert config['model'] == 'vllm/qwen3-8b-awq'\n"
        "assert provider['options']['baseURL'] == os.environ['EXPECTED_BASE_URL']\n"
        "assert provider['options']['apiKey'] == '{env:KILO_REMOTE_API_KEY}'\n"
        "assert provider['npm'] == '@ai-sdk/openai-compatible'\n"
        "assert provider['models']['qwen3-8b-awq']['limit'] == {'context': 4096, 'output': 2048}\n"
        "assert os.environ['KILO_REMOTE_API_KEY'] == os.environ['EXPECTED_TOKEN']\n"
        "assert config_path.stat().st_mode & 0o077 == 0\n"
        "pathlib.Path(os.environ['CAPTURE_CONFIG_PATH']).write_text(str(config_path))\n"
        "print('fake kilo launcher test passed')\n",
        encoding="utf-8",
    )
    fake_kilo.chmod(0o755)

    base_url = f"http://127.0.0.1:{port}/v1"
    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{fake_bin}{os.pathsep}{env.get('PATH', '')}",
            "KILO_BASE_URL": f"http://127.0.0.1:{port}",
            "KILO_API_KEY": TEST_TOKEN,
            "KILO_MODEL_ALIAS": "qwen3-8b-awq",
            "KILO_CONTEXT_LENGTH": "4096",
            "KILO_OUTPUT_LIMIT": "2048",
            "EXPECTED_BASE_URL": base_url,
            "EXPECTED_TOKEN": TEST_TOKEN,
            "CAPTURE_CONFIG_PATH": str(tmp_path / "captured-config-path.txt"),
        }
    )
    try:
        result = subprocess.run(
            ["bash", str(REPO_ROOT / "kilo.sh"), "--version"],
            cwd=REPO_ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=20,
            check=False,
        )
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=3)

    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    assert "fake kilo launcher test passed" in result.stdout
    captured_path = Path((tmp_path / "captured-config-path.txt").read_text())
    assert not captured_path.exists(), "temporary Kilo config should be removed on exit"
