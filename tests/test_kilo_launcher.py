#!/usr/bin/env python3
"""End-to-end test for client/local_relay_client.sh using a mock kilo CLI."""

from __future__ import annotations

__author__     = "Aryanto"
__copyright__  = "Copyright 2026, Masterofray/vllm_relay_kit"
__credits__    = ["aryanto"]
__license__    = "GNU_Public"
__version__    = "1.0.0"
__maintainer__ = "masterofray"
__email__      = "aryanto.dandan@gmail.com"
__status__     = "Development"
__created__    = "2026-12-25"
__modified__   = "2026-12-27"

import json
import os
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
LAUNCHER_PATH = REPO_ROOT / "client" / "local_relay_client.sh"
TEST_TOKEN = "launcher-test-token-with-at-least-24-characters"


class ModelHandler(BaseHTTPRequestHandler):
    """Mock /v1/models endpoint enforcing Bearer authentication."""

    def do_GET(self) -> None:
        if self.path != "/v1/models":
            self.send_error(404)
            return
        if self.headers.get("Authorization") != f"Bearer {TEST_TOKEN}":
            self.send_error(401)
            return
        body = json.dumps({"object": "list", "data": [{"id": "qwen2.5-coder-7b-awq"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args) -> None:
        return


def test_launcher_builds_private_kilo_config_and_runs(tmp_path: Path) -> None:
    """local_relay_client.sh validates /v1/models, writes temp config, and removes it on exit."""
    assert LAUNCHER_PATH.is_file(), f"Launcher script not found at {LAUNCHER_PATH}"

    server = ThreadingHTTPServer(("127.0.0.1", 0), ModelHandler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    port = server.server_address[1]

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_kilo = fake_bin / "kilo"
    fake_kilo.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, pathlib\n"
        "config_path = pathlib.Path(os.environ['KILO_CONFIG'])\n"
        "config = json.loads(config_path.read_text())\n"
        "provider = config['provider']['vllm']\n"
        "assert config['model'] == 'vllm/qwen2.5-coder-7b-awq'\n"
        "assert provider['options']['baseURL'] == os.environ['EXPECTED_BASE_URL']\n"
        "assert provider['options']['apiKey'] == '{env:KILO_REMOTE_API_KEY}'\n"
        "pathlib.Path(os.environ['CAPTURE_CONFIG_PATH']).write_text(str(config_path))\n"
        "print('fake kilo launcher test passed')\n",
        encoding="utf-8",
    )
    fake_kilo.chmod(0o755)

    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{fake_bin}{os.pathsep}{env.get('PATH', '')}",
            "KILO_BASE_URL": f"http://127.0.0.1:{port}",
            "KILO_API_KEY": TEST_TOKEN,
            "KILO_MODEL_ALIAS": "qwen2.5-coder-7b-awq",
            "KILO_CONTEXT_LENGTH": "4096",
            "KILO_OUTPUT_LIMIT": "2048",
            "EXPECTED_BASE_URL": f"http://127.0.0.1:{port}/v1",
            "CAPTURE_CONFIG_PATH": str(tmp_path / "captured-config-path.txt"),
        }
    )
    try:
        result = subprocess.run(
            ["bash", str(LAUNCHER_PATH), "--version"],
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
    assert not captured_path.exists()
