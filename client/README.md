# Run Client Tools

This folder holds the scripts you run on your laptop to connect the Kilo CLI to a remote `vllm_relay` v0.4.0 server running on Google Colab or Kaggle.

## What's Inside

- **`local_relay_client.sh`** — Connects your laptop to the remote server, checks `/v1/models`, auto-detects the active model, creates a temporary private `kilo.jsonc` config, launches `kilo`, and deletes the config file when you exit.
- **`start_colab_server.py`** — Headless Python runner executed remotely by `google-colab-cli` when you use `--boot-colab`. It clones `vllm_relay_kit`, starts vLLM, the auth gateway, the tunnel, and the watchdog, then prints the connection info so the launcher can pick it up automatically.

## How It Works (Flow)

```mermaid
flowchart TD
    A[Start on laptop] --> B{Choose mode}
    B -->|Automatic: --boot-colab| C[colab new/status creates or reuses GPU VM]
    C --> D[colab exec runs start_colab_server.py]
    D --> E[Clone repo & start vLLM + Gateway + Tunnel + Watchdog]
    E --> F[Print VLLM_RELAY_READY block]
    F --> G[local_relay_client.sh parses URL, API key & model ID]
    B -->|Manual: Notebook already running| H[Enter Tunnel URL & API key]
    H --> G
    G --> I[Pre-flight GET /v1/models with Bearer token]
    I -->|200 OK| J[Auto-detect model & write temp kilo.jsonc]
    I -->|Error| K[Show clear error hint & exit]
    J --> L[Run kilo CLI]
    L --> M[Exit: delete temp kilo.jsonc]
    M --> N{COLAB_STOP_ON_EXIT=1?}
    N -->|Yes| O[Run colab stop]
    N -->|No| P[Keep VM running until you stop it]
```
<br/>

or in part more simple:<br/>
![Local Clients diagram](../assets/localclients.webp)

## Prerequisites

- **Required for all modes**: `curl`, `python3`, and Kilo CLI (`npm install -g @kilocode/cli`).
- **Required only for `--boot-colab`**: `google-colab-cli` on Linux or macOS (`uv tool install google-colab-cli` or `pip install google-colab-cli`), signed in with your Google account.

Make the launcher executable once:

```bash
chmod +x client/local_relay_client.sh
```

## Quick Start

### Option A: Automatic Boot with Google Colab CLI (`--boot-colab`)

Start a Colab GPU session, boot the server, and launch Kilo automatically:

```bash
./client/local_relay_client.sh --boot-colab
```

When you are done, stop the GPU VM so it does not keep using your quota:

```bash
colab stop -s vllm-relay
```

To stop the VM automatically when Kilo exits, set `COLAB_STOP_ON_EXIT=1`.

### Option B: Connect to an Already Running Notebook

If you started `notebook/Kilo_AI_Server.ipynb` manually in Colab or Kaggle, copy the Tunnel URL and API key from the notebook output and run:

```bash
./client/local_relay_client.sh
```

You can also pass them as environment variables:

```bash
KILO_BASE_URL=https://xxxx.ngrok-free.app \
KILO_API_KEY="your-api-key-here" \
./client/local_relay_client.sh
```

### Option C: Test the Connection Only

Check whether the tunnel, Bearer token, and active model are working without launching Kilo:

```bash
KILO_BASE_URL=https://xxxx.trycloudflare.com \
KILO_API_KEY="your-api-key-here" \
./client/local_relay_client.sh --check-only
```

Show launcher help and options anytime with:

```bash
./client/local_relay_client.sh --relay-help
```

## Launcher Flags

All other flags (such as `--version` or `--help`) are passed straight through to `kilo`.

| Flag | What it does |
| --- | --- |
| `--boot-colab` | Provisions or reuses a Colab GPU session, runs `start_colab_server.py`, reads the tunnel info automatically, and connects. |
| `--check-only` | Tests `/v1/models` and prints available models without starting Kilo. |
| `--relay-help` | Displays launcher usage and environment variables. |

## Environment Variables

### `local_relay_client.sh`

| Variable | Default | Purpose |
| --- | --- | --- |
| `KILO_BASE_URL` | Prompt | Public tunnel URL (with or without `/v1`). Alias: `KILO_REMOTE_BASE_URL`. |
| `KILO_API_KEY` | Prompt | Bearer API key (minimum 24 characters). Alias: `KILO_REMOTE_API_KEY`. |
| `KILO_MODEL_ALIAS` | Auto-detect | Overrides the model ID returned by `/v1/models`. Alias: `KILO_REMOTE_MODEL_ID`. |
| `KILO_CONTEXT_LENGTH` | `4096` | Context token limit written to `kilo.jsonc`. |
| `KILO_OUTPUT_LIMIT` | `4096` | Maximum output tokens written to `kilo.jsonc`. |
| `KILO_TIMEOUT_MS` | `600000` | Request timeout in milliseconds. |
| `KILO_CHUNK_TIMEOUT_MS` | `120000` | Streaming chunk timeout in milliseconds. |
| `KILO_NODE_HEAP_MB` | `1024` | Node.js memory limit (`--max-old-space-size`). |
| `KILO_PREFLIGHT_RETRIES` | `2` | Number of `/v1/models` attempts before failing. |
| `COLAB_SESSION_NAME` | `vllm-relay` | Named Colab session used by `--boot-colab`. |
| `COLAB_GPU` | `T4` | GPU type requested when creating a new Colab session. |
| `COLAB_RUNNER_SCRIPT` | Auto-detected | Path to `start_colab_server.py`. |
| `COLAB_BOOT_TIMEOUT_SEC` | `900` | Seconds to wait for the server readiness block. |
| `COLAB_STOP_ON_EXIT` | `0` | Set to `1` to run `colab stop` when Kilo exits. |

### `start_colab_server.py`

| Variable | Default | Purpose |
| --- | --- | --- |
| `VLLM_RELAY_REPO_URL` | `https://github.com/masterofray/vllm_relay_kit.git` | Git repository cloned on the Colab VM. |
| `VLLM_RELAY_BRANCH` | `dev` | Branch to clone (`dev`, `main`, or `master`). |
| `KILO_MODEL_ID` | `Qwen/Qwen2.5-Coder-7B-Instruct-AWQ` | Model to load in vLLM. |
| `KILO_CONTEXT_LENGTH` | `8192` | Context length configured on the server. |
| `TUNNEL_ORDER` | `cloudflare,ngrok,zrok` | Comma-separated tunnel fallback order. |
| `KEEP_TUNNEL_ON_MIN` | `70` | Auto-shutdown timer in minutes. |
| `HARD_KILL_ON_TIMEOUT` | `1` | Set to `1` to send `SIGKILL` when the timer expires. |

## Quick Troubleshooting

- **HTTP 401 / 403**: Your API key does not match the active server. Copy the latest key from the notebook or runner output.
- **HTTP 404**: Check that the tunnel URL points to the `vllm_relay` gateway and not an unrelated service.
- **HTTP 502 / 503**: The gateway is up, but vLLM is still loading the model or restarting. Wait a moment and retry.
- **Cloudflare Quick Tunnel drops streams**: Temporary `trycloudflare.com` URLs can interrupt long SSE responses. Switch to ngrok or zrok if streaming keeps timing out.
- **Security note**: Your API key is never written to a permanent file and is passed to `curl` via stdin (`--config -`). The temporary `kilo.jsonc` is stored with private permissions (`umask 077`) and removed automatically when you exit.
