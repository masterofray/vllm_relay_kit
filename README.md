# Kilo AI Server (Colab / Kaggle GPU)

**This repository runs the AI server in a Google Colab or Kaggle GPU notebook. Your laptop only runs Kilo CLI/TUI through `kilo.sh`.** It does not run vLLM, FastAPI, or any model process locally.

## Architecture

```text
Google Colab / Kaggle (GPU runtime)                  Your laptop
┌───────────────────────────────────────────┐      ┌──────────────────────────┐
│ Kilo_AI_Server.ipynb                       │      │ npm install -g           │
│   1. Install vLLM into notebook runtime    │      │   @kilocode/cli          │
│   2. Download/load coding model on GPU     │      │                          │
│   3. vLLM OpenAI-compatible API            │      │ ./kilo.sh                │
│   4. Bearer-token gateway                  │◄────►│   Kilo CLI / TUI          │
│   5. Cloudflare → ngrok → zrok tunnel      │ HTTPS│   your local workspace   │
│   6. Keep-alive + cleanup / kernel stop    │      │                          │
└───────────────────────────────────────────┘      └──────────────────────────┘
```

- **Notebook = server.** All vLLM installation, model download, GPU inference, gateway, public tunnel, timer, and shutdown happen inside Colab/Kaggle.
- **Laptop = client.** `kilo.sh` checks the tunnel URL and bearer token, writes a temporary Kilo custom-provider config, then starts the installed `kilo` CLI.
- The vLLM server binds to `127.0.0.1`; the public tunnel reaches only the authenticated gateway. Never expose port 8000 directly.

## Repository layout

```text
Kilo-AI-Server/
├── Kilo_AI_Server.ipynb       # Colab/Kaggle GPU server and vLLM installer
├── kilo.sh                    # Laptop launcher for Kilo CLI/TUI
├── requirements-server.txt    # Gateway and tunnel dependencies (not vLLM)
├── src/kilo_server/
│   ├── gateway.py             # Bearer-authenticated OpenAI-compatible proxy
│   └── runtime.py             # Starts vLLM, gateway, tunnels, and cleanup
├── tests/                     # Local tests, no GPU required
├── .github/workflows/ci.yml
├── .env.example
└── README.md
```

## 1. Prepare the repository

Clone this repository on your laptop and push it to a private/public GitHub repo. In `Kilo_AI_Server.ipynb`, set `KILO_AI_SERVER_REPO` to your GitHub URL (or edit `REPO_URL` in the bootstrap cell). When the notebook already runs from a checked-out repo folder, no URL is needed.

## 2. Start the server in Colab or Kaggle

1. Open `Kilo_AI_Server.ipynb` in Colab or Kaggle.
2. Enable a supported NVIDIA GPU accelerator.
3. Set repository URL in the bootstrap cell if the source folder is not already present.
4. Add optional platform secrets:
   - `NGROK_AUTHTOKEN` for ngrok fallback.
   - `ZROK_ENABLE_TOKEN` for zrok fallback.
   - Cloudflare Quick Tunnel requires no token.
5. Run notebook cells from top to bottom.
6. The dependency cell installs vLLM **inside the notebook runtime** using `uv pip install --system --torch-backend=auto vllm` and verifies its import/version.
7. The startup cell starts vLLM on the GPU, then the authenticated gateway, then the first available tunnel in this order: Cloudflare → ngrok → zrok.
8. Copy the printed tunnel URL, model alias, context length, and bearer API key to your laptop. Treat the API key as a password. Do not commit notebook outputs.

### GPU compatibility and starting model

The notebook checks `torch.cuda` and NVIDIA compute capability before installation. Current vLLM wheels require NVIDIA compute capability 7.5 or newer; T4 (7.5), L4 (8.9), and A100 (8.0) meet that floor. P100 (6.0) and V100 (7.0) do not.

Default model: `Qwen/Qwen3-8B-AWQ`, served as `qwen3-8b-awq` with the native vLLM Qwen3 tool-call parser. Safe initial settings for a 16 GB T4 are context 4096 and one sequence. Larger GPUs can try a longer context or more concurrent sequences after verifying free VRAM. To change the model, edit `KILO_MODEL_ID`, `KILO_MODEL_ALIAS`, and (when necessary) `KILO_TOOL_CALL_PARSER` in the notebook secrets/config cell.

A smaller fallback to test on tight GPU quotas is `Qwen/Qwen3-4B-Instruct-2507`; use a matching served alias. The model must be able to emit tool calls correctly for Kilo's agent workflow. Model quality and speed vary with quantization, context, GPU, and vLLM release.

### Runtime lifetime and cleanup

`KEEP_ALIVE_MINUTES` controls how long the server stays available. On expiry, the notebook stops tunnel → gateway → vLLM, then sends SIGKILL to the notebook kernel when `HARD_KILL_KERNEL_ON_TIMEOUT=True`. If you manually interrupt the monitor cell, it performs graceful service cleanup and does not hard-kill the kernel. Set `UNASSIGN_COLAB_ON_TIMEOUT=True` only when you want to ask Colab to unassign its runtime before the fallback kill.

The notebook cannot prevent Colab/Kaggle from reclaiming an idle or quota-limited session earlier. Free-tier GPU sessions are temporary; a tunnel URL and API key are valid only while that notebook server is alive.

## 3. Prepare your laptop

Install Node.js and Kilo CLI once:

```bash
npm install -g @kilocode/cli --no-audit --no-fund --prefer-offline
chmod +x ./kilo.sh
```

Run from the directory/project you want Kilo to work on:

```bash
./kilo.sh
```

The script prompts for the tunnel URL and API key if they are not supplied as environment variables. It automatically appends `/v1` to the URL, checks `GET /v1/models` with the bearer token, generates a temporary `kilo.jsonc` custom provider using Kilo's `openai-compatible` provider protocol, and runs `kilo "$@"`. The temporary config is private and deleted on exit.

Optional non-interactive use:

```bash
export KILO_BASE_URL="https://your-active-tunnel.example"
export KILO_API_KEY="paste-the-session-api-key"
export KILO_MODEL_ALIAS="qwen3-8b-awq"
export KILO_CONTEXT_LENGTH="4096"
./kilo.sh
```

On Windows, use WSL2 or Git Bash with Bash, `curl`, `python3`, and Kilo CLI available in `PATH`.

## 4. API endpoints

The gateway exposes only the routes Kilo needs:

- `GET /healthz` — minimal tunnel health probe (no inference data).
- `GET /v1/models` — requires `Authorization: Bearer <token>`.
- `POST /v1/chat/completions` — requires bearer token; streaming SSE is forwarded.
- `POST /v1/completions` and `POST /v1/responses` — restricted allowlisted routes; actual upstream support depends on installed vLLM version.

Every request other than `/healthz` requires the generated API key. Request bodies are size-limited. The upstream vLLM port is not exposed publicly.

## 5. Tunnel fallback behavior

`KILO_TUNNEL_PROVIDER=auto` tries Cloudflare Quick Tunnel first, then ngrok, then zrok. A provider is considered successful only after the public `/v1/models` endpoint returns HTTP 200 with the current API key. `KILO_TUNNEL_PROVIDER` can be set to `cloudflare`, `ngrok`, or `zrok` to force one provider.

Free tunnel URLs are ephemeral and can change when a session restarts. Keep the active notebook output and client environment synchronized. Cloudflare Quick Tunnel is convenient for testing; ngrok and zrok require their corresponding account setup/token.

## 6. Configuration reference

Notebook environment variables:

| Variable | Default | Purpose |
|---|---:|---|
| `KILO_MODEL_ID` | `Qwen/Qwen3-8B-AWQ` | Hugging Face model ID loaded by vLLM |
| `KILO_MODEL_ALIAS` | `qwen3-8b-awq` | Public model name seen by Kilo |
| `KILO_MAX_MODEL_LEN` | `4096` | vLLM context length |
| `KILO_GPU_MEMORY_UTILIZATION` | `0.90` | Fraction of GPU VRAM reserved for vLLM |
| `KILO_MAX_NUM_SEQS` | `1` | Concurrent sequences; raise carefully |
| `KILO_TOOL_CALL_PARSER` | `qwen3` | vLLM tool-call parser |
| `KILO_TUNNEL_PROVIDER` | `auto` | `cloudflare`, `ngrok`, `zrok`, or `auto` |
| `KEEP_ALIVE_MINUTES` | `180` | Notebook service lifetime |

Laptop launcher variables:

| Variable | Purpose |
|---|---|
| `KILO_BASE_URL` | Active tunnel URL; `/v1` is added automatically |
| `KILO_API_KEY` | API key printed by the currently running notebook |
| `KILO_MODEL_ALIAS` | Model alias printed by notebook |
| `KILO_CONTEXT_LENGTH` | Should match `KILO_MAX_MODEL_LEN` |
| `KILO_OUTPUT_LIMIT` | Kilo model output limit (default 4096) |

## 7. Troubleshooting

- **GPU capability error:** choose a T4/L4/A100 or newer GPU. P100/V100 are below the current wheel floor.
- **vLLM import or CUDA error after install:** inspect install output, restart the Colab/Kaggle runtime, then run cells from the top. Do not mix multiple manually installed Torch/CUDA versions in one session.
- **CUDA out of memory:** lower context to 2048/4096, keep `KILO_MAX_NUM_SEQS=1`, or choose a smaller model.
- **vLLM starts then exits:** inspect `logs/vllm.log`; common causes are insufficient VRAM/disk, unsupported model quantization, or incompatible GPU wheel.
- **Gateway returns 401:** the API key must be copied from the same currently running notebook session.
- **Laptop gets HTTP 404:** use the full active tunnel URL, not the `/v1` suffix in `KILO_BASE_URL`; `kilo.sh` appends `/v1` itself.
- **Gateway returns 502/503:** vLLM may still be loading or has exited; inspect runtime log files.
- **Tunnel unavailable:** check that the Colab/Kaggle notebook monitor is still running and that the provider has not been reclaimed.

## 8. Local tests

Tests do not require GPU or a live tunnel:

```bash
python -m pip install -e ".[dev]"
pytest -q
bash -n kilo.sh
```

The notebook is syntax-validated in CI. Actual model download, GPU inference, and public tunnel connectivity must be verified in your own Colab/Kaggle session because they depend on its GPU allocation, account limits, and secrets.

## Security notes

- Treat the API key and tunnel URL as credentials. Rotate by restarting notebook (a new API key is generated each run).
- Do not commit notebook outputs, runtime logs, or API keys.
- Keep vLLM bound to loopback and expose only the authenticated gateway.
- Do not use a public free tunnel as a permanent production endpoint.
- Kilo CLI runs with the permissions you grant it in the laptop workspace. Review file edits and terminal commands as you normally would for any coding agent.
