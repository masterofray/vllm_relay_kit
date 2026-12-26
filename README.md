# `vllm_relay_kit`

Run a private **vLLM AI server** on a free **Google Colab** or **Kaggle GPU**, then connect to it from your laptop over a public HTTPS tunnel protected by an API key.

---

## How It Works

```text
Google Colab / Kaggle (GPU)                        Your Laptop
┌──────────────────────────────────────┐          ┌───────────────────────────┐
│ notebook/Kilo_AI_Server.ipynb        │          │ client/local_relay_client.sh
│   └─ imports from src/vllm_relay/    │          │ or curl / OpenAI SDK      │
│        1. core/    (config & key)    │◄────────►│                           │
│        2. server/  (vLLM + gateway)  │  HTTPS   │ Base URL: <tunnel>/v1     │
│        3. network/ (CF→ngrok→zrok)   │          │ Key:      Bearer <key>    │
│        4. monitor/ (watchdog+timer)  │          │                           │
└──────────────────────────────────────┘          └───────────────────────────┘
```

- **vLLM runs privately** on `127.0.0.1:8000` (never exposed directly).
- **Gateway protects access** and requires `Authorization: Bearer <API_KEY>` or `X-API-Key: <API_KEY>`.
- **Tunnel fallback** tries `cloudflare` → `ngrok` → `zrok` automatically.
- **Auto-stop timer** cleans up processes and shuts down the Colab/Kaggle kernel when time is up.

---

## Keys & Secrets (All Optional)

Add secrets in **Colab Secrets** (🔑 icon on the left sidebar) or **Kaggle Add-ons → Secrets** before running the notebook:

| Secret Name | Needed? | Where to Get It | What It Does |
| :--- | :---: | :--- | :--- |
| `KILO_API_KEY` | Optional | Make up your own (min. 24 chars) | Fixed password for your tunnel. If omitted, a random key is generated every session. |
| `NGROK_AUTHTOKEN` | Optional | [ngrok dashboard](https://www.google.com/search?q=https%3A%2F%2Fdashboard.ngrok.com%2F) | Enables **ngrok** as a tunnel option/fallback. |
| `ZROK_TOKEN` | Optional | [zrok console](https://www.google.com/search?q=https%3A%2F%2Fapi.zrok.io%2F) | Enables **zrok** as a tunnel option/fallback. |
| `HF_TOKEN` | Optional | [Hugging Face tokens](https://www.google.com/search?q=https%3A%2F%2Fhuggingface.co%2Fsettings%2Ftokens) | Needed only for gated or private models. |
| `SMTP_USER` | Optional | Your email address | Sender address when `SEND_SHUTDOWN_EMAIL = True`. |
| `SMTP_PASSWORD` | Optional | Email provider (Gmail App Password) | Password for sending the shutdown log email. |
| `SMTP_TO` | Optional | Your email address | Recipient address for the shutdown log email. |

> **No keys required to start:** Cloudflare Quick Tunnel works without any account or token, and the API key is generated automatically.

---

## Quick Start (Colab or Kaggle)

1. Open `notebook/Kilo_AI_Server.ipynb` in Google Colab or Kaggle.
2. Select a **GPU runtime** (recommended: **T4 GPU**).
3. In **Step 0**, pick your branch (`dev`, `main`, or `master`).
4. *(Optional)* Add any secrets from the table above.
5. Run all cells from **Step 0** to **Step 6** in order.
6. Copy the **API Key** (Step 2) and **Public URL** (Step 5) to use on your laptop.

---

## Connect from Your Laptop

### Option 1: Quick `curl` Test

```bash
curl -sS "https://<TUNNEL-URL>/v1/chat/completions" \
  -H "Authorization: Bearer <KILO_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-Coder-7B-Instruct-AWQ",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

### Option 2: Kilo CLI Launcher

```bash
chmod +x client/local_relay_client.sh
KILO_BASE_URL="https://<TUNNEL-URL>" \
KILO_MODEL_ALIAS="Qwen/Qwen2.5-Coder-7B-Instruct-AWQ" \
./client/local_relay_client.sh
```

The script asks for your API key privately, checks `/v1/models`, creates a temporary config file, and deletes it when you exit.

---

## Project Layout

```text
vllm_relay_kit/
├── .github/workflows/validation.yml   # Automated CI checks (dev, main, master)
├── client/local_relay_client.sh       # Laptop CLI launcher
├── notebook/Kilo_AI_Server.ipynb      # Main Colab/Kaggle notebook
├── src/vllm_relay/
│   ├── core/                          # Config, GPU check, secrets, logs, API key generator
│   ├── server/                        # vLLM installer, runner, authenticated gateway
│   ├── network/                       # Tunnel fallback (cloudflare -> ngrok -> zrok)
│   └── monitor/                       # Watchdog + keep-alive dashboard + auto-kill
├── tests/                             # Unit tests (no GPU needed)
├── pyproject.toml
└── README.md
```

---

## Streaming & Auto-Stop Notes

- **Streaming tip:** Cloudflare Quick Tunnels do not guarantee full Server-Sent Events (SSE) support. If streaming cuts off, add `NGROK_AUTHTOKEN` or `ZROK_TOKEN` and change `TUNNEL_PRIORITY` (for example: `ngrok,zrok,cloudflare`).
- **Auto-stop behavior:** When `KEEP_TUNNEL_ON_MIN` hits zero, the notebook stops the watchdog, closes the tunnel, terminates `vllm` and the gateway, optionally emails logs, and runs `runtime.unassign()` (Colab) plus `SIGKILL` (Colab & Kaggle).

---

## Local Testing (No GPU Required)

```bash
python -m pip install -e ".[dev]"
pytest -q
bash -n client/local_relay_client.sh
```
