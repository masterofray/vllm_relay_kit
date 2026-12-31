# VLLM RELAY KIT - Need No Money for LLM
![Flow overall diagram sistem retry dan alert](./assets/flow_overall.webp)

<p align="center">
  | <a href="https://arydatalabs.pages.dev/"><b>Documentation</b></a> | <a  href="https://github.com/masterofray/vllm_relay_kit/tree/master/client/README.md"><b>Supported models</b></a> | <a href="https://arydatalabs.pages.dev/business/portfolio/"><b>Portfolio</b></a> | <a href="https://discord.com/users/1010173589045133363"><b>Discord</b></a> |
</p>

<p align="center">
  <a href="https://github.com/masterofray/vllm_relay_kit/stargazers">
    <img src="https://img.shields.io/github/stars/masterofray/vllm_relay_kit?style=social&label=Star" alt="GitHub stars">
  </a>
</p>

Run a private **vLLM AI server** on a free **Google Colab (`T4`)** or **Kaggle (`GPU T4 x2`)** runtime, then connect to it from your local PC over a password-protected HTTPS tunnel.

- **Colab notebook:** `notebook/Kilo_AI_Server.ipynb` (single T4, 15 GB VRAM, form widgets)
- **Kaggle notebook:** `notebook/Kilo_Kaggle_Server.ipynb` (dual T4 x2, ~30 GB total VRAM, `TP=2`, auto ready-email notification)
- **Local PC tools:** `client/run_kaggle_server.sh`, `client/trigger_kaggle_server.py`, `client/local_relay_client.sh`, `client/start_colab_server.py` (see [`client/README.md`](client/README.md))

---

## End-to-End Architecture & Execution Flow

For the details of flow, you can read this below.

```mermaid
flowchart TD
    subgraph PREP["1. One-Time Setup"]
        A1[Push updated repo to GitHub branch<br/>dev / main / master]
        A2[Add Secrets in Platform UI<br/>Kaggle Add-ons → Secrets or Colab]
        A3[Local PC: pip install -U kaggle<br/>chmod +x client/*.sh]
    end

    subgraph START["2. Choose How to Launch"]
        B1["Kaggle (Headless from PC)<br/>./client/run_kaggle_server.sh"]
        B2["Kaggle (Browser UI)<br/>Open notebook/Kilo_Kaggle_Server.ipynb<br/>Accelerator: GPU T4 x2 + Internet: On"]
        B3["Colab (Headless from PC)<br/>./client/local_relay_client.sh --boot-colab"]
        B4["Colab (Browser UI)<br/>Open notebook/Kilo_AI_Server.ipynb<br/>Runtime: T4 GPU"]
    end

    subgraph REMOTE["3. Cloud GPU Runtime (Step 0 → Step 6)"]
        C0["Step 0: Clone/pull vllm_relay_kit<br/>Kaggle: route HF_HOME to scratch disk<br/>+ dual-T4 NCCL stability env vars"]
        C1["Step 1: Config, GPU check & read Secrets<br/>(Colab: 1× T4 | Kaggle: 2× T4, TP=2)"]
        C2["Step 2: Generate/load API Key<br/>(kilo_... min 24 chars)"]
        C3["Step 3: Install vLLM & start model<br/>on private 127.0.0.1:8000"]
        C4["Step 4: Start Auth Gateway<br/>on 0.0.0.0:11435 (HTTP 401 without key)"]
        C5["Step 5: Open HTTPS Tunnel<br/>cloudflare → ngrok → zrok"]
        C5E["Step 5b (Kaggle): Send HTML Ready Email<br/>URL + API Token + Active Model"]
        C6["Step 6: Watchdog + Keep-Alive Timer<br/>Auto-cleanup & kernel stop at 00:00:00"]
    end

    subgraph LOCAL["4. Connect from Your Local PC"]
        D1["Copy URL & API Key<br/>(from Ready Email or notebook card)"]
        D2["Run ./client/local_relay_client.sh<br/>(or curl test / OpenAI client)"]
    end

    A1 --> A2 --> A3
    A3 --> B1
    A3 --> B2
    A3 --> B3
    A3 --> B4

    B1 -->|"Prompts hidden KAGGLE_TOKEN<br/>runs trigger_kaggle_server.py<br/>pins NvidiaTeslaT4 (T4 x2)"| C0
    B2 --> C0
    B3 -->|"Runs start_colab_server.py"| C0
    B4 --> C0

    C0 --> C1 --> C2 --> C3 --> C4 --> C5 --> C5E --> C6
    C5E -.->|"SMTP_PASSWORD (Gmail)"| D1
    C5 -.->|"Notebook card output"| D1
    D1 --> D2
```

### Exact Execution Order

1. **First:** Push the updated repository (`notebook/Kilo_Kaggle_Server.ipynb`, `src/vllm_relay/`, `client/`) to your GitHub branch (`dev`, `main`, or `master`). Both notebooks clone from GitHub in **Step 0**.
2. **Second:** Add the optional secrets you want (especially `SMTP_PASSWORD` on Kaggle so you receive the **Tunnel URL**, **API Token**, and **Active Model** by email when triggering headlessly).
3. **Third:** Launch either **Kaggle** (`./client/run_kaggle_server.sh` or Kaggle UI) or **Colab** (`./client/local_relay_client.sh --boot-colab` or Colab UI).
4. **Fourth:** Once Step 5 completes (and emails you on Kaggle), connect from your local PC using `./client/local_relay_client.sh` or any OpenAI-compatible tool pointed at `<PUBLIC_URL>/v1`.

---

## Keys & Secrets Reference (Where to Put Each One)

| Secret / Variable | Where to Put It | Required? | Purpose |
| :--- | :--- | :---: | :--- |
| `KAGGLE_TOKEN` | **Local PC terminal** (prompted by `run_kaggle_server.sh` or exported in shell) | **Yes** (for Kaggle CLI trigger) | Kaggle API token (`KGAT_...`) from **Kaggle → Settings → API**. Never read from `~/.kaggle/` and never saved to disk by the bash wrapper. |
| `KAGGLE_USERNAME` | **Local PC terminal** (prompted or exported) | **Yes** (for Kaggle CLI trigger) | Your Kaggle handle used to build `<username>/kilo-kaggle-server`. |
| `SMTP_PASSWORD` | **Kaggle Add-ons → Secrets** or **Colab Secrets** | Recommended for headless Kaggle | Gmail **App Password** used to send the formatted **Server Ready email** (Tunnel URL, API token, model name) and optional shutdown logs. Spaces are stripped automatically. |
| `SMTP_USER` | **Kaggle / Colab Secrets** | Optional | Sender Gmail address. Defaults to `NOTIFY_EMAIL_TO` / `SMTP_TO` if omitted. |
| `SMTP_TO` | **Kaggle / Colab Secrets** | Optional | Recipient email override when `NOTIFY_EMAIL_TO` / `SHUTDOWN_EMAIL_TO` is left blank. |
| `KILO_API_KEY` | **Kaggle / Colab Secrets** | Optional | Fixed gateway password (min. 24 chars). If blank, a random `kilo_...` key is generated every session. |
| `HF_TOKEN` (or `HUGGINGFACE_TOKEN`) | **Kaggle / Colab Secrets** | Optional | Required only for gated or private Hugging Face models. Public Qwen models do not need it. |
| `NGROK_AUTHTOKEN` | **Kaggle / Colab Secrets** | Optional | Enables **ngrok** tunnel (more stable SSE streaming than Cloudflare Quick Tunnel). |
| `ZROK_TOKEN` | **Kaggle / Colab Secrets** | Optional | Enables **zrok** tunnel as an option/fallback. |

> **No `~/.kaggle/` folder needed:** `client/run_kaggle_server.sh` deliberately skips reading `~/.kaggle/access_token` or `~/.kaggle/kaggle.json` and always prompts you to paste `KAGGLE_TOKEN` privately in your terminal (`read -rsp`).

---

## Google Colab vs. Kaggle (`GPU T4 x2`)

| Feature | Google Colab (`Kilo_AI_Server.ipynb`) | Kaggle (`Kilo_Kaggle_Server.ipynb`) |
| :--- | :--- | :--- |
| **Free GPU** | 1× NVIDIA T4 (`15 GB` VRAM) | **2× NVIDIA T4 (`GPU T4 x2`, ~30 GB total VRAM)** *(P100 retired Sep 15, 2026)* |
| **Tensor Parallel (`TP`)** | `TP = 1` | **`TP = 2`** (automatic via `ServerConfig.effective_tp_size`) |
| **Default Model** | `Qwen/Qwen2.5-Coder-7B-Instruct-AWQ` | **`Qwen/Qwen3-14B-AWQ`** (coding + daily use) |
| **Default Fallback** | `casperhansen/mistral-nemo-instruct-2407-awq` | `Qwen/Qwen2.5-Coder-14B-Instruct-AWQ` |
| **Heavy Coding Option** | `Qwen/Qwen2.5-Coder-14B-Instruct-AWQ` (`4096–8192` ctx) | **`Qwen/Qwen2.5-Coder-32B-Instruct-AWQ`** (`8192–12288` ctx) |
| **Default `MAX_MODEL_LEN`** | `16768` | `16384` (drop to `8192` for 32B AWQ) |
| **`KV_CACHE_DTYPE`** | `"auto"` | `"auto"` (T4 CC 7.5 does not support hardware FP8 KV cache) |
| **Default `VLLM_TOOL_CALL_PARSER`** | `"kilo"` (maps to `hermes`) | `"hermes"` |
| **Model Cache / Disk** | `/content` | **Scratch disk (`HF_HOME` → `/kaggle/temp/huggingface` or `/tmp/huggingface`)** so `/kaggle/working` stays under its 20 GB limit |
| **Default Auto-Stop Timer** | `70` min | `120` min (Kaggle allows up to 12h/run, ~30 GPU hrs/week) |
| **UI Format** | Colab `# @param` form widgets | Clean standard Jupyter Python variables + Coding & Daily Use LLM tables |
| **Ready Email Notification** | Shutdown log email only (`SEND_SHUTDOWN_EMAIL`) | **Formatted HTML + plain-text Ready Email** (`SEND_READY_EMAIL = True`) right after Step 5 |
| **Headless CLI Trigger** | `./client/local_relay_client.sh --boot-colab` | `./client/run_kaggle_server.sh` (calls `trigger_kaggle_server.py`) |

---

## Quick Start

### Option A: Kaggle Headless Trigger (Recommended)

```bash
python3 -m pip install -U kaggle
chmod +x client/run_kaggle_server.sh client/local_relay_client.sh

# Default (Qwen/Qwen3-14B-AWQ, ctx=16384, 120 min)
./client/run_kaggle_server.sh

# Override for heavy coding (32B across both T4 GPUs)
./client/run_kaggle_server.sh \
  --model Qwen/Qwen2.5-Coder-32B-Instruct-AWQ \
  --ctx 8192 \
  --minutes 120 \
  --no-think

# Check run status or remaining weekly GPU hours
./client/run_kaggle_server.sh --status
./client/run_kaggle_server.sh --quota
```

Wait for the **`[Kilo AI Server Ready]`** email in your inbox, then connect from your local PC using the command included in the email:

```bash
KILO_BASE_URL="https://<TUNNEL-URL>" \
KILO_API_KEY="<GATEWAY-TOKEN>" \
KILO_MODEL_ALIAS="<ACTIVE-MODEL>" \
./client/local_relay_client.sh
```

### Option B: Browser UI (Colab or Kaggle)

1. Open `notebook/Kilo_AI_Server.ipynb` (Colab) or `notebook/Kilo_Kaggle_Server.ipynb` (Kaggle).
2. Enable GPU (**Colab:** `T4 GPU` | **Kaggle:** `Accelerator: GPU T4 x2` and `Internet: On`).
3. Verify `REPO_BRANCH` in **Step 0** and model settings in **Step 1**.
4. Run all cells from **Step 0** to **Step 6**.

### Option C: Quick `curl` Test

```bash
curl -sS "https://<TUNNEL-URL>/v1/chat/completions" \
  -H "Authorization: Bearer <KILO_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<ACTIVE-MODEL>",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

---

## Do's and Don'ts

### Do
- **Do** push repo changes to your GitHub branch (`dev`, `main`, or `master`) before running either notebook: Step 0 pulls from GitHub.
- **Do** set Kaggle Accelerator to **`GPU T4 x2`** and toggle **Internet: On** (phone verification required).
- **Do** add `SMTP_PASSWORD` (Gmail App Password) in Kaggle Secrets when triggering headlessly so you receive the Tunnel URL, API key, and model name automatically.
- **Do** keep `HF_HOME` pointed at Kaggle scratch disk (`/kaggle/temp` or `/tmp`) when running 14B–32B models.
- **Do** keep `KV_CACHE_DTYPE = "auto"` on T4 GPUs.
- **Do** drop `MAX_MODEL_LEN` to `8192` (or `12288`) when running 32B AWQ models on 2× T4.
- **Do** add `NGROK_AUTHTOKEN` or `ZROK_TOKEN` and put `ngrok` or `zrok` first in `TUNNEL_PRIORITY` if Cloudflare Quick Tunnel interrupts long streaming (SSE) replies.

### Don't
- **Don't** hardcode `KAGGLE_TOKEN`, `SMTP_PASSWORD`, `KILO_API_KEY`, or `HF_TOKEN` inside notebooks, scripts, or Git commits.
- **Don't** set `KV_CACHE_DTYPE = "fp8"` on T4 GPUs: FP8 KV cache requires Ada/Hopper (compute capability ≥ 8.9).
- **Don't** download 14B–32B model weights into `/kaggle/working`: you will hit the 20 GB persistent storage quota.
- **Don't** expect `kaggle kernels output` to stream live tunnel URLs while the notebook is still running; use the Step 5 **Ready Email** (or a static ngrok/zrok domain).
- **Don't** disable `HARD_KILL_ON_TIMEOUT` if you run notebooks unattended, or you may burn through your weekly Kaggle/Colab GPU quota.
- **Don't** forward the Ready Email to others: it contains a live bearer token for your active GPU session.

---

## Project Layout

```text
vllm_relay_kit/
├── assets/                                # Architecture & result diagrams
├── client/
│   ├── README.md                          # End-user guide for local PC tools
│   ├── run_kaggle_server.sh               # Interactive Kaggle trigger (prompts hidden KAGGLE_TOKEN)
│   ├── trigger_kaggle_server.py           # Kaggle CLI orchestrator (GPU T4 x2 metadata + overrides)
│   ├── local_relay_client.sh              # Laptop Kilo CLI launcher (Colab & Kaggle)
│   └── start_colab_server.py              # Headless Colab runner (--boot-colab)
├── notebook/
│   ├── Kilo_AI_Server.ipynb               # Google Colab notebook (1× T4)
│   ├── Kilo_Kaggle_Server.ipynb           # Kaggle notebook (2× T4, TP=2, Ready Email)
│   └── requirements.txt
├── src/vllm_relay/
│   ├── core/                              # Config, 2× T4 model specs, GPU/platform check, secrets, tokens
│   ├── server/                            # vLLM installer, HF_HOME-aware runner, auth gateway
│   ├── network/                           # Tunnel fallback (cloudflare → ngrok → zrok)
│   └── monitor/                           # Watchdog, dual-GPU VRAM dashboard, auto-stop
├── tests/                                 # Unit tests (no GPU required)
├── pyproject.toml
└── README.md
```

---

## Local Testing (No GPU Required)

```bash
python -m pip install -e ".[dev]"
pytest -q
bash -n client/local_relay_client.sh client/run_kaggle_server.sh
python3 client/trigger_kaggle_server.py --username demo_user --dry-run
```

Here is a screenshot of running Kilo CLI locally over the tunnel:
![KILO CLI](./assets/result.png)
