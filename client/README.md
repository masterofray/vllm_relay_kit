# Client Tools Guide

Everything in this folder runs on **your local PC** so you can start a free cloud AI server on **Kaggle** or **Google Colab** and connect to it with the **Kilo CLI**.

## Files in This Folder

* **`run_kaggle_server.sh`** - Easy terminal launcher that starts `notebook/Kilo_Kaggle_Server.ipynb` on Kaggle **GPU T4 x2**. It asks you to paste your `KAGGLE_TOKEN` privately right in the terminal (it does **not** look for or read `~/.kaggle/` files).

* **`trigger_kaggle_server.py`** - The Python script called by `run_kaggle_server.sh`. It packages your notebook settings (model, context length, thinking mode, timer) and triggers the run via the Kaggle CLI.

* **`local_relay_client.sh`** - Connects your laptop to the running server (Kaggle or Colab), checks `/v1/models`, auto-detects the active model, creates a temporary private `kilo.jsonc` config, starts `kilo`, and deletes the config when you exit.

* **`start_colab_server.py`** - Headless runner used by `local_relay_client.sh --boot-colab` when launching on Google Colab.

## Start Your AI Server on Kaggle (Step by Step)

### 1. One-Time Setup on Your PC

1. Make sure you have **Python 3** and install the Kaggle CLI:

   ```
   python3 -m pip install -U kaggle
   
   ```

2. Make the launcher scripts executable:

   ```
   chmod +x client/run_kaggle_server.sh client/local_relay_client.sh
   
   ```

3. Make sure your Kaggle account has **phone verification** completed (needed for free GPU and Internet access), then create an API token in **Kaggle → Settings → API** (it usually starts with `KGAT_...`). You do **not** need to download `kaggle.json` or create a `.kaggle` folder.

### 2. Trigger `Kilo_Kaggle_Server.ipynb`

Run the bash script from the repository root:

```
./client/run_kaggle_server.sh

```

The script will ask you in your terminal to:

1. **Paste your `KAGGLE_TOKEN`** - input is hidden so your token never shows on screen and is never saved to disk.

2. **Enter your Kaggle username** - used to push the notebook to `<username>/kilo-kaggle-server`.

By default, it starts a **private** Kaggle notebook on **`GPU T4 x2`** (2 × 15 GB = \~30 GB total VRAM) with Internet enabled and **`Qwen/Qwen3-14B-AWQ`** loaded for coding and daily use.

### 3. Pick a Different Model or Settings (Optional)

You can override the notebook defaults right from the command line without editing the `.ipynb` file:

```
# Heavy coding (32B model across both T4 GPUs)
./client/run_kaggle_server.sh \
  --model Qwen/Qwen2.5-Coder-32B-Instruct-AWQ \
  --ctx 8192 \
  --minutes 120 \
  --no-think

# Daily use & reasoning (enable Qwen3 thinking mode)
./client/run_kaggle_server.sh \
  --model Qwen/Qwen3-14B-AWQ \
  --ctx 16384 \
  --minutes 90 \
  --think

```

To preview the generated Kaggle settings **without** starting a GPU run (and without entering a token):

```
./client/run_kaggle_server.sh --username YOUR_USERNAME --dry-run

```

### 4. Check Status, Quota, or Logs

```
# Check if your Kaggle notebook is queued, running, or finished
./client/run_kaggle_server.sh --status

# Check how many free GPU hours you have left this week
./client/run_kaggle_server.sh --quota

# Download saved notebook outputs/logs after a run
./client/run_kaggle_server.sh --output ./kaggle_out

```

> **Tip for faster logins:** If you don't want to type your token on every command during one terminal session, run `export KAGGLE_TOKEN="KGAT_..."` and `export KAGGLE_USERNAME="your_username"` in your current terminal window. Both disappear automatically when you close the terminal.

### Common Kaggle Launcher Flags

| Flag | Default | What It Does | 
| ----- | ----- | ----- | 
| `--model <id>` | `Qwen/Qwen3-14B-AWQ` | Overrides `PRIMARY_MODEL` in Step 1 of the notebook. | 
| `--fallback-model <id>` | `Qwen/Qwen2.5-Coder-14B-Instruct-AWQ` | Overrides `FALLBACK_MODEL`. | 
| `--ctx <tokens>` | `16384` | Overrides `MAX_MODEL_LEN` (use `8192` for 32B models). | 
| `--think` / `--no-think` | `--no-think` | Turns Qwen3 `<think>` reasoning mode on or off. | 
| `--minutes <num>` | `120` | Auto-stop timer in minutes to protect your weekly GPU quota. | 
| `--branch <name>` | `dev` | Git branch cloned inside the Kaggle notebook. | 
| `--tunnel-priority <list>` | `cloudflare,ngrok,zrok` | Order of tunnel providers to try (e.g. `ngrok,zrok,cloudflare`). | 
| `--slug <name>` | `kilo-kaggle-server` | Custom Kaggle notebook slug (or `username/slug`). | 
| `--public` | Private | Makes the pushed Kaggle notebook public instead of private. | 
| `--wait` | Off | Keeps polling status until the run completes or stops. | 
| `--status` / `--quota` | - | Checks current run status or remaining weekly GPU hours. | 
| `--output <dir>` | - | Downloads run output files into `<dir>`. | 
| `--dry-run` | - | Prints the metadata config without calling Kaggle. | 

## Connect Your Laptop to the Running Server

Once your **Kaggle** or **Colab** notebook reaches **Step 5**, copy the **Public Tunnel URL** and **API Key** shown on screen, then run:

```
./client/local_relay_client.sh

```

Or pass them directly:

```
KILO_BASE_URL="https://your-tunnel-url" \
KILO_API_KEY="your-api-key" \
./client/local_relay_client.sh

```

To test the connection without opening Kilo CLI:

```
KILO_BASE_URL="https://your-tunnel-url" \
KILO_API_KEY="your-api-key" \
./client/local_relay_client.sh --check-only

```

## Using Google Colab Automatically (`--boot-colab`)

If you prefer Google Colab and have `google-colab-cli` installed (`pip install google-colab-cli`), you can provision, start, and connect in one step:

```
./client/local_relay_client.sh --boot-colab

```

Stop the Colab VM when you're done so you don't waste quota:

```
colab stop -s vllm-relay

```

## Security & Troubleshooting

* **Your `KAGGLE_TOKEN` is never saved:** `run_kaggle_server.sh` prompts with hidden input (`read -rsp`) and passes it only in memory to the Kaggle CLI process.

* **No `~/.kaggle/` folder needed:** You don't have to create or manage local Kaggle credential files.

* **HTTP 401 / 403:** Your API key doesn't match the active server. Copy the latest key from Step 2 (or your fixed `KILO_API_KEY` secret).

* **HTTP 502 / 503:** The tunnel is up, but vLLM is still loading model weights into GPU memory. Wait a moment and retry.

* **Cloudflare Quick Tunnel drops long replies:** Add `NGROK_AUTHTOKEN` or `ZROK_TOKEN` to Kaggle/Colab Secrets and pass `--tunnel-priority ngrok,zrok,cloudflare`.