#!/usr/bin/env bash
set -Eeuo pipefail

# Remote Kilo CLI launcher for vllm_relay_kit (v0.4.0+).
# Reads the API key from the environment or a hidden prompt, verifies /v1/models,
# auto-detects the active model ID when not overridden, writes a private temporary
# kilo.jsonc config, and removes it automatically on exit.
#
# Launcher-only flags (all other args are forwarded verbatim to `kilo`):
#   --boot-colab   Provision/reuse a Colab GPU session via google-colab-cli,
#                  execute start_colab_server.py, and auto-connect once ready.
#   --check-only   Verify endpoint, auth, and active models without starting Kilo.
#   --relay-help   Show launcher usage and supported environment variables.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# --- Helpers -----------------------------------------------------------------
red()    { printf '\033[31m%s\033[0m\n' "$*" >&2; }
yellow() { printf '\033[33m%s\033[0m\n' "$*" >&2; }
green()  { printf '\033[32m%s\033[0m\n' "$*"; }
info()   { printf '\033[36m%s\033[0m\n' "$*"; }

trim() {
  local s="${1-}"
  s="${s#"${s%%[![:space:]]*}"}"
  s="${s%"${s##*[![:space:]]}"}"
  printf '%s' "$s"
}

is_positive_int() {
  [[ "${1-}" =~ ^[1-9][0-9]*$ ]]
}

show_relay_help() {
  cat <<'HELP'
Usage:
  ./client/local_relay_client.sh [--boot-colab] [--check-only] [--relay-help] [kilo args...]

Environment variables:
  KILO_BASE_URL           Tunnel URL (with or without /v1). Alias: KILO_REMOTE_BASE_URL
  KILO_API_KEY            Bearer API key (min 24 chars). Alias: KILO_REMOTE_API_KEY
  KILO_MODEL_ALIAS        Model ID override (auto-detected from /v1/models if unset).
                          Alias: KILO_REMOTE_MODEL_ID
  KILO_CONTEXT_LENGTH     Context token limit (default: 4096)
  KILO_OUTPUT_LIMIT       Max output tokens (default: 4096)
  KILO_TIMEOUT_MS         Request timeout in ms (default: 600000)
  KILO_CHUNK_TIMEOUT_MS   Streaming chunk timeout in ms (default: 120000)
  KILO_NODE_HEAP_MB       Node.js max old space size in MB (default: 1024)
  KILO_PREFLIGHT_RETRIES  Number of /v1/models retries (default: 2)

Colab CLI variables (used with --boot-colab):
  COLAB_SESSION_NAME      Named Colab session (default: vllm-relay)
  COLAB_GPU               GPU type for new session (default: T4)
  COLAB_RUNNER_SCRIPT     Path to start_colab_server.py (auto-detected beside script)
  COLAB_BOOT_TIMEOUT_SEC  Max seconds to wait for readiness block (default: 900)
  COLAB_STOP_ON_EXIT      Set to 1 to run `colab stop` when Kilo exits (default: 0)

Examples:
  ./client/local_relay_client.sh --boot-colab
  KILO_BASE_URL=https://xxxx.trycloudflare.com ./client/local_relay_client.sh --check-only
  KILO_BASE_URL=https://xxxx.ngrok-free.app KILO_API_KEY=... ./client/local_relay_client.sh
HELP
}

# --- Parse launcher-only flags without swallowing Kilo flags -----------------
CHECK_ONLY=0
BOOT_COLAB=0
KILO_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --boot-colab)
      BOOT_COLAB=1
      shift
      ;;
    --check-only)
      CHECK_ONLY=1
      shift
      ;;
    --relay-help)
      show_relay_help
      exit 0
      ;;
    --)
      shift
      KILO_ARGS+=("$@")
      break
      ;;
    *)
      KILO_ARGS+=("$1")
      shift
      ;;
  esac
done

# --- Dependencies ------------------------------------------------------------
for bin in curl python3; do
  if ! command -v "$bin" >/dev/null 2>&1; then
    red "Missing required command: $bin. Please install it first."
    exit 127
  fi
done
if [[ $BOOT_COLAB -eq 1 ]] && ! command -v colab >/dev/null 2>&1; then
  red "Command 'colab' not found. Install google-colab-cli first:"
  echo "  uv tool install google-colab-cli   # or: pip install google-colab-cli" >&2
  exit 127
fi
if [[ $CHECK_ONLY -eq 0 ]] && ! command -v kilo >/dev/null 2>&1; then
  red "Command 'kilo' not found. Install it with: npm install -g @kilocode/cli"
  exit 127
fi

# --- Configuration -----------------------------------------------------------
RAW_BASE_URL="${KILO_BASE_URL:-${KILO_REMOTE_BASE_URL:-}}"
MODEL_EXPLICIT=0
if [[ -n "${KILO_MODEL_ALIAS:-${KILO_REMOTE_MODEL_ID:-}}" ]]; then
  MODEL_EXPLICIT=1
fi
REMOTE_MODEL_ID="$(trim "${KILO_MODEL_ALIAS:-${KILO_REMOTE_MODEL_ID:-}}")"
REMOTE_API_KEY="$(trim "${KILO_API_KEY:-${KILO_REMOTE_API_KEY:-}}")"
REMOTE_CONTEXT_LENGTH="$(trim "${KILO_CONTEXT_LENGTH:-4096}")"
REMOTE_OUTPUT_LIMIT="$(trim "${KILO_OUTPUT_LIMIT:-4096}")"
TIMEOUT_MS="$(trim "${KILO_TIMEOUT_MS:-600000}")"
CHUNK_TIMEOUT_MS="$(trim "${KILO_CHUNK_TIMEOUT_MS:-120000}")"
NODE_HEAP_MB="$(trim "${KILO_NODE_HEAP_MB:-1024}")"
PREFLIGHT_RETRIES="$(trim "${KILO_PREFLIGHT_RETRIES:-2}")"

COLAB_SESSION_NAME="$(trim "${COLAB_SESSION_NAME:-vllm-relay}")"
COLAB_GPU="$(trim "${COLAB_GPU:-T4}")"
COLAB_BOOT_TIMEOUT_SEC="$(trim "${COLAB_BOOT_TIMEOUT_SEC:-900}")"
COLAB_STOP_ON_EXIT="$(trim "${COLAB_STOP_ON_EXIT:-0}")"

for var_pair in \
  "KILO_CONTEXT_LENGTH:$REMOTE_CONTEXT_LENGTH" \
  "KILO_OUTPUT_LIMIT:$REMOTE_OUTPUT_LIMIT" \
  "KILO_TIMEOUT_MS:$TIMEOUT_MS" \
  "KILO_CHUNK_TIMEOUT_MS:$CHUNK_TIMEOUT_MS" \
  "KILO_NODE_HEAP_MB:$NODE_HEAP_MB" \
  "KILO_PREFLIGHT_RETRIES:$PREFLIGHT_RETRIES" \
  "COLAB_BOOT_TIMEOUT_SEC:$COLAB_BOOT_TIMEOUT_SEC"; do
  name="${var_pair%%:*}"
  val="${var_pair#*:}"
  if ! is_positive_int "$val"; then
    red "Invalid numeric value for ${name}: '${val}' (must be a positive integer)."
    exit 2
  fi
done

# --- Private temp workspace --------------------------------------------------
umask 077
TMP_CONFIG_DIR="$(mktemp -d "${TMPDIR:-/tmp}/kilo-remote.XXXXXX")"
COLAB_EXEC_PID=""
cleanup() {
  if [[ -n "$COLAB_EXEC_PID" ]] && kill -0 "$COLAB_EXEC_PID" 2>/dev/null; then
    kill "$COLAB_EXEC_PID" 2>/dev/null || true
  fi
  if [[ $BOOT_COLAB -eq 1 && "$COLAB_STOP_ON_EXIT" == "1" ]]; then
    info "Stopping Colab session '${COLAB_SESSION_NAME}'..."
    colab stop -s "$COLAB_SESSION_NAME" >/dev/null 2>&1 || true
  fi
  rm -rf "$TMP_CONFIG_DIR"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

MODELS_JSON="${TMP_CONFIG_DIR}/models.json"
CONFIG_FILE="${TMP_CONFIG_DIR}/kilo.jsonc"
COLAB_LOG="${TMP_CONFIG_DIR}/colab_boot.log"

# --- Optional: Boot remote Colab runtime via google-colab-cli ----------------
if [[ $BOOT_COLAB -eq 1 ]]; then
  COLAB_RUNNER_SCRIPT="${COLAB_RUNNER_SCRIPT:-}"
  if [[ -z "$COLAB_RUNNER_SCRIPT" ]]; then
    for candidate in \
      "${SCRIPT_DIR}/start_colab_server.py" \
      "${SCRIPT_DIR}/../start_colab_server.py" \
      "./start_colab_server.py"; do
      if [[ -f "$candidate" ]]; then
        COLAB_RUNNER_SCRIPT="$candidate"
        break
      fi
    done
  fi
  if [[ -z "$COLAB_RUNNER_SCRIPT" || ! -f "$COLAB_RUNNER_SCRIPT" ]]; then
    red "Could not find start_colab_server.py. Set COLAB_RUNNER_SCRIPT=/path/to/start_colab_server.py."
    exit 2
  fi

  info "Checking Colab session '${COLAB_SESSION_NAME}'..."
  if colab status -s "$COLAB_SESSION_NAME" >/dev/null 2>&1; then
    green "Reusing active Colab session '${COLAB_SESSION_NAME}'."
  else
    info "Provisioning new Colab session '${COLAB_SESSION_NAME}' (GPU=${COLAB_GPU})..."
    colab new -s "$COLAB_SESSION_NAME" --gpu "$COLAB_GPU"
  fi

  info "Executing ${COLAB_RUNNER_SCRIPT} on Colab session '${COLAB_SESSION_NAME}'..."
  : > "$COLAB_LOG"
  colab exec -s "$COLAB_SESSION_NAME" -f "$COLAB_RUNNER_SCRIPT" >"$COLAB_LOG" 2>&1 &
  COLAB_EXEC_PID=$!

  DEADLINE=$((SECONDS + COLAB_BOOT_TIMEOUT_SEC))
  READY=0
  while (( SECONDS < DEADLINE )); do
    if grep -q "===END_VLLM_RELAY_READY===" "$COLAB_LOG" 2>/dev/null; then
      READY=1
      break
    fi
    if ! kill -0 "$COLAB_EXEC_PID" 2>/dev/null; then
      red "Colab runner exited before becoming ready. Last log lines:"
      tail -n 30 "$COLAB_LOG" >&2 || true
      exit 1
    fi
    sleep 2
  done

  if [[ $READY -ne 1 ]]; then
    red "Timed out after ${COLAB_BOOT_TIMEOUT_SEC}s waiting for Colab server readiness."
    tail -n 30 "$COLAB_LOG" >&2 || true
    exit 1
  fi

  PARSED_READY="$(python3 - "$COLAB_LOG" <<'PY'
import sys
from pathlib import Path

lines = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace").splitlines()
inside = False
values = {}
for line in lines:
    s = line.strip()
    if s == "===VLLM_RELAY_READY===":
        inside = True
        continue
    if s == "===END_VLLM_RELAY_READY===":
        break
    if inside and "=" in s:
        k, v = s.split("=", 1)
        values[k.strip()] = v.strip()

print(values.get("TUNNEL_URL", ""))
print(values.get("API_KEY", ""))
print(values.get("MODEL_ID", ""))
print(values.get("TUNNEL_PROVIDER", ""))
PY
)"

  BOOT_URL="$(sed -n '1p' <<< "$PARSED_READY")"
  BOOT_KEY="$(sed -n '2p' <<< "$PARSED_READY")"
  BOOT_MODEL="$(sed -n '3p' <<< "$PARSED_READY")"
  BOOT_PROVIDER="$(sed -n '4p' <<< "$PARSED_READY")"

  if [[ -z "$BOOT_URL" || -z "$BOOT_KEY" ]]; then
    red "Readiness block was missing TUNNEL_URL or API_KEY."
    exit 1
  fi

  RAW_BASE_URL="$BOOT_URL"
  REMOTE_API_KEY="$BOOT_KEY"
  if [[ $MODEL_EXPLICIT -eq 0 && -n "$BOOT_MODEL" ]]; then
    REMOTE_MODEL_ID="$BOOT_MODEL"
    MODEL_EXPLICIT=1
  fi
  green "Colab server ready via ${BOOT_PROVIDER:-tunnel}: ${BOOT_URL}"
  if [[ "$COLAB_STOP_ON_EXIT" != "1" ]]; then
    info "When finished, stop the GPU VM with: colab stop -s ${COLAB_SESSION_NAME}"
  fi
fi

# --- Prompt for missing URL / API key ---------------------------------------
if [[ -z "$RAW_BASE_URL" ]]; then
  read -r -p "Tunnel URL (e.g. https://xxxx.trycloudflare.com): " RAW_BASE_URL
fi
REMOTE_BASE_URL="$(trim "$RAW_BASE_URL")"
REMOTE_BASE_URL="${REMOTE_BASE_URL%/}"
if [[ ! "$REMOTE_BASE_URL" =~ ^https?:// ]]; then
  red "Tunnel URL must start with http:// or https://"
  exit 2
fi
[[ "$REMOTE_BASE_URL" == */v1 ]] || REMOTE_BASE_URL="${REMOTE_BASE_URL}/v1"

if [[ -z "$REMOTE_API_KEY" ]]; then
  read -r -s -p "Bearer API key (input hidden): " REMOTE_API_KEY
  printf '\n'
  REMOTE_API_KEY="$(trim "$REMOTE_API_KEY")"
fi
if [[ ${#REMOTE_API_KEY} -lt 24 ]]; then
  red "API key is too short (minimum 24 characters)."
  exit 2
fi

if [[ "$REMOTE_BASE_URL" == *".trycloudflare.com"* ]]; then
  yellow "Note: Cloudflare Quick Tunnels can occasionally drop long SSE streams. Use ngrok/zrok if streaming times out."
fi

# --- Pre-flight check with retries ------------------------------------------
info "Checking ${REMOTE_BASE_URL}/models ..."
HTTP_CODE="000"
CURL_STATUS=0
for ((attempt = 1; attempt <= PREFLIGHT_RETRIES; attempt++)); do
  set +e
  HTTP_CODE="$(printf 'header = "Authorization: Bearer %s"\n' "$REMOTE_API_KEY" | \
    curl --config - --silent --show-error --output "$MODELS_JSON" --write-out '%{http_code}' \
    --connect-timeout 10 --max-time 35 "${REMOTE_BASE_URL}/models")"
  CURL_STATUS=$?
  set -e
  if [[ $CURL_STATUS -eq 0 && "$HTTP_CODE" == "200" ]]; then
    break
  fi
  if [[ "$HTTP_CODE" == "401" || "$HTTP_CODE" == "403" || "$HTTP_CODE" == "404" ]]; then
    break
  fi
  if [[ $attempt -lt $PREFLIGHT_RETRIES ]]; then
    yellow "Attempt ${attempt}/${PREFLIGHT_RETRIES} failed (curl=${CURL_STATUS}, HTTP=${HTTP_CODE:-000}). Retrying in 2s..."
    sleep 2
  fi
done

if [[ $CURL_STATUS -ne 0 || "$HTTP_CODE" != "200" ]]; then
  red "Pre-flight check failed (curl=${CURL_STATUS}, HTTP=${HTTP_CODE:-000})."
  case "${HTTP_CODE:-000}" in
    401|403)
      echo "Authentication rejected. Copy the active API key from the Colab/Kaggle notebook output." >&2 ;;
    404)
      echo "Path /v1/models not found. Verify the tunnel URL points to the vLLM relay gateway." >&2 ;;
    502|503)
      echo "Gateway is reachable, but the vLLM inference server is still starting or restarting." >&2 ;;
    000)
      echo "Could not reach tunnel. Check the URL, your connection, and Colab/Kaggle runtime status." >&2 ;;
    *)
      echo "Check the tunnel URL and server logs (HTTP ${HTTP_CODE:-000})." >&2 ;;
  esac
  exit 1
fi

# --- Inspect active models & resolve model ID --------------------------------
DETECTED_INFO="$(python3 - "$MODELS_JSON" "$REMOTE_MODEL_ID" "$MODEL_EXPLICIT" <<'PY'
import json
import sys
from pathlib import Path

raw_path = Path(sys.argv[1])
requested = sys.argv[2]
explicit = sys.argv[3] == "1"

try:
    payload = json.loads(raw_path.read_text(encoding="utf-8"))
except Exception:
    payload = {}

ids = [
    str(item["id"]).strip()
    for item in payload.get("data", [])
    if isinstance(item, dict) and item.get("id")
]

if not explicit:
    selected = ids[0] if ids else "qwen3-8b-awq"
    warn = ""
else:
    selected = requested
    if ids and requested not in ids:
        warn = f"Requested model '{requested}' not in server list: {', '.join(ids)}"
    else:
        warn = ""

print(selected)
print(",".join(ids))
print(warn)
PY
)"

REMOTE_MODEL_ID="$(sed -n '1p' <<< "$DETECTED_INFO")"
AVAILABLE_MODELS="$(sed -n '2p' <<< "$DETECTED_INFO")"
MODEL_WARNING="$(sed -n '3p' <<< "$DETECTED_INFO")"

green "Endpoint active and Bearer token valid."
if [[ -n "$AVAILABLE_MODELS" ]]; then
  info "Available models: ${AVAILABLE_MODELS}"
fi
if [[ -n "$MODEL_WARNING" ]]; then
  yellow "Warning: ${MODEL_WARNING}"
fi

if [[ $CHECK_ONLY -eq 1 ]]; then
  green "Pre-flight check complete (selected model: vllm/${REMOTE_MODEL_ID})."
  exit 0
fi

# --- Write private kilo.jsonc ------------------------------------------------
export KILO_REMOTE_API_KEY="$REMOTE_API_KEY"
export KILO_REMOTE_BASE_URL="$REMOTE_BASE_URL"
export KILO_REMOTE_MODEL_ID="$REMOTE_MODEL_ID"
export KILO_REMOTE_CONTEXT_LENGTH="$REMOTE_CONTEXT_LENGTH"
export KILO_REMOTE_OUTPUT_LIMIT="$REMOTE_OUTPUT_LIMIT"
export KILO_REMOTE_TIMEOUT_MS="$TIMEOUT_MS"
export KILO_REMOTE_CHUNK_TIMEOUT_MS="$CHUNK_TIMEOUT_MS"

python3 - "$CONFIG_FILE" <<'PY'
import json
import os
import sys
from pathlib import Path

config = {
    "$schema": "https://app.kilo.ai/config.json",
    "model": f"vllm/{os.environ['KILO_REMOTE_MODEL_ID']}",
    "provider": {
        "vllm": {
            "npm": "@ai-sdk/openai-compatible",
            "name": "Colab/Kaggle vLLM Server",
            "options": {
                "baseURL": os.environ["KILO_REMOTE_BASE_URL"],
                "apiKey": "{env:KILO_REMOTE_API_KEY}",
                "timeout": int(os.environ["KILO_REMOTE_TIMEOUT_MS"]),
                "chunkTimeout": int(os.environ["KILO_REMOTE_CHUNK_TIMEOUT_MS"]),
            },
            "models": {
                os.environ["KILO_REMOTE_MODEL_ID"]: {
                    "name": os.environ["KILO_REMOTE_MODEL_ID"],
                    "limit": {
                        "context": int(os.environ["KILO_REMOTE_CONTEXT_LENGTH"]),
                        "output": int(os.environ["KILO_REMOTE_OUTPUT_LIMIT"]),
                    },
                }
            },
        }
    },
}
Path(sys.argv[1]).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
PY

export KILO_CONFIG="$CONFIG_FILE"
export NODE_OPTIONS="${NODE_OPTIONS:---max-old-space-size=${NODE_HEAP_MB}}"

info "Launching Kilo with vllm/${REMOTE_MODEL_ID} ..."
set +e
if [[ ${#KILO_ARGS[@]} -gt 0 ]]; then
  kilo "${KILO_ARGS[@]}"
else
  kilo
fi
STATUS=$?
set -e
exit "$STATUS"