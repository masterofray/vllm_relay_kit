#!/usr/bin/env bash
set -Eeuo pipefail

# Remote Kilo CLI launcher. The API key is read from the environment or a hidden prompt.
# Kilo CLI 1.x uses kilo.jsonc custom providers; OPENAI_BASE_URL alone is not sufficient.

REMOTE_BASE_URL="${KILO_BASE_URL:-${KILO_REMOTE_BASE_URL:-}}"
REMOTE_MODEL_ID="${KILO_MODEL_ALIAS:-${KILO_REMOTE_MODEL_ID:-qwen3-8b-awq}}"
REMOTE_CONTEXT_LENGTH="${KILO_CONTEXT_LENGTH:-4096}"
REMOTE_OUTPUT_LIMIT="${KILO_OUTPUT_LIMIT:-4096}"
REMOTE_API_KEY="${KILO_API_KEY:-${KILO_REMOTE_API_KEY:-}}"
NODE_HEAP_MB="${KILO_NODE_HEAP_MB:-1024}"

red() { printf '\033[31m%s\033[0m\n' "$*" >&2; }
green() { printf '\033[32m%s\033[0m\n' "$*"; }

if [[ -z "$REMOTE_BASE_URL" ]]; then
  read -r -p "URL tunnel (contoh https://xxxx.trycloudflare.com): " REMOTE_BASE_URL
fi
REMOTE_BASE_URL="${REMOTE_BASE_URL%/}"
[[ "$REMOTE_BASE_URL" == */v1 ]] || REMOTE_BASE_URL="${REMOTE_BASE_URL}/v1"

if [[ ! "$REMOTE_BASE_URL" =~ ^https?:// ]]; then
  red "URL harus diawali http:// atau https://"
  exit 2
fi
if [[ -z "$REMOTE_API_KEY" ]]; then
  read -r -s -p "Bearer API key (input disembunyikan): " REMOTE_API_KEY
  printf '\n'
fi
if [[ ${#REMOTE_API_KEY} -lt 24 ]]; then
  red "API key terlalu pendek. Minimal 24 karakter."
  exit 2
fi

if ! command -v curl >/dev/null 2>&1; then
  red "curl tidak ditemukan. Install curl terlebih dahulu."
  exit 127
fi
if ! command -v python3 >/dev/null 2>&1; then
  red "python3 tidak ditemukan. Install Python 3 terlebih dahulu."
  exit 127
fi
if ! command -v kilo >/dev/null 2>&1; then
  red "Perintah kilo tidak ditemukan. Install dengan: npm install -g @kilocode/cli"
  exit 127
fi

printf 'Memeriksa endpoint %s/models ...\n' "$REMOTE_BASE_URL"
set +e
HTTP_CODE="$(printf 'header = "Authorization: Bearer %s"\n' "$REMOTE_API_KEY" | \
  curl --config - --silent --show-error --output /dev/null --write-out '%{http_code}' \
  --connect-timeout 10 --max-time 35 "${REMOTE_BASE_URL}/models")"
CURL_STATUS=$?
set -e
if [[ $CURL_STATUS -ne 0 || "$HTTP_CODE" != "200" ]]; then
  red "Pre-flight gagal (curl=${CURL_STATUS}, HTTP=${HTTP_CODE:-000})."
  case "${HTTP_CODE:-000}" in
    401) echo "Token ditolak. Salin API key dari output notebook yang sedang aktif." >&2 ;;
    404) echo "Path /v1/models tidak ditemukan. Pastikan URL tunnel benar dan berakhir dengan /v1." >&2 ;;
    502|503) echo "Gateway aktif tetapi inference server belum siap atau sedang restart." >&2 ;;
    000) echo "Tunnel tidak dapat dijangkau. Periksa URL, koneksi, dan status runtime Colab/Kaggle." >&2 ;;
    *) echo "Periksa URL tunnel dan log server. HTTP ${HTTP_CODE:-000}." >&2 ;;
  esac
  exit 1
fi
green "Endpoint aktif dan bearer token valid."

# The config is stored in a private temporary directory and removed after Kilo exits.
# KILO_CONFIG marks it as trusted, allowing {env:KILO_REMOTE_API_KEY} substitution.
umask 077
TMP_CONFIG_DIR="$(mktemp -d "${TMPDIR:-/tmp}/kilo-remote.XXXXXX")"
cleanup() { rm -rf "$TMP_CONFIG_DIR"; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
CONFIG_FILE="${TMP_CONFIG_DIR}/kilo.jsonc"
export KILO_REMOTE_API_KEY="$REMOTE_API_KEY"
export KILO_REMOTE_BASE_URL="$REMOTE_BASE_URL"
export KILO_REMOTE_MODEL_ID="$REMOTE_MODEL_ID"
export KILO_REMOTE_CONTEXT_LENGTH="$REMOTE_CONTEXT_LENGTH"
export KILO_REMOTE_OUTPUT_LIMIT="$REMOTE_OUTPUT_LIMIT"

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
                "timeout": 600000,
                "chunkTimeout": 120000,
            },
            "models": {
                os.environ["KILO_REMOTE_MODEL_ID"]: {
                    "name": "Remote Coding Model",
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
printf 'Menjalankan Kilo dengan provider vllm/%s ...\n' "$REMOTE_MODEL_ID"
set +e
kilo "$@"
STATUS=$?
set -e
exit "$STATUS"
