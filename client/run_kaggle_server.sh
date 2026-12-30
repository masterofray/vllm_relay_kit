#!/usr/bin/env bash
set -euo pipefail

# Trigger notebook/Kilo_Kaggle_Server.ipynb on Kaggle GPU T4 x2 using KAGGLE_TOKEN.
# Does not read ~/.kaggle files; asks you to type or paste KAGGLE_TOKEN in the terminal.
# Never prints or stores KAGGLE_TOKEN on disk.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY_RUNNER="${SCRIPT_DIR}/trigger_kaggle_server.py"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  exec python3 "${PY_RUNNER}" --help
fi

is_dry_run=0
for arg in "$@"; do
  if [[ "$arg" == "--dry-run" ]]; then
    is_dry_run=1
    break
  fi
done

# Always ask to input/paste KAGGLE_TOKEN privately in the terminal (skip only on --dry-run)
if [[ "$is_dry_run" -eq 0 && -z "${KAGGLE_TOKEN:-}" && -z "${KAGGLE_API_TOKEN:-}" ]]; then
  read -rsp "Paste your KAGGLE_TOKEN (input hidden): " KAGGLE_TOKEN
  echo
  if [[ -z "${KAGGLE_TOKEN}" ]]; then
    echo "Error: KAGGLE_TOKEN cannot be empty." >&2
    exit 1
  fi
  export KAGGLE_TOKEN
fi

# Ask for KAGGLE_USERNAME if missing and not running --quota or passing --username
has_user=0
if [[ -n "${KAGGLE_USERNAME:-}" ]]; then
  has_user=1
else
  for arg in "$@"; do
    if [[ "$arg" == "--username" || "$arg" == "--quota" ]]; then
      has_user=1
      break
    fi
  done
fi

if [[ "$has_user" -eq 0 ]]; then
  read -rp "Enter your Kaggle username: " KAGGLE_USERNAME
  if [[ -z "${KAGGLE_USERNAME}" ]]; then
    echo "Error: Kaggle username cannot be empty." >&2
    exit 1
  fi
  export KAGGLE_USERNAME
fi

exec python3 "${PY_RUNNER}" "$@"
