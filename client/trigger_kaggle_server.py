#!/usr/bin/env python3
from __future__ import annotations

"""Trigger and manage notebook/Kilo_Kaggle_Server.ipynb on Kaggle GPU T4 x2 via Kaggle CLI.

Accepts a Kaggle API token via ``KAGGLE_TOKEN`` (mapped automatically to
``KAGGLE_API_TOKEN`` for Kaggle CLI 2.x) without printing or persisting the secret.

Examples:
    # Dry-run to inspect generated kernel-metadata.json
    KAGGLE_USERNAME=myuser python3 client/trigger_kaggle_server.py --dry-run

    # Push and trigger Kilo_Kaggle_Server.ipynb on GPU T4 x2
    KAGGLE_TOKEN="KGAT_..." KAGGLE_USERNAME=myuser \
        python3 client/trigger_kaggle_server.py \
        --model Qwen/Qwen2.5-Coder-32B-Instruct-AWQ --ctx 8192 --minutes 120

    # Check status / quota / output
    python3 client/trigger_kaggle_server.py --status
    python3 client/trigger_kaggle_server.py --quota
    python3 client/trigger_kaggle_server.py --output ./kaggle_out
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NOTEBOOK = REPO_ROOT / "notebook" / "Kilo_Kaggle_Server.ipynb"
DEFAULT_SLUG = "kilo-kaggle-server"
DEFAULT_TITLE = "Kilo Kaggle Server"
DEFAULT_MACHINE_SHAPE = "NvidiaTeslaT4"  # Maps to Kaggle UI "GPU T4 x2"


def resolve_kaggle_token() -> str:
    """Return Kaggle token from KAGGLE_TOKEN or KAGGLE_API_TOKEN."""
    return (
        os.environ.get("KAGGLE_TOKEN")
        or os.environ.get("KAGGLE_API_TOKEN")
        or ""
    ).strip()


def build_cli_env(token: str | None = None) -> dict[str, str]:
    """Build subprocess environment with KAGGLE_API_TOKEN mapped from KAGGLE_TOKEN."""
    env = os.environ.copy()
    tok = (token if token is not None else resolve_kaggle_token()).strip()
    if tok:
        env["KAGGLE_API_TOKEN"] = tok
    return env


def ensure_kaggle_cli() -> str:
    """Locate the ``kaggle`` executable or exit with an install hint."""
    exe = shutil.which("kaggle")
    if not exe:
        raise SystemExit(
            "Error: 'kaggle' CLI not found.\n"
            "Install it with: python3 -m pip install -U kaggle"
        )
    return exe


def resolve_kernel_id(username: str | None, slug: str) -> str:
    """Build ``<username>/<slug>`` from explicit flag or environment."""
    if "/" in slug:
        return slug.strip()
    user = (username or os.environ.get("KAGGLE_USERNAME") or "").strip()
    if not user:
        raise SystemExit(
            "Error: Kaggle username required.\n"
            "Set KAGGLE_USERNAME=<your_kaggle_username> or pass --slug <username>/<slug>."
        )
    return f"{user}/{slug.strip()}"


def patch_notebook_overrides(
    nb: dict[str, Any],
    *,
    model: str | None = None,
    fallback_model: str | None = None,
    ctx_len: int | None = None,
    thinking: bool | None = None,
    minutes: int | None = None,
    branch: str | None = None,
    tunnel_priority: str | None = None,
) -> dict[str, Any]:
    """Return a copy of the notebook dict with optional Step 0 / Step 1 overrides applied."""
    patched = json.loads(json.dumps(nb))

    def _replace_assign(src: str, var: str, py_literal: str) -> str:
        pattern = re.compile(rf"^({re.escape(var)}\s*=\s*).*$", re.MULTILINE)
        if pattern.search(src):
            return pattern.sub(rf"\g<1>{py_literal}", src, count=1)
        return src

    for cell in patched.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        cid = cell.get("id", "")
        src = "".join(cell.get("source", []))
        changed = False

        if cid == "kg-step0-code" and branch is not None:
            src = _replace_assign(src, "REPO_BRANCH", json.dumps(branch))
            changed = True

        if cid == "kg-step1-code":
            if model is not None:
                src = _replace_assign(src, "PRIMARY_MODEL", json.dumps(model))
                changed = True
            if fallback_model is not None:
                src = _replace_assign(src, "FALLBACK_MODEL", json.dumps(fallback_model))
                changed = True
            if ctx_len is not None:
                src = _replace_assign(src, "MAX_MODEL_LEN", str(int(ctx_len)))
                changed = True
            if thinking is not None:
                src = _replace_assign(src, "ENABLE_THINKING", "True" if thinking else "False")
                changed = True
            if minutes is not None:
                src = _replace_assign(src, "KEEP_TUNNEL_ON_MIN", str(int(minutes)))
                changed = True
            if tunnel_priority is not None:
                src = _replace_assign(src, "TUNNEL_PRIORITY", json.dumps(tunnel_priority))
                changed = True

        if changed:
            cell["source"] = src.splitlines(keepends=True)

    return patched


def build_metadata(
    kernel_id: str,
    title: str,
    code_filename: str,
    *,
    is_private: bool = True,
    machine_shape: str = DEFAULT_MACHINE_SHAPE,
) -> dict[str, Any]:
    """Create Kaggle ``kernel-metadata.json`` payload configured for GPU T4 x2 + Internet."""
    return {
        "id": kernel_id,
        "title": title,
        "code_file": code_filename,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": bool(is_private),
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "machine_shape": machine_shape,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }


def run_cmd(cmd: list[str], env: dict[str, str], check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, env=env, text=True, capture_output=True, check=check)


def poll_status(kaggle_exe: str, kernel_id: str, env: dict[str, str], interval_sec: int = 20) -> int:
    print(f"[kaggle] Polling status for {kernel_id} every {interval_sec}s (Ctrl+C to stop)...", flush=True)
    while True:
        res = run_cmd([kaggle_exe, "kernels", "status", kernel_id], env=env, check=False)
        line = (res.stdout or res.stderr or "").strip()
        ts = time.strftime("%H:%M:%S")
        print(f"[{ts}] {line}", flush=True)
        low = line.lower()
        if "complete" in low:
            return 0
        if any(tok in low for tok in ("error", "cancel", "fail")):
            return 1
        time.sleep(max(5, interval_sec))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Push and trigger Kilo_Kaggle_Server.ipynb on Kaggle GPU T4 x2."
    )
    p.add_argument("--notebook", type=Path, default=DEFAULT_NOTEBOOK, help="Path to notebook (.ipynb).")
    p.add_argument("--username", default=None, help="Kaggle username (or set KAGGLE_USERNAME).")
    p.add_argument("--slug", default=DEFAULT_SLUG, help="Kernel slug or <username>/<slug>.")
    p.add_argument("--title", default=DEFAULT_TITLE, help="Notebook title shown on Kaggle.")
    p.add_argument("--public", action="store_true", help="Publish kernel publicly (default: private).")
    p.add_argument("--machine-shape", default=DEFAULT_MACHINE_SHAPE, help="Kaggle accelerator shape (default: NvidiaTeslaT4 = T4 x2).")
    p.add_argument("--timeout-sec", type=int, default=None, help="Optional Kaggle CLI -t max run timeout in seconds.")

    # Notebook runtime overrides
    p.add_argument("--model", default=None, help="Override PRIMARY_MODEL in Step 1.")
    p.add_argument("--fallback-model", default=None, help="Override FALLBACK_MODEL in Step 1.")
    p.add_argument("--ctx", type=int, default=None, help="Override MAX_MODEL_LEN in Step 1.")
    p.add_argument("--branch", default=None, help="Override REPO_BRANCH in Step 0.")
    p.add_argument("--minutes", type=int, default=None, help="Override KEEP_TUNNEL_ON_MIN in Step 1.")
    p.add_argument("--tunnel-priority", default=None, help="Override TUNNEL_PRIORITY (e.g. ngrok,zrok,cloudflare).")
    think_group = p.add_mutually_exclusive_group()
    think_group.add_argument("--think", dest="thinking", action="store_true", default=None, help="Set ENABLE_THINKING=True.")
    think_group.add_argument("--no-think", dest="thinking", action="store_false", default=None, help="Set ENABLE_THINKING=False.")

    # Actions
    p.add_argument("--status", action="store_true", help="Check status of the kernel instead of pushing.")
    p.add_argument("--quota", action="store_true", help="Show remaining Kaggle GPU/TPU weekly quota.")
    p.add_argument("--output", type=Path, default=None, help="Download kernel output/logs to this directory.")
    p.add_argument("--wait", action="store_true", help="Poll kernel status after pushing until it finishes.")
    p.add_argument("--poll-interval", type=int, default=20, help="Seconds between status checks when --wait is used.")
    p.add_argument("--dry-run", action="store_true", help="Generate and print metadata without calling Kaggle API.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    token = resolve_kaggle_token()
    env = build_cli_env(token)

    if args.quota:
        kaggle_exe = ensure_kaggle_cli()
        res = run_cmd([kaggle_exe, "quota"], env=env, check=False)
        print(res.stdout, end="")
        if res.stderr:
            print(res.stderr, end="", file=sys.stderr)
        return res.returncode

    kernel_id = resolve_kernel_id(args.username, args.slug)

    if args.status:
        kaggle_exe = ensure_kaggle_cli()
        res = run_cmd([kaggle_exe, "kernels", "status", kernel_id], env=env, check=False)
        print(res.stdout, end="")
        if res.stderr:
            print(res.stderr, end="", file=sys.stderr)
        return res.returncode

    if args.output is not None:
        kaggle_exe = ensure_kaggle_cli()
        args.output.mkdir(parents=True, exist_ok=True)
        res = run_cmd([kaggle_exe, "kernels", "output", kernel_id, "-p", str(args.output)], env=env, check=False)
        print(res.stdout, end="")
        if res.stderr:
            print(res.stderr, end="", file=sys.stderr)
        return res.returncode

    nb_path = args.notebook.resolve()
    if not nb_path.is_file():
        raise SystemExit(f"Error: notebook not found: {nb_path}")

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    nb_patched = patch_notebook_overrides(
        nb,
        model=args.model,
        fallback_model=args.fallback_model,
        ctx_len=args.ctx,
        thinking=args.thinking,
        minutes=args.minutes,
        branch=args.branch,
        tunnel_priority=args.tunnel_priority,
    )
    metadata = build_metadata(
        kernel_id=kernel_id,
        title=args.title,
        code_filename=nb_path.name,
        is_private=not args.public,
        machine_shape=args.machine_shape,
    )

    if args.dry_run:
        print("[dry-run] Kernel ID:", kernel_id)
        print("[dry-run] Notebook :", nb_path)
        print("[dry-run] Token set:", "YES" if bool(token) else "NO (set KAGGLE_TOKEN)")
        print("[dry-run] kernel-metadata.json:")
        print(json.dumps(metadata, indent=2))
        if any(v is not None for v in (args.model, args.fallback_model, args.ctx, args.thinking, args.minutes, args.branch, args.tunnel_priority)):
            print("[dry-run] Overrides applied cleanly.")
        return 0

    if not token:
        raise SystemExit(
            "Error: KAGGLE_TOKEN is required.\n"
            "Run ./client/run_kaggle_server.sh to paste it privately in the terminal, "
            "or export KAGGLE_TOKEN=\"KGAT_...\" first."
        )

    kaggle_exe = ensure_kaggle_cli()
    with tempfile.TemporaryDirectory(prefix="kilo_kaggle_push_") as td:
        stage = Path(td)
        (stage / nb_path.name).write_text(json.dumps(nb_patched, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (stage / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

        cmd = [kaggle_exe, "kernels", "push", "-p", str(stage)]
        if args.timeout_sec is not None:
            cmd.extend(["-t", str(int(args.timeout_sec))])
        elif args.minutes is not None:
            cmd.extend(["-t", str(int(args.minutes) * 60 + 600)])

        print(f"[kaggle] Pushing {nb_path.name} -> {kernel_id} ({args.machine_shape})...", flush=True)
        res = run_cmd(cmd, env=env, check=False)
        if res.stdout:
            print(res.stdout, end="")
        if res.stderr:
            print(res.stderr, end="", file=sys.stderr)
        if res.returncode != 0:
            return res.returncode

    print(f"[kaggle] Notebook URL: https://www.kaggle.com/code/{kernel_id}")
    if args.wait:
        return poll_status(kaggle_exe, kernel_id, env=env, interval_sec=args.poll_interval)
    print(f"[kaggle] Check status: python3 client/trigger_kaggle_server.py --slug {kernel_id} --status")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
