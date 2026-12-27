#!/usr/bin/env python3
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

"""Headless async runner for vllm_relay v0.4.0 via Google Colab CLI.

Run this script on a remote Colab GPU runtime using:
    colab new -s vllm-relay --gpu T4
    colab exec -s vllm-relay -f start_colab_server.py

Once vLLM, the auth gateway, and the tunnel are ready, this script prints a
structured readiness block that ``local_relay_client.sh --boot-colab`` parses
automatically:

    ===VLLM_RELAY_READY===
    TUNNEL_PROVIDER=<provider>
    TUNNEL_URL=<url>
    API_KEY=<token>
    MODEL_ID=<model_id>
    ===END_VLLM_RELAY_READY===
"""

import asyncio
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _bootstrap_repo() -> Path:
    """Clone or update vllm_relay_kit and add its src directory to sys.path."""
    repo_url = os.environ.get(
        "VLLM_RELAY_REPO_URL",
        "https://github.com/masterofray/vllm_relay_kit.git",
    )
    branch = os.environ.get("VLLM_RELAY_BRANCH", "dev")
    repo_dir = Path(os.environ.get("VLLM_RELAY_DIR", "/content/vllm_relay_kit"))
    src_dir = repo_dir / "src"

    if not src_dir.is_dir():
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        print(f"[bootstrap] Cloning {repo_url} (branch={branch}) -> {repo_dir}", flush=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "-b", branch, repo_url, str(repo_dir)],
            check=True,
        )
    else:
        print(f"[bootstrap] Using existing repo at {repo_dir}", flush=True)

    src_str = str(src_dir.resolve())
    if src_str not in sys.path:
        sys.path.insert(0, src_str)
    return repo_dir


async def run_server() -> None:
    """Bootstrap vllm_relay v0.4.0, launch all services, and keep alive."""
    _bootstrap_repo()

    from vllm_relay import (
        GatewayProcessManager,
        HardwareDetector,
        PlatformDetector,
        ServerConfig,
        ServiceWatchdog,
        TokenService,
        TunnelManager,
        VLLMPackageInstaller,
        VLLMProcessRunner,
        setup_logger,
    )

    work_dir = Path(os.environ.get("VLLM_RELAY_WORK_DIR", "/content/kilo_ai_server"))
    log_dir = work_dir / "logs"
    bin_dir = work_dir / "bin"
    log_dir.mkdir(parents=True, exist_ok=True)
    bin_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(log_path=log_dir / "runner.log")
    platform_info = PlatformDetector.detect()
    gpus = HardwareDetector.detect()

    tunnel_order_raw = os.environ.get("TUNNEL_ORDER", "cloudflare,ngrok,zrok")
    tunnel_order = tuple(x.strip() for x in tunnel_order_raw.split(",") if x.strip())

    cfg = ServerConfig(
        primary_model=os.environ.get(
            "KILO_MODEL_ID", "Qwen/Qwen2.5-Coder-7B-Instruct-AWQ"
        ),
        default_ctx_len=int(os.environ.get("KILO_CONTEXT_LENGTH", "8192")),
        tunnel_order=tunnel_order or ("cloudflare", "ngrok", "zrok"),
        keep_tunnel_on_min=int(os.environ.get("KEEP_TUNNEL_ON_MIN", "70")),
        hard_kill_on_timeout=_env_bool("HARD_KILL_ON_TIMEOUT", True),
        platform=platform_info,
        gpus=gpus,
    )

    is_kaggle = bool(platform_info.get("is_kaggle", False))
    installer = VLLMPackageInstaller(logger=logger, is_kaggle=is_kaggle)
    logger.info("Ensuring vLLM stack is installed...")
    await installer.aensure_full_stack()

    # Resolve Bearer API key (honors pre-set env key if >= 24 chars)
    preset_key = (
        os.environ.get("KILO_API_KEY")
        or os.environ.get("GATEWAY_API_KEY")
        or ""
    ).strip()
    if len(preset_key) >= 24:
        token = preset_key
        token_source = "environment"
    else:
        token_service = TokenService(
            length=cfg.api_key_length,
            auto_generate=cfg.auto_generate_api_key,
            token_file=work_dir / "gateway_token.txt",
            logger=logger,
        )
        token, token_source = await token_service.aresolve()
    logger.info("API token ready (source=%s, len=%d).", token_source, len(token))

    # Launch vLLM inference server
    vllm_runner = VLLMProcessRunner(
        cfg=cfg,
        log_path=log_dir / "vllm.log",
        logger=logger,
    )
    vllm_proc, active_model, _model_spec = await vllm_runner.alaunch_best_model()
    state = {"vllm_proc": vllm_proc, "gateway_proc": None, "tunnel_url": ""}

    # Launch authenticated Gateway subprocess
    gateway_mgr = GatewayProcessManager(
        gateway_port=cfg.gateway_port,
        token=token,
        log_path=log_dir / "kilo_ai_gateway.log",
        logger=logger,
    )
    gateway_proc = await gateway_mgr.astart_subprocess(
        env_overrides={"VLLM_MODEL_NAME": active_model}
    )
    state["gateway_proc"] = gateway_proc

    # Open public tunnel with provider fallback (cloudflare -> ngrok -> zrok)
    tunnel_mgr = TunnelManager(
        target_port=cfg.gateway_port,
        order=cfg.tunnel_order,
        bin_dir=bin_dir,
        log_dir=log_dir,
        logger=logger,
    )
    provider_name, tunnel_url = await tunnel_mgr.astart()
    state["tunnel_url"] = tunnel_url

    # Emit machine-parseable readiness block for local_relay_client.sh --boot-colab
    print("\n===VLLM_RELAY_READY===", flush=True)
    print(f"TUNNEL_PROVIDER={provider_name}", flush=True)
    print(f"TUNNEL_URL={tunnel_url}", flush=True)
    print(f"API_KEY={token}", flush=True)
    print(f"MODEL_ID={active_model}", flush=True)
    print("===END_VLLM_RELAY_READY===\n", flush=True)

    # Start async watchdog in background
    async def _restart_vllm() -> None:
        proc, _, _ = await vllm_runner.alaunch_best_model()
        state["vllm_proc"] = proc

    async def _restart_gateway() -> None:
        state["gateway_proc"] = await gateway_mgr.astart_subprocess(
            env_overrides={"VLLM_MODEL_NAME": active_model}
        )

    async def _restart_tunnel() -> None:
        _, new_url = await tunnel_mgr.astart()
        state["tunnel_url"] = new_url
        logger.info("Tunnel restarted -> %s", new_url)

    watchdog = ServiceWatchdog(
        logger=logger,
        check_interval_sec=20.0,
        max_restarts_per_service=3,
        get_vllm_proc=lambda: state["vllm_proc"],
        restart_vllm=_restart_vllm,
        get_gateway_proc=lambda: state["gateway_proc"],
        restart_gateway=_restart_gateway,
        is_tunnel_alive=lambda: bool(state["tunnel_url"]),
        restart_tunnel=_restart_tunnel,
    )
    watchdog_task = asyncio.create_task(watchdog.arun())

    # Keep alive until timeout or interrupt
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    deadline = time.time() + max(1, cfg.keep_tunnel_on_min) * 60
    timed_out = False
    try:
        while not stop_event.is_set():
            remaining = deadline - time.time()
            if remaining <= 0:
                timed_out = True
                logger.info(
                    "Keep-alive timer expired (%d min). Shutting down.",
                    cfg.keep_tunnel_on_min,
                )
                break
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=min(30.0, remaining))
            except asyncio.TimeoutError:
                continue
    finally:
        watchdog_task.cancel()
        for key in ("gateway_proc", "vllm_proc"):
            proc = state.get(key)
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
        if timed_out and cfg.hard_kill_on_timeout:
            logger.info("Hard-killing runtime process per HARD_KILL_ON_TIMEOUT=1.")
            os.kill(os.getpid(), signal.SIGKILL)


def main() -> None:
    """Entrypoint for running the async vllm_relay server."""
    asyncio.run(run_server())


if __name__ == "__main__":
    main()