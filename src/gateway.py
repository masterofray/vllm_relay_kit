from __future__ import annotations

import hmac
import os
from contextlib import asynccontextmanager
from typing import Iterable

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask

APP_NAME = "kilo-auth-gateway"
UPSTREAM_BASE_URL = os.getenv("KILO_UPSTREAM_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
API_TOKEN = os.getenv("KILO_SERVER_API_KEY", "")
MAX_BODY_BYTES = int(os.getenv("KILO_MAX_BODY_BYTES", str(16 * 1024 * 1024)))
UPSTREAM_TIMEOUT = float(os.getenv("KILO_UPSTREAM_TIMEOUT", "600"))

# Only the API routes needed by Kilo are made public. The underlying vLLM port
# stays loopback-only and cannot be reached through the tunnel.
ALLOWED_ROUTES = {
    ("GET", "/v1/models"),
    ("POST", "/v1/chat/completions"),
    ("POST", "/v1/completions"),
    ("POST", "/v1/responses"),
}
HOP_BY_HOP_HEADERS = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "host",
}

client = httpx.AsyncClient(
    timeout=httpx.Timeout(UPSTREAM_TIMEOUT, connect=15.0),
    follow_redirects=False,
    trust_env=False,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        yield
    finally:
        await client.aclose()


app = FastAPI(
    title=APP_NAME,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    lifespan=lifespan,
)


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    # Intentionally minimal and unauthenticated for tunnel health checks.
    return {"status": "ok", "service": APP_NAME}


def _authorized(request: Request) -> bool:
    if not API_TOKEN:
        return False
    supplied = request.headers.get("authorization", "")
    scheme, separator, credential = supplied.partition(" ")
    return bool(
        separator
        and scheme.lower() == "bearer"
        and credential
        and hmac.compare_digest(credential.encode("utf-8"), API_TOKEN.encode("utf-8"))
    )


def _forward_headers(headers: Iterable[tuple[str, str]]) -> dict[str, str]:
    result: dict[str, str] = {}
    for key, value in headers:
        if key.lower() in HOP_BY_HOP_HEADERS or key.lower() == "authorization":
            continue
        result[key] = value
    return result


@app.api_route("/v1/{api_path:path}", methods=["GET", "POST"])
async def openai_proxy(api_path: str, request: Request):
    path = f"/v1/{api_path}"
    if (request.method.upper(), path) not in ALLOWED_ROUTES:
        raise HTTPException(status_code=404, detail="Endpoint is not enabled by this gateway.")
    if not _authorized(request):
        raise HTTPException(status_code=401, detail="Missing or invalid bearer token.", headers={"WWW-Authenticate": "Bearer"})

    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > MAX_BODY_BYTES:
                raise HTTPException(status_code=413, detail="Request body is too large.")
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid Content-Length header.")

    body = await request.body() if request.method != "GET" else b""
    if len(body) > MAX_BODY_BYTES:
        raise HTTPException(status_code=413, detail="Request body is too large.")

    target_url = f"{UPSTREAM_BASE_URL}{path}"
    if request.url.query:
        target_url += f"?{request.url.query}"

    outgoing = client.build_request(
        method=request.method,
        url=target_url,
        headers=_forward_headers(request.headers.items()),
        content=body if request.method != "GET" else None,
    )
    try:
        upstream = await client.send(outgoing, stream=True)
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Inference upstream is unavailable ({type(exc).__name__}).") from exc

    response_headers = {
        key: value
        for key, value in upstream.headers.items()
        if key.lower() not in HOP_BY_HOP_HEADERS
    }
    return StreamingResponse(
        upstream.aiter_raw(),
        status_code=upstream.status_code,
        headers=response_headers,
        background=BackgroundTask(upstream.aclose),
    )


if __name__ == "__main__":
    import uvicorn

    if len(API_TOKEN) < 24:
        raise SystemExit("KILO_SERVER_API_KEY must contain at least 24 characters.")
    uvicorn.run(
        "kilo_server.gateway:app",
        host=os.getenv("KILO_GATEWAY_HOST", "127.0.0.1"),
        port=int(os.getenv("KILO_GATEWAY_PORT", "8765")),
        log_level=os.getenv("KILO_LOG_LEVEL", "info"),
        access_log=False,
    )
