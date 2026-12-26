from __future__ import annotations

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from kilo_server import gateway


upstream_app = FastAPI()


@upstream_app.get("/v1/models")
async def list_models():
    return {"object": "list", "data": [{"id": "test-model", "object": "model"}]}


@upstream_app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    payload = await request.json()
    if payload.get("stream"):
        async def events():
            yield b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
            yield b"data: [DONE]\n\n"
        return StreamingResponse(events(), media_type="text/event-stream")
    return {
        "id": "test-completion",
        "object": "chat.completion",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
    }


def setup_gateway(monkeypatch):
    monkeypatch.setattr(gateway, "API_TOKEN", "test-secret-token-that-is-long-enough")
    monkeypatch.setattr(gateway, "UPSTREAM_BASE_URL", "http://in-process-upstream")
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=upstream_app),
        base_url="http://in-process-upstream",
        timeout=httpx.Timeout(10.0),
    )
    monkeypatch.setattr(gateway, "client", client)
    return TestClient(gateway.app)


def test_health_is_minimal_and_public(monkeypatch):
    client = setup_gateway(monkeypatch)
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "kilo-auth-gateway"}
    client.close()


def test_inference_route_requires_bearer_token(monkeypatch):
    client = setup_gateway(monkeypatch)
    response = client.get("/v1/models")
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    client.close()


def test_unknown_route_is_not_exposed(monkeypatch):
    client = setup_gateway(monkeypatch)
    response = client.get(
        "/v1/metrics",
        headers={"Authorization": "Bearer test-secret-token-that-is-long-enough"},
    )
    assert response.status_code == 404
    client.close()


def test_authenticated_models_request_is_proxied(monkeypatch):
    client = setup_gateway(monkeypatch)
    response = client.get(
        "/v1/models",
        headers={"Authorization": "Bearer test-secret-token-that-is-long-enough"},
    )
    assert response.status_code == 200
    assert response.json()["data"][0]["id"] == "test-model"
    client.close()


def test_streaming_chat_completion_is_forwarded(monkeypatch):
    client = setup_gateway(monkeypatch)
    response = client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer test-secret-token-that-is-long-enough"},
        json={"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "stream": True},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "data: [DONE]" in response.text
    client.close()
