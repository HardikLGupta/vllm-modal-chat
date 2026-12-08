"""The API routes, with FastAPI's test client and a fake Modal."""

import json

import pytest
from fastapi.testclient import TestClient

from api import main, settings
from api.sessions import SessionStore
from tests.conftest import TOKEN_ID, TOKEN_SECRET, wait_until
from tests.test_chat import FakeLLM, text, usage

START = {"token_id": TOKEN_ID, "token_secret": TOKEN_SECRET, "gpu": "T4"}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "store", SessionStore())       # a fresh store for every test
    with TestClient(main.app) as test_client:
        yield test_client


def test_health_and_no_session_yet(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.head("/healthz").status_code == 200           # uptime checkers use HEAD
    assert client.get("/api/session").json()["state"] == "none"
    assert client.post("/api/chat", json={"messages": [{"role": "user", "content": "hi"}]}).status_code == 409


def test_validation_errors_never_echo_the_token(client):
    response = client.post("/api/session", json={**START, "gpu": "H100"})
    assert response.status_code == 422
    assert TOKEN_ID not in response.text and TOKEN_SECRET not in response.text


def test_session_cookie_is_private(client, fake_modal):
    cookie = client.post("/api/session", json=START).headers["set-cookie"].lower()
    assert "httponly" in cookie and "secure" in cookie and "samesite=strict" in cookie
    assert TOKEN_ID not in cookie


def test_start_status_and_stop(client, fake_modal, monkeypatch):
    monkeypatch.setattr(settings, "COOKIE_SECURE", False)    # the test client talks plain http
    assert client.post("/api/session", json=START).status_code == 202
    assert client.get("/api/session").json()["state"] in ("starting", "ready")
    assert client.delete("/api/session").json()["state"] == "stopped"


def test_chat_streams_events_without_buffering(client, fake_modal, monkeypatch):
    monkeypatch.setattr(settings, "COOKIE_SECURE", False)
    monkeypatch.setattr(main, "AsyncOpenAI", lambda **options: FakeLLM([text("Hello"), usage(1)]))
    client.post("/api/session", json=START)
    wait_until(lambda: client.get("/api/session").json()["state"] == "ready")
    with client.stream("POST", "/api/chat", json={"messages": [{"role": "user", "content": "hi"}]}) as response:
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers["x-accel-buffering"] == "no" and response.headers["cache-control"] == "no-cache"
        events = [json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: ")]
    assert [e["type"] for e in events] == ["text", "metrics", "done"]
