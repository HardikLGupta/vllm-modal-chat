"""Shared test fixtures: a fake Modal, so session and API tests need no account or GPU."""

import time
from types import SimpleNamespace as NS

import pytest

from api import sessions

TOKEN_ID, TOKEN_SECRET = "ak-testtokenid12345", "as-testtokensecret67890"


def wait_until(condition) -> None:
    """Wait up to 5 s for something a background thread does."""
    deadline = time.monotonic() + 5
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert condition()


@pytest.fixture
def fake_modal(monkeypatch) -> list:
    """Replace the launcher with fakes. Returns the list of servers that were stopped."""
    stopped = []
    monkeypatch.setattr(sessions, "make_client", lambda token_id, token_secret: NS())
    monkeypatch.setattr(sessions, "launch", lambda client, gpu, max_lifetime_s: NS(url="https://fake", api_key="k"))
    monkeypatch.setattr(sessions, "wait_until_ready", lambda server: None)
    monkeypatch.setattr(sessions, "stop", lambda server, wait=True: stopped.append(server))
    return stopped
