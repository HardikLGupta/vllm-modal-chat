"""Sessions: isolation, the idle stop, stopping during startup, and that no session keeps the token."""

import threading
import time
from types import SimpleNamespace as NS

import pytest

from api import sessions, settings
from api.sessions import SessionStore
from tests.conftest import TOKEN_ID, TOKEN_SECRET


def wait_until(condition) -> None:
    deadline = time.monotonic() + 5
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert condition()


def test_each_visitor_gets_an_isolated_session(fake_modal):
    store = SessionStore()
    a, b = store.start(TOKEN_ID, TOKEN_SECRET, "T4"), store.start(TOKEN_ID, TOKEN_SECRET, "L4")
    wait_until(lambda: a.state == b.state == "ready")
    assert a.id != b.id and a.server is not b.server
    assert store.get(a.id) is a and store.get("a-guess") is None and store.get(None) is None


def test_no_session_keeps_the_token(fake_modal):
    session = SessionStore().start(TOKEN_ID, TOKEN_SECRET, "T4")
    wait_until(lambda: session.state == "ready")
    assert TOKEN_ID not in repr(vars(session)) and TOKEN_SECRET not in repr(vars(session))


def test_idle_gpus_are_stopped(fake_modal, monkeypatch):
    store = SessionStore()
    session = store.start(TOKEN_ID, TOKEN_SECRET, "T4")
    wait_until(lambda: session.state == "ready")
    store.reap()
    assert session.state == "ready"                      # not idle yet
    monkeypatch.setattr(settings, "IDLE_TIMEOUT_S", 0)
    session.last_active -= 1
    store.reap()
    assert session.state == "stopped" and fake_modal == [session.server]


def test_stop_during_startup_still_stops_the_gpu(fake_modal, monkeypatch):
    gpu_assigned = threading.Event()
    monkeypatch.setattr(sessions, "launch",
                        lambda client, gpu, max_lifetime_s: gpu_assigned.wait() and NS(url="x", api_key="k"))
    store = SessionStore()
    session = store.start(TOKEN_ID, TOKEN_SECRET, "T4")
    store.stop(session)                                  # pressed while the GPU is still being requested
    gpu_assigned.set()
    wait_until(lambda: len(fake_modal) == 1)
    assert session.state == "stopped"


def test_failed_start_is_reported(fake_modal, monkeypatch):
    def no_gpu(client, gpu, max_lifetime_s):
        raise RuntimeError("no T4 available")
    monkeypatch.setattr(sessions, "launch", no_gpu)
    session = SessionStore().start(TOKEN_ID, TOKEN_SECRET, "T4")
    wait_until(lambda: session.state == "failed")
    assert "no T4 available" in session.message


def test_session_limit(fake_modal, monkeypatch):
    monkeypatch.setattr(settings, "MAX_SESSIONS", 1)
    store = SessionStore()
    store.start(TOKEN_ID, TOKEN_SECRET, "T4")
    with pytest.raises(RuntimeError):
        store.start(TOKEN_ID, TOKEN_SECRET, "T4")
