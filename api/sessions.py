"""One session per visitor: their GPU server, its state and their last activity, in memory only.

The visitor's Modal token is used once, inside the launch thread, to create a Modal client.
No session keeps the token.
"""

import logging
import secrets
import threading
import time
from dataclasses import dataclass, field

from api import settings
from inference.launcher import GpuServer, launch, make_client, stop, wait_until_ready

log = logging.getLogger(__name__)
ACTIVE = ("starting", "ready")
FORGET_AFTER_S = 3600          # drop a stopped or failed session from memory after an hour


@dataclass
class Session:
    id: str = field(repr=False)
    gpu: str
    state: str = "starting"    # starting -> ready -> stopped; or failed
    message: str = "Starting a GPU in your Modal account (a few minutes)"
    server: GpuServer | None = field(default=None, repr=False)
    last_active: float = field(default_factory=time.monotonic)

    def status(self) -> dict:
        status = {"state": self.state, "message": self.message, "gpu": self.gpu}
        if self.state == "ready":
            idle = time.monotonic() - self.last_active
            status["idle_seconds_left"] = max(0, round(settings.IDLE_TIMEOUT_S - idle))
        return status


class SessionStore:
    """All sessions of this server process. `stop`, `reap` and `stop_all` call Modal and block,
    so the API calls them from a worker thread."""

    def __init__(self):
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def get(self, session_id: str | None) -> Session | None:
        return self._sessions.get(session_id or "")

    def start(self, token_id: str, token_secret: str, gpu: str) -> Session:
        """Create a session and start its GPU in a background thread; returns at once."""
        with self._lock:
            if sum(s.state in ACTIVE for s in self._sessions.values()) >= settings.MAX_SESSIONS:
                raise RuntimeError("Too many GPUs are running on this site right now. Please try again later.")
            session = Session(id=secrets.token_urlsafe(32), gpu=gpu)
            self._sessions[session.id] = session
        threading.Thread(target=self._launch, args=(session, token_id, token_secret), daemon=True).start()
        return session

    def _launch(self, session: Session, token_id: str, token_secret: str) -> None:
        started = time.monotonic()
        try:
            session.server = launch(make_client(token_id, token_secret), gpu=session.gpu,
                                    max_lifetime_s=settings.MAX_LIFETIME_S)
            if session.state != "starting":               # the visitor pressed Stop while it was starting
                stop(session.server)
                return
            session.message = "Loading the model on the GPU"
            wait_until_ready(session.server)
            session.state, session.message, session.last_active = "ready", "Ready", time.monotonic()
            log.info("%s GPU ready after %.0f s", session.gpu, time.monotonic() - started)
        except Exception as exc:
            log.warning("%s GPU failed to start after %.0f s: %s", session.gpu, time.monotonic() - started, exc)
            if session.state == "starting":
                session.state, session.message = "failed", f"Could not start the GPU: {exc}"
                session.last_active = time.monotonic()
            if session.server is not None:
                stop(session.server)

    def touch(self, session: Session) -> None:
        session.last_active = time.monotonic()

    def stop(self, session: Session, message: str = "Stopped", wait: bool = True) -> None:
        if session.state not in ACTIVE:
            return
        session.state, session.message, session.last_active = "stopped", message, time.monotonic()
        if session.server is not None:               # None while still launching: _launch stops it
            stop(session.server, wait=wait)

    def reap(self) -> None:
        """Stop idle GPUs, and forget sessions that ended long ago."""
        now = time.monotonic()
        for session in list(self._sessions.values()):
            if session.state == "ready" and now - session.last_active > settings.IDLE_TIMEOUT_S:
                idle = settings.IDLE_TIMEOUT_S
                after = f"{idle / 60:g} min" if idle >= 60 else f"{idle} s"
                self.stop(session, f"Stopped after {after} without activity")
            elif session.state not in ACTIVE and now - session.last_active > FORGET_AFTER_S:
                with self._lock:
                    self._sessions.pop(session.id, None)

    def stop_all(self) -> None:
        """On shutdown: only send each stop request, without waiting, because the host gives
        the server only seconds before killing it. Modal's lifetime limit is the backstop."""
        active = [s for s in self._sessions.values() if s.state in ACTIVE]
        log.info("Shutting down: stopping %d GPU(s)", len(active))
        for session in active:
            self.stop(session, "Stopped because the site restarted", wait=False)
