"""Start and stop the vLLM GPU sandbox in the token owner's Modal account.

The Modal token is turned into a `modal.Client` by `make_client` and kept only in memory.
"""

import logging
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import httpx
import modal

from inference.config import APP_NAME, CACHE_DIR, PORT, VOLUME_NAME
from inference.image import build_image

log = logging.getLogger(__name__)


class LaunchError(RuntimeError):
    """The vLLM server could not be started."""


class LogTail:
    """Collects the sandbox's log in a background thread, so a failed start can show why."""

    def __init__(self, stream, secret: str):
        self._chunks: deque[str] = deque(maxlen=2000)
        self._secret = secret
        self.thread = threading.Thread(target=self._read, args=(stream,), daemon=True)
        self.thread.start()

    def _read(self, stream) -> None:
        try:
            for chunk in stream:
                self._chunks.append(chunk.replace(self._secret, "[redacted]"))  # the key should never appear
        except Exception as exc:            # the stream breaks when the sandbox stops
            self._chunks.append(f"\n(log stream closed: {type(exc).__name__})")

    def text(self) -> str:
        return "".join(self._chunks)

    def tail(self, lines: int = 40) -> str:
        return "\n".join(self.text().splitlines()[-lines:])


@dataclass
class GpuServer:
    sandbox: modal.Sandbox
    url: str                                # HTTPS address of the tunnel to vLLM
    api_key: str = field(repr=False)        # never shown when the object is printed
    log: LogTail = field(repr=False)


def make_client(token_id: str, token_secret: str) -> modal.Client:
    return modal.Client.from_credentials(token_id, token_secret)


def launch(client: modal.Client, gpu: str = "T4", max_lifetime_s: int = 3600) -> GpuServer:
    """Start the GPU sandbox and return once its tunnel is open. vLLM is still loading then:
    call `wait_until_ready` next. Modal itself stops the sandbox after `max_lifetime_s`,
    so the GPU stops even if our process dies."""
    app = modal.App.lookup(APP_NAME, create_if_missing=True, client=client)
    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, client=client)

    log.info("building the image (cached after the first time)")
    image = build_image().build(app)

    log.info("starting a %s sandbox", gpu)
    api_key = secrets.token_urlsafe(32)
    sandbox = modal.Sandbox.create(
        "python", "-m", "inference.bootstrap",
        app=app,
        image=image,
        gpu=gpu,
        timeout=max_lifetime_s,
        volumes={CACHE_DIR: volume},
        encrypted_ports=[PORT],
        secrets=[modal.Secret.from_dict({"VLLM_API_KEY": api_key})],
        client=client,
    )
    server_log = LogTail(sandbox.stdout, secret=api_key)
    try:
        url = sandbox.tunnels(timeout=600)[PORT].url   # waits for a GPU to be assigned
    except Exception:
        sandbox.terminate()
        raise
    return GpuServer(sandbox=sandbox, url=url, api_key=api_key, log=server_log)


def wait_until_ready(server: GpuServer, timeout_s: float = 1200) -> None:
    """Poll vLLM's /health until it answers; raise LaunchError with the end of its log if it never does."""
    log.info("waiting for vLLM to load")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if (code := server.sandbox.poll()) is not None:
            raise LaunchError(f"vLLM stopped with exit code {code}. End of its log:\n{server.log.tail()}")
        try:
            if httpx.get(f"{server.url}/health", timeout=10).status_code == 200:
                return
        except httpx.HTTPError:
            pass                                       # not listening yet
        time.sleep(3)
    raise LaunchError(f"vLLM not ready after {timeout_s:.0f} s. End of its log:\n{server.log.tail()}")


def stop(server: GpuServer, wait: bool = True) -> None:
    """Stop the GPU; billing stops with it. With wait=False it only sends the stop request,
    for a shutdown that must finish within seconds."""
    server.sandbox.terminate(wait=wait)
    if wait:
        server.log.thread.join(timeout=10)   # let the log stream end before the Modal client closes
