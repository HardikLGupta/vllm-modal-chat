"""The ShopNest chat API: starts each visitor's GPU, streams chat replies, stops idle GPUs.

Run locally:  COOKIE_SECURE=false uvicorn api.main:app     then open http://localhost:8000/docs
"""

import asyncio
import json
import logging
import re
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from openai import APIError, AsyncOpenAI
from pydantic import BaseModel, Field, SecretStr

from api import settings
from api.chat import chat_events
from api.sessions import ACTIVE, Session, SessionStore
from inference.config import ADAPTERS, BASE_MODEL_NAME

MODELS = [BASE_MODEL_NAME, *ADAPTERS]
COOKIE = "session"
REAP_EVERY_S = 30
# Ask proxies (such as the hosting platform's) to pass the stream through as it comes, not buffer it.
NO_BUFFERING = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
store = SessionStore()


class RedactModalTokens(logging.Filter):
    """Second line of defence: no log line may contain anything shaped like a Modal token."""

    pattern = re.compile(r"\b(a[ks])-[A-Za-z0-9]{8,}")

    def _clean(self, value):
        return self.pattern.sub(r"\1-[redacted]", value) if isinstance(value, str) else value

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = self._clean(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(self._clean(arg) for arg in record.args)
        return True


async def reap_forever() -> None:
    while True:
        await asyncio.sleep(REAP_EVERY_S)
        await asyncio.to_thread(store.reap)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for name in ("", "uvicorn", "uvicorn.error", "uvicorn.access"):
        for handler in logging.getLogger(name).handlers:
            handler.addFilter(RedactModalTokens())
    reaper = asyncio.create_task(reap_forever())
    yield
    reaper.cancel()
    await asyncio.to_thread(store.stop_all)       # never leave a visitor's GPU running


app = FastAPI(title="ShopNest chat API", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    """FastAPI's default 422 response echoes the submitted values, which may include a token. This one does not."""
    return JSONResponse(status_code=422, content={"detail": [{"loc": e["loc"], "msg": e["msg"]} for e in exc.errors()]})


class StartRequest(BaseModel):
    token_id: SecretStr                  # SecretStr: never shown when printed or logged
    token_secret: SecretStr
    gpu: Literal["T4", "L4", "A10G"] = "T4"


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    model: str = BASE_MODEL_NAME
    messages: list[Message] = Field(min_length=1)


def current_session(request: Request) -> Session | None:
    return store.get(request.cookies.get(COOKIE))


@app.get("/healthz")
async def healthz() -> dict:
    return {"status": "ok"}


@app.head("/healthz", include_in_schema=False)    # uptime checkers (and the README badge) send HEAD
async def healthz_head() -> None:
    return None


@app.post("/api/session", status_code=202)
async def start_session(body: StartRequest, request: Request, response: Response) -> dict:
    """Start a GPU with vLLM in the visitor's Modal account. Poll GET /api/session until it is ready."""
    session = current_session(request)
    if session and session.state in ACTIVE:
        return session.status()
    try:
        session = store.start(body.token_id.get_secret_value(), body.token_secret.get_secret_value(), body.gpu)
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from None
    response.set_cookie(COOKIE, session.id, httponly=True, secure=settings.COOKIE_SECURE, samesite="strict")
    return session.status()


@app.get("/api/session")
async def session_status(request: Request) -> dict:
    session = current_session(request)
    return session.status() if session else {"state": "none", "message": "No GPU started yet"}


@app.delete("/api/session")
async def stop_session(request: Request) -> dict:
    session = current_session(request)
    if session is None:
        return {"state": "none", "message": "No GPU started yet"}
    await asyncio.to_thread(store.stop, session)
    return session.status()


@app.post("/api/chat")
async def chat(body: ChatRequest, request: Request) -> StreamingResponse:
    """Send the whole conversation; the reply streams back as server-sent events (see api/chat.py)."""
    session = current_session(request)
    if session is None or session.state != "ready":
        raise HTTPException(409, "Start a GPU and wait until it is ready.")
    if body.model not in MODELS:
        raise HTTPException(422, f"model must be one of {MODELS}")
    if body.messages[-1].role != "user":
        raise HTTPException(422, "The last message must be from the user.")
    store.touch(session)
    conversation = [m.model_dump() for m in body.messages]
    return StreamingResponse(stream_reply(session, body.model, conversation), media_type="text/event-stream",
                             headers=NO_BUFFERING)


async def stream_reply(session: Session, model: str, conversation: list[dict]):
    llm = AsyncOpenAI(base_url=f"{session.server.url}/v1", api_key=session.server.api_key, max_retries=0, timeout=120)
    try:
        async for event in chat_events(llm, model, conversation):
            yield f"data: {json.dumps(event)}\n\n"
    except APIError as exc:
        error = {"type": "error", "message": f"The model server returned an error: {exc.message}"}
        yield f"data: {json.dumps(error)}\n\n"
    finally:
        store.touch(session)
        await llm.close()
