"""Phase 2 test: take the API server through a whole visitor session on a real GPU, and log the results.

Start the server first (terminal 1):

    COOKIE_SECURE=false uvicorn api.main:app --port 8000

Then, from the repository root with the virtual environment active (terminal 2):

    python -m scripts.api_test                          # asks for your Modal token (input hidden)
    python -m scripts.api_test --use-modal-profile      # use the token saved by `modal token set`
    python -m scripts.api_test --check-idle-stop        # server started with IDLE_TIMEOUT_S=60: wait for idle stop
    python -m scripts.api_test --url https://<app>.up.railway.app    # a deployed server (HTTPS only)

The token goes only to the API server named by --url, which passes it to Modal; it is never printed or saved.
The GPU is always stopped at the end, also when a check fails or you press Ctrl+C.
Results go to .smoke/api-<time>-<gpu>.json (ignored by git).
"""

import argparse
import getpass
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import httpx
from modal.config import config

from scripts.smoke_test import run_check


def user(text: str) -> dict:
    return {"role": "user", "content": text}


# name: (model, conversation, tools that must be called (None = any), text the answer must contain)
CHATS = {
    "Order status, through the tool": (
        "qwen2.5", [user("Where is my order ORD-1001?")], ["get_order_status"], "bluedart"),
    "Product search, through the tool": (
        "qwen2.5", [user("Do you have wireless earbuds under 3000 rupees?")], ["search_products"], "boltz"),
    "Multi-turn: the model sees earlier turns": (
        "qwen2.5", [user("Hi, I am Priya. Do you have wireless earbuds?"),
                    {"role": "assistant", "content": "Yes! The Boltz Wireless Earbuds are ₹2499 and in stock."},
                    user("What is my name?")], None, "priya"),
    "The ecommerce adapter: intent JSON, no tools": (
        "ecommerce", [user("I want to return order ORD-1002")], [], "ord-1002"),
}


def chat(http: httpx.Client, model: str, messages: list) -> dict:
    """Send one chat and collect its streamed events."""
    with http.stream("POST", "/api/chat", json={"model": model, "messages": messages}, timeout=180) as response:
        response.raise_for_status()
        events = [json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: ")]
    return {"text": "".join(e["text"] for e in events if e["type"] == "text"),
            "tools": [e["name"] for e in events if e["type"] == "tool_call"],
            "tool_results": [e["result"] for e in events if e["type"] == "tool_result"],
            "metrics": next((e for e in events if e["type"] == "metrics"), None),
            "error": next((e["message"] for e in events if e["type"] == "error"), None)}


def check_chat(http: httpx.Client, model: str, messages: list, tools: list | None, must_contain: str):
    result = chat(http, model, messages)
    passed = (result["error"] is None and must_contain in result["text"].lower()
              and (tools is None or result["tools"] == tools))
    return passed, result


def wait_for_state(http: httpx.Client, states: set, timeout_s: float) -> dict:
    """Poll GET /api/session until the state is one of `states`."""
    deadline = time.monotonic() + timeout_s
    while True:
        status = http.get("/api/session").json()
        if status["state"] == "none":
            raise RuntimeError("The server does not know this session. Running locally over http? "
                               "Start the server with COOKIE_SECURE=false.")
        if status["state"] in states or time.monotonic() > deadline:
            return status
        time.sleep(5)


def check_idle_stop(http: httpx.Client):
    start = time.monotonic()
    status = wait_for_state(http, {"stopped", "failed"}, timeout_s=1200)
    return "without activity" in status["message"], {**status, "waited_s": round(time.monotonic() - start)}


def get_token(use_profile: bool) -> tuple[str, str]:
    if use_profile:
        return config.get("token_id"), config.get("token_secret")
    print("Paste your Modal token. The input is hidden and nothing is saved.")
    return getpass.getpass("Token ID (ak-...): ").strip(), getpass.getpass("Token secret (as-...): ").strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://localhost:8000", help="the API server to test")
    parser.add_argument("--gpu", default="T4", choices=["T4", "L4", "A10G"])
    parser.add_argument("--use-modal-profile", action="store_true", help="use the token from `modal token set`")
    parser.add_argument("--check-idle-stop", action="store_true", help="wait for the idle stop instead of stopping")
    parser.add_argument("--out", type=Path, default=Path(".smoke"))
    args = parser.parse_args()
    url = urlparse(args.url)
    if url.scheme != "https" and url.hostname not in ("localhost", "127.0.0.1"):
        sys.exit("Refusing to send a Modal token over plain http to another machine. Use an https:// URL.")

    report = {"started_at": datetime.now().isoformat(timespec="seconds"), "url": args.url, "gpu": args.gpu,
              "checks": []}
    http = httpx.Client(base_url=args.url, timeout=30)
    session_started = False
    try:
        token_id, token_secret = get_token(args.use_modal_profile)
        start = time.monotonic()
        response = http.post("/api/session", json={"token_id": token_id, "token_secret": token_secret,
                                                    "gpu": args.gpu})
        del token_id, token_secret
        response.raise_for_status()
        session_started = True
        print(f"GPU starting ({response.json()['message']}); checking every 5 s")
        status = wait_for_state(http, {"ready", "failed", "stopped"}, timeout_s=1200)
        report["ready_s"] = round(time.monotonic() - start)
        if status["state"] != "ready":
            raise RuntimeError(f"the GPU did not become ready: {status['message']}")
        print(f"GPU ready after {report['ready_s']} s")

        for name, (model, messages, tools, must_contain) in CHATS.items():
            run_check(report["checks"], name,
                      lambda m=model, msgs=messages, t=tools, c=must_contain: check_chat(http, m, msgs, t, c))
        if args.check_idle_stop:
            run_check(report["checks"], "The GPU stops by itself when idle", lambda: check_idle_stop(http))
    except KeyboardInterrupt:
        report["error"] = "interrupted"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        print(f"\nFAILED: {report['error']}")
    finally:
        if session_started:
            try:
                report["final_status"] = http.delete("/api/session").json()
                print(f"\nGPU: {report['final_status']['state']} ({report['final_status']['message']})")
            except httpx.HTTPError as exc:      # the server is gone: it stops its GPUs when it shuts down
                report["final_status"] = f"could not ask the server to stop the GPU: {exc}"
                print(f"\n{report['final_status']}. Check the Modal dashboard.")
        args.out.mkdir(exist_ok=True)
        path = args.out / f"api-{datetime.now():%Y%m%d-%H%M%S}-{args.gpu}.json"
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str))
        passed = sum(c["passed"] for c in report["checks"])
        print(f"{passed} of {len(report['checks'])} checks passed. Report: {path}")
    return 0 if report["checks"] and passed == len(report["checks"]) else 1


if __name__ == "__main__":
    sys.exit(main())
