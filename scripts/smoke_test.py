"""Phase 1 smoke test: start vLLM on a Modal GPU, check what the website needs, stop the GPU.

Run from the repository root, with the virtual environment active:

    python -m scripts.smoke_test                       # asks for your Modal token (input hidden)
    python -m scripts.smoke_test --gpu L4              # if no T4 is available
    python -m scripts.smoke_test --use-modal-profile   # use the token saved by `modal token set`

The token is used only to build a Modal client in memory; it is never printed or saved.
The GPU is always stopped at the end, also when a check fails or you press Ctrl+C.
Results go to .smoke/ (ignored by git): a JSON report and the vLLM log.
"""

import argparse
import getpass
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx
import modal
from openai import OpenAI

from inference.config import ADAPTERS, BASE_MODEL_NAME
from inference.launcher import GpuServer, launch, make_client, stop, wait_until_ready
from shop.tools import SYSTEM_PROMPT, TOOLS, run_tool

MODELS = [BASE_MODEL_NAME, *ADAPTERS]

# prompt, the tool it should call, and a fact from the tool's result the answer should contain
TOOL_PROMPTS = {
    "order": ("Where is my order ORD-1001?", "get_order_status", "bluedart"),
    "search": ("Do you have wireless earbuds under 3000 rupees?", "search_products", "boltz"),
}


def stream_reply(llm: OpenAI, model: str, messages: list, max_tokens: int = 200, **kwargs) -> dict:
    """Stream one reply and measure it the way the website will."""
    start = time.monotonic()
    first = None
    pieces, usage = [], None
    for event in llm.chat.completions.create(model=model, messages=messages, max_tokens=max_tokens, temperature=0,
                                             stream=True, stream_options={"include_usage": True}, **kwargs):
        if event.choices and event.choices[0].delta.content:
            first = first or time.monotonic()
            pieces.append(event.choices[0].delta.content)
        usage = event.usage or usage
    total = time.monotonic() - start
    tokens = usage.completion_tokens
    result = {"text": "".join(pieces), "completion_tokens": tokens, "total_s": round(total, 2)}
    if first and tokens > 1:
        # Token counts come from vLLM's usage report: a streamed piece can hold more than one token.
        decode = total - (first - start)
        result |= {"ttft_ms": round((first - start) * 1000),
                   "inter_token_ms": round(decode / (tokens - 1) * 1000, 1),
                   "tokens_per_s": round((tokens - 1) / decode, 1)}
    return result


def first_tool_call(llm: OpenAI, model: str, prompt: str, tool_choice: str):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
    return llm.chat.completions.create(model=model, messages=messages, tools=TOOLS, tool_choice=tool_choice,
                                       max_tokens=150, temperature=0).choices[0]


# ---------------------------------------------------------------- the checks: each returns (passed, details)

def check_auth(server: GpuServer):
    status = httpx.get(f"{server.url}/v1/models", timeout=30).status_code
    return status == 401, {"status_without_key": status}


def check_open_endpoints(server: GpuServer):
    """Informational: which non-/v1 endpoints answer without the API key (200 = open, 401 = protected)."""
    calls = {"GET /health": ("GET", "/health", None),
             "GET /metrics": ("GET", "/metrics", None),
             "GET /version": ("GET", "/version", None),
             "POST /tokenize": ("POST", "/tokenize", {"model": BASE_MODEL_NAME, "prompt": "hello"})}
    return True, {name: httpx.request(method, f"{server.url}{path}", json=body, timeout=30).status_code
                  for name, (method, path, body) in calls.items()}


def check_models(llm: OpenAI):
    served = [m.id for m in llm.models.list().data]
    return set(MODELS) <= set(served), {"served": served}


def check_multi_turn(llm: OpenAI):
    chat = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Hi, my name is Priya. I'm looking for a gift for my brother who loves music."}]
    first = llm.chat.completions.create(model=BASE_MODEL_NAME, messages=chat, max_tokens=120, temperature=0)
    chat += [{"role": "assistant", "content": first.choices[0].message.content},
             {"role": "user", "content": "What is my name, and who am I buying the gift for?"}]
    answer = llm.chat.completions.create(model=BASE_MODEL_NAME, messages=chat, max_tokens=60,
                                         temperature=0).choices[0].message.content
    return "priya" in answer.lower() and "brother" in answer.lower(), {"answer": answer}


def check_streaming(llm: OpenAI):
    question = [{"role": "user", "content": "In three sentences, what should I look for when buying running shoes?"}]
    for model in MODELS:                # warm-up, not measured: the first request compiles kernels
        stream_reply(llm, model, question, max_tokens=16)
    results = {model: stream_reply(llm, model, question) for model in MODELS}
    return all("ttft_ms" in r for r in results.values()), results


def check_tool_choice(llm: OpenAI):
    """Does each model call the right tool by itself (auto) and when forced (required)?"""
    results = {}
    for model in MODELS:
        for key, (prompt, expected, _) in TOOL_PROMPTS.items():
            for choice in ("auto", "required"):
                c = first_tool_call(llm, model, prompt, choice)
                calls = c.message.tool_calls or []
                results[f"{model} / {key} / {choice}"] = {
                    "right_tool": bool(calls) and calls[0].function.name == expected,
                    "called": [f"{t.function.name}({t.function.arguments})" for t in calls],
                    "text": (c.message.content or "")[:200]}
    passed = all(v["right_tool"] for k, v in results.items() if k.startswith(BASE_MODEL_NAME) and "required" in k)
    return passed, results


def check_tool_loop(llm: OpenAI):
    """Base model: it asks for a tool, we run it, and its answer must use the tool's result."""
    results = {}
    for key, (prompt, expected, fact) in TOOL_PROMPTS.items():
        c = first_tool_call(llm, BASE_MODEL_NAME, prompt, "auto")
        needed_required = not c.message.tool_calls
        if needed_required:                     # the fallback the website will use
            c = first_tool_call(llm, BASE_MODEL_NAME, prompt, "required")
        call = c.message.tool_calls[0]
        output = run_tool(call.function.name, call.function.arguments)
        chat = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt},
                c.message.model_dump(exclude_none=True),
                {"role": "tool", "tool_call_id": call.id, "content": json.dumps(output)}]
        answer = stream_reply(llm, BASE_MODEL_NAME, chat, tools=TOOLS)["text"]
        results[key] = {"needed_required": needed_required, "call": f"{call.function.name}({call.function.arguments})",
                        "tool_output": output, "answer": answer,
                        "passed": call.function.name == expected and fact in answer.lower()}
    return all(r["passed"] for r in results.values()), results


def check_streamed_tool_call(llm: OpenAI):
    """The website streams everything, so a tool call must also arrive through a stream."""
    name, arguments = "", ""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": TOOL_PROMPTS["order"][0]}]
    for event in llm.chat.completions.create(model=BASE_MODEL_NAME, messages=messages, tools=TOOLS,
                                             tool_choice="required", max_tokens=150, temperature=0, stream=True):
        for call in (event.choices[0].delta.tool_calls or []) if event.choices else []:
            name += call.function.name or ""
            arguments += call.function.arguments or ""
    return name == "get_order_status" and "ORD-1001" in arguments, {"name": name, "arguments": arguments}


def check_adapters_raw(llm: OpenAI):
    """Informational: what each model does with a plain complaint (the adapter was trained to output JSON)."""
    message = ("Hi, I ordered a blender last week, order ORD-1002, and it arrived with a cracked jar. "
               "I want a refund, this is really frustrating!")
    return True, {model: llm.chat.completions.create(model=model, messages=[{"role": "user", "content": message}],
                                                     max_tokens=300, temperature=0).choices[0].message.content
                  for model in MODELS}


# ---------------------------------------------------------------- main

def run_check(results: list, name: str, check) -> None:
    """Run one check and record it; a failure does not stop the others."""
    print(f"\n--- {name}")
    try:
        passed, details = check()
    except Exception as exc:
        passed, details = False, {"error": f"{type(exc).__name__}: {exc}"}
    results.append({"name": name, "passed": passed, "details": details})
    print("PASS" if passed else "FAIL", json.dumps(details, indent=1, default=str)[:1500])


def get_client(use_profile: bool) -> modal.Client:
    if use_profile:
        return modal.Client.from_env()
    print("Paste your Modal token. The input is hidden and nothing is saved.")
    token_id = getpass.getpass("Token ID (ak-...): ").strip()
    token_secret = getpass.getpass("Token secret (as-...): ").strip()
    return make_client(token_id, token_secret)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpu", default="T4", choices=["T4", "L4", "A10G"])
    parser.add_argument("--max-lifetime", type=int, default=1800, help="hard stop on Modal's side, in seconds")
    parser.add_argument("--use-modal-profile", action="store_true", help="use the token from `modal token set`")
    parser.add_argument("--out", type=Path, default=Path(".smoke"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    client = get_client(args.use_modal_profile)
    report = {"started_at": datetime.now().isoformat(timespec="seconds"), "gpu": args.gpu, "checks": []}
    server = None
    start = time.monotonic()
    try:
        with modal.enable_output():             # shows Modal's image build log the first time
            server = launch(client, gpu=args.gpu, max_lifetime_s=args.max_lifetime)
        report["sandbox_up_s"] = round(time.monotonic() - start)
        report["tunnel_url"] = server.url       # works only while this container lives, and /v1 needs the key
        print(f"Tunnel address: {server.url}")
        wait_until_ready(server)
        report["vllm_ready_s"] = round(time.monotonic() - start)
        print(f"\nvLLM ready after {report['vllm_ready_s']} s")

        llm = OpenAI(base_url=f"{server.url}/v1", api_key=server.api_key, timeout=120, max_retries=0)
        for name, check in [
            ("API key is enforced", lambda: check_auth(server)),
            ("Endpoints open without the key (informational)", lambda: check_open_endpoints(server)),
            ("Base model and adapter are served", lambda: check_models(llm)),
            ("Multi-turn: the model sees earlier turns", lambda: check_multi_turn(llm)),
            ("Streaming metrics per model", lambda: check_streaming(llm)),
            ("Tool choice per model (auto and required)", lambda: check_tool_choice(llm)),
            ("Full tool loop: the answer uses the tool's result", lambda: check_tool_loop(llm)),
            ("Tool call arrives through a stream", lambda: check_streamed_tool_call(llm)),
            ("What each model answers (informational)", lambda: check_adapters_raw(llm)),
        ]:
            run_check(report["checks"], name, check)
    except KeyboardInterrupt:
        report["error"] = "interrupted"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        print(f"\nFAILED: {report['error']}")
    finally:
        if server is not None:
            stop(server)
            print("\nGPU stopped.")
        args.out.mkdir(exist_ok=True)
        stem = args.out / f"{datetime.now():%Y%m%d-%H%M%S}-{args.gpu}"
        Path(f"{stem}.json").write_text(json.dumps(report, indent=2, default=str))
        if server is not None:
            Path(f"{stem}-vllm.log").write_text(server.log.text())
        passed = sum(c["passed"] for c in report["checks"])
        print(f"{passed} of {len(report['checks'])} checks passed. Report: {stem}.json")
    return 0 if report["checks"] and passed == len(report["checks"]) else 1


if __name__ == "__main__":
    sys.exit(main())
