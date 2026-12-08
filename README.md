# ShopNest Assistant

**A tool-calling LLM chat assistant served with vLLM on the visitor's own Modal GPU.**

[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![vLLM 0.33.0](https://img.shields.io/badge/vLLM-0.33.0-30A2FF)](https://github.com/vllm-project/vllm)
[![Model: Qwen2.5-1.5B-Instruct](https://img.shields.io/badge/model-Qwen2.5--1.5B--Instruct-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
[![GPU: Modal](https://img.shields.io/badge/GPU-Modal%20T4-7FEE64)](https://modal.com)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Tests: pytest](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](tests/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/github/license/HardikLGupta/vllm-modal-chat)](LICENSE)
[![Last commit](https://img.shields.io/github/last-commit/HardikLGupta/vllm-modal-chat)](https://github.com/HardikLGupta/vllm-modal-chat/commits/main)

A chat assistant for **ShopNest**, a fictional online store, served with **vLLM** on a **Modal** GPU. Visitors search the product catalogue and check their order status in a multi-turn chat. Every reply shows its latency metrics, and the visitor can switch between the base model and a LoRA adapter.

The GPU runs in the **visitor's own Modal account**: they paste their Modal token, the site starts a GPU with vLLM for them, and stops it when they are done or idle.

> **Status: phases 1 and 2 of 7 complete.** The vLLM server runs on a Modal GPU (the latest smoke test passed all 9 checks), and the API server starts a visitor's GPU, streams chats with tool calls and metrics, and stops the GPU, tested on a real GPU. Docker, deployment and the website come next.

## How it works

```mermaid
flowchart LR
    subgraph B["Visitor's browser"]
        W["Website (planned)<br/>paste Modal token<br/>chat, pick model<br/>see metrics, stop GPU"]
    end
    subgraph R["Our server (Railway, planned; local today)"]
        A["API server (FastAPI)<br/>one session per visitor<br/>starts and stops the GPU<br/>runs the store tools<br/>streams replies and metrics"]
    end
    subgraph M["Visitor's Modal account"]
        G["GPU sandbox (T4)<br/>vLLM + Qwen2.5-1.5B<br/>+ ecommerce LoRA adapter"]
        V[("Cache volume<br/>model weights")]
    end
    W -- "HTTPS" --> A
    A -- "Modal API: start and stop" --> G
    A -- "HTTPS tunnel: chat" --> G
    G --- V
```

The browser never talks to the GPU directly. The API server holds each visitor's GPU handle, its address and its API key in memory only, and never keeps the visitor's token.

A chat message that needs a tool:

```mermaid
sequenceDiagram
    participant Our as Our side
    participant LLM as vLLM on the GPU

    Our->>LLM: Conversation + tool definitions
    LLM-->>Our: Tool call: get_order_status for ORD-1001
    Our->>Our: Run the tool on the store data
    Our->>LLM: Conversation + tool call + tool result
    LLM-->>Our: "Your order ORD-1001 has shipped via BlueDart..." (streamed)
```

The model only *asks* for a tool; the API server runs it on the store's data and sends the result back, and the model answers from it.

- **Model:** [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), with tool calling through vLLM's `hermes` parser.
- **LoRA adapter** `ecommerce`, served from the same GPU with `--enable-lora`: [`mahdi2020/qwen2.5-1.5B-ecommerce-lora-fine-tuned`](https://huggingface.co/mahdi2020/qwen2.5-1.5B-ecommerce-lora-fine-tuned), which turns a customer request into structured JSON (intent, order ID, address).
- **Pinned versions:** vLLM 0.33.0, and the model and the adapter are pinned to exact Hugging Face commits, so an upstream change cannot break the server.
- **GPU:** T4 by default (L4 and A10G as fallbacks), running as a Modal Sandbox with an HTTPS tunnel to vLLM.
- **API server:** FastAPI. One session per visitor (a cookie), the visitor's GPU started in the background, chat replies streamed as server-sent events with tool calls and latency metrics, and idle GPUs stopped automatically.
- **Tools:** `search_products` and `get_order_status`, run by the API server on the store's data files; the model only asks for them.

## Measured so far

Smoke tests on a T4 (latest: 7 Dec 2026, all 9 checks passed):

- **Cold start:** 3.6 minutes from launch until vLLM is ready, plus about 55 s the very first time, when Modal builds the image in the account. Most of it is vLLM's own startup (`torch.compile` and CUDA graph capture, about 2 minutes). 
- **Warm start:** 87 s until ready when the weights and compiled kernels are already cached in the account (2.5× faster than cold), which is what a returning visitor waits.
- **Memory:** 3.0 GiB of weights and 8.3 GiB of KV cache, which holds about 310,000 tokens: 75 full-length (4,096-token) conversations at once.
- **Speed:** the base model starts answering in about 340 ms measured from a laptop (including the network round trip), then generates 70 tokens per second (14.3 ms per token). Through the LoRA adapter it generates about 30 tokens per second on a T4.
- **Tool calls:** the base model picks the right tool by itself and answers from the tool's result.
- **Through the API server** (7 Dec 2026, server running on a laptop, so every request to vLLM crosses the internet):
  - order question, one tool call: first word after 905 ms (this includes the model's tool call, the lookup and the second request to vLLM), then 15.2 ms per token; 1.7 s for a 55-token answer;
  - product search, one tool call: first word after 1.4 s (a longer tool call, and up to 5 products to read back), then 15.2 ms per token; 3.2 s for a 115-token answer;
  - the `ecommerce` adapter, no tools: first word after 349 ms, then 38 ms per token (26 tokens per second), the cost of applying the LoRA adapter on a T4.

## Security: the visitor's Modal token

A Modal token works like a password for someone's Modal account, so:

- The token is turned into a Modal client in memory and used only to talk to Modal. It is never written to disk, logs or a database.
- Each GPU server gets its own random vLLM API key, passed through an environment variable (not the command line, which vLLM prints in its log). Without the key, the chat endpoints (`/v1/...`) reject every request; the smoke test checks this.
- vLLM's key does not cover its utility endpoints: the smoke test confirmed that `/health`, `/metrics`, `/version` and `/tokenize` answer anyone who knows the server's address. This is accepted: they cannot generate text, and the address is random, changes with every GPU start and is never shown to visitors.
- The API server uses the token once, inside the thread that starts the GPU, and keeps only the resulting Modal client. Sessions never hold the token, error responses never echo it, and a logging filter redacts anything shaped like a Modal token.
- The session cookie is `HttpOnly`, `Secure` and `SameSite=Strict`; the GPU's address and API key never leave the server.
- A GPU stops when the visitor stops it, after 10 minutes without a message, when the server shuts down, or at a hard 1-hour lifetime limit enforced by Modal itself (so it stops even if our server crashes).

## Repository layout

```
inference/          The GPU side
  config.py         Model, adapter, pinned versions and the vLLM command, in one place
  image.py          The container image the GPU runs (Python + vLLM); can be built on its own
  bootstrap.py      Runs inside the GPU sandbox: downloads pinned weights, then starts vLLM
  launcher.py       Starts and stops the GPU sandbox in a Modal account, waits until vLLM is ready
shop/               The store
  data/             products.json (40 products) and orders.json (10 orders)
  tools.py          The two tools (definitions and code) and the system prompt
api/                The API server (FastAPI)
  main.py           Routes, request validation, token-redacting log filter
  sessions.py       One session per visitor: their GPU, its state, the idle stop
  chat.py           Streaming chat: the tool loop and the reply's metrics
  settings.py       Limits read from environment variables
scripts/
  smoke_test.py     Launches vLLM on Modal and checks everything the website needs
  api_test.py       Takes a running API server through a whole visitor session on a real GPU
tests/              Unit tests for every package (no GPU or Modal account needed)
```

## Getting started

Every step from a fresh machine. Commands are for macOS and Linux; on Windows, use `.venv\Scripts\activate` instead of `source .venv/bin/activate`.

### 1. Prerequisites

- **Git**, to clone the repository. Check with `git --version`.
- **Python 3.12.** vLLM and the Modal client need 3.10 or newer, and this project pins 3.12 to match the GPU image. Check with `python3.12 --version`. If it is missing:
  - macOS: `brew install python@3.12` (with [Homebrew](https://brew.sh)).
  - Linux: your package manager, for example `sudo apt install python3.12 python3.12-venv`.
  - Windows: the installer from [python.org](https://www.python.org/downloads/).
- **A Modal account** ([modal.com](https://modal.com)), only for the GPU smoke test. The unit tests need no account.

You do **not** need a GPU or vLLM on your own machine: vLLM runs only on Modal.

### 2. Clone the repository

```bash
git clone https://github.com/HardikLGupta/vllm-modal-chat.git
cd vllm-modal-chat
```

### 3. Create and activate a virtual environment

A virtual environment keeps this project's Python packages separate from the rest of your machine.

```bash
python3.12 -m venv .venv          # creates the environment in the .venv folder (ignored by git)
source .venv/bin/activate         # activates it: your prompt now starts with (.venv)
python --version                  # should print Python 3.12.x
```

Activate it again (`source .venv/bin/activate`) in every new terminal before working on the project. `deactivate` leaves it.

### 4. Install the project

```bash
pip install --upgrade pip
pip install -e ".[dev]"
```

`-e` installs the project in editable mode, so code changes take effect without reinstalling. `[dev]` adds the test and lint tools (pytest, ruff). The exact versions are pinned in [pyproject.toml](pyproject.toml).

### 5. Run the unit tests and lint (no GPU needed)

```bash
python -m pytest      # unit tests
ruff check .          # lint
```

Both should pass before every commit.

### 6. Prepare a Modal token for testing

A Modal token works like a password for your Modal account, so treat it like one:

1. In Modal's settings, **set a monthly spending limit** (under $10 is plenty for testing).
2. **Create a new token** just for testing (Settings → API Tokens). You get a token ID (`ak-...`) and a secret (`as-...`).
3. When you have finished testing, **delete the token**. Delete it at once if you think it was exposed.

Never paste the token into code, a chat, Discord or a screenshot.

Steps 7 and 10 use Modal's `modal` command (installed in step 4), which needs the token saved on your machine once:

```bash
modal token set --token-id ak-... --token-secret as-...    # saved in ~/.modal.toml, outside the repository
```

### 7. (Optional) Build the GPU image on its own

The smoke test builds the image itself, but you can build it first to watch that step on its own. It costs only a little CPU time; no GPU is started. It uses the token saved with `modal token set` (step 6):

```bash
python -m inference.image
```

The first build takes a few minutes (installing vLLM and PyTorch). After that, Modal reuses the cached image until `inference/image.py` changes.

### 8. Run the GPU smoke test

From the repository folder, with the virtual environment active:

```bash
python -m scripts.smoke_test            # T4 GPU (the default)
python -m scripts.smoke_test --gpu L4   # if Modal has no T4 available
```

It asks for the token ID and secret (the input is hidden and nothing is saved). If you saved the token with `modal token set` (step 6), run `python -m scripts.smoke_test --use-modal-profile` instead.

The smoke test starts the GPU and prints its tunnel address, then runs 9 checks:

- the chat endpoints reject requests without the API key;
- which utility endpoints answer without the key (informational);
- the base model and the adapter are served;
- a multi-turn chat: the model remembers earlier turns;
- streaming metrics (time to first token, inter-token latency, tokens per second) for the base model and the adapter;
- whether each model calls the right tool, by itself and when forced;
- the full tool loop: the answer uses the tool's result;
- a tool call arrives intact through a stream;
- what each model answers to a plain complaint (informational).

It prints PASS or FAIL for each check, always stops the GPU at the end (also on errors or Ctrl+C), and writes its results to `.smoke/` (ignored by git):

- `<time>-<gpu>.json`: the tunnel address of that run's GPU (dead once the GPU stops), every check, measurement and model answer.
- `<time>-<gpu>-vllm.log`: the vLLM server's log.

**How long it takes:** about 4.5 minutes on a T4 the first time (the image build adds about a minute), about 4 minutes when the image is already built. Runs that also find the weights and compiled kernels in the cache volume should be faster; that is measured in phase 2.

**What it costs:** a T4 costs roughly $0.60 per hour on Modal, billed per second, so one run costs a few cents. The GPU has a hard 30-minute limit in the smoke test, which caps a run at about $0.30 even if something hangs.

### 9. Run the API server locally

```bash
COOKIE_SECURE=false uvicorn api.main:app --port 8000
```

`COOKIE_SECURE=false` lets the session cookie work over plain `http://localhost`; a deployed server always uses HTTPS and keeps the default (`true`). Other settings, all optional: `IDLE_TIMEOUT_S` (default 600), `MAX_LIFETIME_S` (default 3600) and `MAX_SESSIONS` (default 20).

The routes:

- `POST /api/session` with `{"token_id", "token_secret", "gpu"}`: starts a GPU in that Modal account, in the background. It sets a session cookie.
- `GET /api/session`: the state (`starting`, `ready`, `failed` or `stopped`), a message, and when ready the seconds left before the idle stop.
- `POST /api/chat` with `{"model": "qwen2.5" or "ecommerce", "messages": [...]}`: the whole conversation so far, ending with the user's message. The reply streams back as server-sent events: `text`, `tool_call`, `tool_result`, `metrics`, then `done` (or `error`).
- `DELETE /api/session`: stops the GPU.
- `GET /healthz`: `{"status": "ok"}`.

**The reproducible way: the API test script.** With the server running (above), in a second terminal:

```bash
python -m scripts.api_test                       # asks for your Modal token (hidden input, never saved)
python -m scripts.api_test --use-modal-profile   # or: use the token saved with `modal token set` (step 6)
```

It starts a GPU through the API, waits until it is ready (and records how long), sends four chats and checks each answer (order status through the tool, product search through the tool, multi-turn memory, and the `ecommerce` adapter answering with intent JSON and no tools), then stops the GPU, always, also on errors or Ctrl+C. It prints PASS or FAIL per check and writes everything, including each reply's metrics and text, to `.smoke/api-<time>-<gpu>.json`. Add `--check-idle-stop` (with the server started with `IDLE_TIMEOUT_S=60`) to wait for the idle stop instead of stopping. Add `--url https://…` to test a deployed server; the script refuses to send a token over plain http to any machine other than your own.

**To explore by hand:** open http://localhost:8000/docs, FastAPI's built-in page. Use "Try it out" on `POST /api/session` with your token, repeat `GET /api/session` until the state is `ready` (a few minutes), then send a chat and finally stop the GPU. The streamed reply arrives in one piece there.

**To watch the stream as it arrives,** use `curl` in a terminal. The token is read without echoing and without landing in your shell history:

```bash
read -rs TOKEN_ID      # paste the token ID, press Enter (nothing is shown)
read -rs TOKEN_SECRET  # paste the token secret, press Enter
curl -s -c /tmp/shopnest-cookie -H 'Content-Type: application/json' -d @- localhost:8000/api/session <<EOF
{"token_id": "$TOKEN_ID", "token_secret": "$TOKEN_SECRET", "gpu": "T4"}
EOF
unset TOKEN_ID TOKEN_SECRET

curl -s -b /tmp/shopnest-cookie localhost:8000/api/session          # repeat until "state":"ready"

curl -N -b /tmp/shopnest-cookie -H 'Content-Type: application/json' localhost:8000/api/chat \
  -d '{"model": "qwen2.5", "messages": [{"role": "user", "content": "Where is my order ORD-1001?"}]}'

curl -s -b /tmp/shopnest-cookie -X DELETE localhost:8000/api/session   # stop the GPU
```

To see the idle stop without waiting 10 minutes, start the server with `IDLE_TIMEOUT_S=60`. Stopping the server (Ctrl+C) also stops every GPU it started.

### 10. Clean up (optional)

The weights and compiled kernels are cached on a Modal Volume in your account. To remove them (uses the token saved with `modal token set`, step 6):

```bash
modal volume delete vllm-modal-chat-cache
```

The next run creates the volume again and downloads the weights again (about a minute more).

## License

[MIT](LICENSE) © 2026 Hardik Gupta
