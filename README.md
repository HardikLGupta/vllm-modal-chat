# ShopNest Assistant

**A tool-calling LLM chat assistant served with vLLM on the visitor's own Modal GPU.**

[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![vLLM 0.33.0](https://img.shields.io/badge/vLLM-0.33.0-30A2FF)](https://github.com/vllm-project/vllm)
[![Model: Qwen2.5-1.5B-Instruct](https://img.shields.io/badge/model-Qwen2.5--1.5B--Instruct-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
[![GPU: Modal](https://img.shields.io/badge/GPU-Modal%20T4-7FEE64)](https://modal.com)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Tests: pytest](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)](tests/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Live API](https://img.shields.io/website?url=https%3A%2F%2Fvllm-modal-chat-production.up.railway.app%2Fhealthz&label=live%20API)](https://vllm-modal-chat-production.up.railway.app/docs)
[![License: MIT](https://img.shields.io/github/license/HardikLGupta/vllm-modal-chat)](LICENSE)
[![Last commit](https://img.shields.io/github/last-commit/HardikLGupta/vllm-modal-chat)](https://github.com/HardikLGupta/vllm-modal-chat/commits/main)

ShopNest is a fictional online store, and this is its chat assistant. A customer chats in plain language; the assistant searches the product catalogue and looks up orders by calling tools, and answers from what the tools return. The model is a small open model, Qwen2.5-1.5B-Instruct, served with vLLM, a high-throughput inference server, on a cloud GPU from Modal.

The unusual part is **who runs the GPU**. Each visitor pastes their own Modal API token; the server starts a GPU with vLLM *in the visitor's Modal account*, and stops it when they are done or idle. The site's owner pays for no GPU and holds no GPU credentials, and every visitor gets an isolated GPU of their own. The price is that the token is effectively a password for the visitor's cloud account, so the system is built to use it once and never store it, and to make sure no GPU keeps running (and billing) after the visitor leaves.

## Status

- [x] **Phase 1:** vLLM on a Modal GPU, launched and tested from the command line
- [x] **Phase 2:** the store and the API server (sessions, streaming chat with tools, metrics, idle stop)
- [x] **Phase 3:** Docker: the API server runs from its image, tested end to end on a real GPU
- [x] **Phase 4:** deployed on Railway at [vllm-modal-chat-production.up.railway.app](https://vllm-modal-chat-production.up.railway.app/docs), tested end to end on a real GPU
- [ ] **Phase 5:** the web interface

## Features

- **Multi-turn chat** with replies streamed word by word.
- **Tool calling:** the model decides when to call `search_products` or `get_order_status`; the server runs the tool and the model answers from its result.
- **A LoRA adapter** served next to the base model from one copy of the weights; each message can use either.
- **Latency metrics** for every reply: time to first token, inter-token latency and tokens per second.
- **A GPU per visitor**, started in the background and stopped automatically after 10 idle minutes.
- **Token safety:** the visitor's token is used once and never stored, logged or echoed.

## How it works

### Architecture

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 50, "rankSpacing": 90}}}%%
flowchart LR
    subgraph B["Visitor's browser"]
        W["Website (planned)<br/>token, chat, metrics"]
    end
    subgraph R["Railway (planned; local today)"]
        A["API server (FastAPI)<br/>sessions, tools<br/>streaming, idle stop"]
    end
    subgraph M["Visitor's Modal account"]
        G["GPU sandbox (T4)<br/>vLLM + Qwen2.5-1.5B<br/>+ LoRA adapter"]
        V[("Cache volume<br/>weights, kernels")]
    end
    W -- "HTTPS" --> A
    A -- "Modal API: start, stop" --> G
    A -- "HTTPS tunnel: chat" --> G
    G --- V
```

- **The website** (planned) is where the visitor pastes their Modal token, chats, picks the base model or the adapter, sees each reply's metrics and stops the GPU. The browser only ever talks to the API server, never to the GPU.
- **The API server** (FastAPI) keeps one session per visitor in memory: the handle of their GPU, its HTTPS address and its vLLM API key. It starts and stops the GPU through Modal's API, runs the store's tools, and streams replies and metrics back. It never keeps the visitor's token. It will run on Railway; today it runs locally.
- **The GPU sandbox** runs vLLM with Qwen2.5-1.5B-Instruct and the `ecommerce` LoRA adapter, and nothing else, in the visitor's Modal account. The API server reaches it through an HTTPS tunnel.
- **The cache volume**, in the same account, keeps the model weights and vLLM's compiled kernels, so later starts are faster.

### A visitor's session

```mermaid
sequenceDiagram
    participant Browser
    participant API as API server
    participant Thread as Launch thread
    participant Gpu as GPU (visitor's Modal account)

    Browser->>API: POST /api/session (token, GPU type)
    API->>Thread: start in the background
    API-->>Browser: 202 starting + session cookie
    Thread->>Gpu: Modal client from the token, then start vLLM
    loop every few seconds
        Browser->>API: GET /api/session
        API-->>Browser: starting, then ready
    end
    Browser->>API: POST /api/chat (conversation)
    API->>Gpu: chat completion, with the tool loop
    API-->>Browser: streamed events
    Note over API,Gpu: no message for 10 minutes: the reaper stops the GPU
    Browser->>API: DELETE /api/session
    API->>Gpu: terminate (billing stops)
```

1. **Start.** The visitor sends their token. The server answers at once with a session cookie, and a background thread starts the GPU: it builds the container image (only the first time in an account), starts a T4, downloads the weights (only the first time), and starts vLLM.
2. **Wait.** The browser polls the session's state until it changes from `starting` to `ready`: about 1.5 minutes when the account's cache is warm, 4.5 minutes the very first time.
3. **Chat.** Each message goes to the API server, which talks to vLLM through the GPU's HTTPS tunnel and streams the reply back.
4. **Stop.** The GPU stops when the visitor asks, after 10 minutes without a message, when the server shuts down, or at a 1-hour limit that Modal itself enforces, so a forgotten GPU cannot keep billing.

### A chat message with a tool call

```mermaid
sequenceDiagram
    participant API as API server
    participant LLM as vLLM on the GPU

    API->>LLM: Conversation + tool definitions
    LLM-->>API: Tool call: get_order_status for ORD-1001
    API->>API: Run the tool on the store data
    API->>LLM: Conversation + tool call + tool result
    LLM-->>API: "Your order ORD-1001 has shipped via BlueDart..." (streamed)
```

The server sends the conversation together with the tool definitions. If the model asks for a tool, the server runs it on the store's data, appends the result to the conversation and asks again; the model then answers from the result. This repeats at most three times, after which the model must answer in words. The browser receives everything as server-sent events: the tool call and its result (so the interface can show where the facts came from), the reply's text as it is generated, and the metrics at the end.

**Multi-turn.** vLLM keeps no memory between requests, so the browser keeps the conversation and sends it whole with every message; the server adds the system prompt and keeps the last 20 messages to stay within the model's 4,096-token context. Resending is cheap because vLLM's prefix caching reuses the computation it already did for the unchanged start of the conversation.

## Design decisions

| Decision | Why |
|---|---|
| A Modal Sandbox per visitor, created at runtime | The GPU must run in the visitor's account with credentials that only arrive at runtime; a sandbox can be started with any client and has an explicit stop, a lifetime limit and an HTTPS tunnel. |
| Weights on a cache volume, not in the image | The image stays small enough to build in each visitor's account; the volume keeps weights and compiled kernels between runs, which cuts the start from 3.6 minutes to 87 seconds. |
| Everything pinned | vLLM 0.33.0, the Python packages, and the model and adapter by Hugging Face commit, so the system that was tested is the system that runs. |
| Tools run on the server | The model only asks for a tool; the API server runs it, so store data and business rules stay in the application. |
| The LoRA adapter is applied per request, not merged | One copy of the base weights serves the base model and the adapter, even in the same batch. The cost is speed: on a T4 the adapter generates about 2.3× slower. |
| Sessions in memory, in one process | A session holds a live, authenticated Modal client, which cannot be put in a shared store, and the token must not be kept to rebuild it. Scaling out would need sticky sessions. |
| The vLLM API key as an environment variable | vLLM prints its command-line arguments in its log; the environment variable keeps the key out of it. |

## Tech stack

| Layer | Choice |
|---|---|
| Model | [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), pinned to a commit |
| LoRA adapter | [`ecommerce`](https://huggingface.co/mahdi2020/qwen2.5-1.5B-ecommerce-lora-fine-tuned): turns a customer request into intent JSON, for example `{"intent": "get_refund", "order_id": "ORD-1002"}` |
| Serving | vLLM 0.33.0 with the `hermes` tool parser and `--enable-lora` |
| GPU | Modal Sandbox on a T4 (L4 or A10G as fallback), with a cache volume |
| API | FastAPI and uvicorn; replies streamed as server-sent events |
| Quality | pytest with fakes for Modal and vLLM; ruff for linting |

## Results

Measured on a T4 (16 GB), the cheapest GPU Modal offers.

| Measure | Value |
|---|---|
| Cold start, first time in an account | about 4.5 min (of which about 1 min building the image) |
| Warm start, weights and kernels cached | 87 s |
| Time to first token, no tool | about 340 ms * |
| Time to first token, with one tool call | 0.9 to 1.4 s * |
| Generation speed, base model | about 70 tokens/s (14 to 15 ms per token) |
| Generation speed, through the LoRA adapter | about 26 to 30 tokens/s (33 to 38 ms per token) |
| KV cache | 8.3 GiB, about 310,000 tokens: 75 conversations of the full 4,096 tokens at once |

\* Measured from a laptop, so the network round trip is included. With a tool call, the time to first token covers two requests to vLLM and the tool itself.

The base model's speed is close to the T4's limit: each generated token reads all 3 GB of weights from GPU memory, and at about 300 GB/s that alone takes about 10 ms. The adapter is slower because vLLM computes its extra low-rank path on every token with kernels that are not tuned for the T4.

## Security

- **The visitor's token** is turned into a Modal client inside the thread that starts the GPU, and is not kept anywhere after that: not in the session, not in logs (a filter redacts anything shaped like a Modal token), not in error responses.
- **Each GPU gets its own random vLLM API key**, so its chat endpoints reject anyone but the API server. vLLM leaves its utility endpoints (`/health`, `/metrics`, `/version`, `/tokenize`) open; they cannot generate text, and the GPU's address is random, lives only as long as the session, and is never shown to visitors.
- **The session cookie** carries only a random ID and is `HttpOnly`, `Secure` and `SameSite=Strict`.
- **No GPU outlives its use:** besides the stop request and the idle stop, Modal enforces a hard lifetime on every GPU, so even a crash of the API server cannot leave one running.

## Project structure

```
vllm-modal-chat/
├── inference/              # GPU side, runs on Modal
│   ├── config.py           # model, adapter, pinned versions, vLLM command
│   ├── image.py            # container image: Python + vLLM
│   ├── bootstrap.py        # container entry point: fetch weights, start vLLM
│   └── launcher.py         # start, wait for and stop a GPU sandbox
├── shop/                   # the store
│   ├── data/               # products.json (40 products), orders.json (10 orders)
│   └── tools.py            # tool definitions, tool code, system prompt
├── api/                    # FastAPI server
│   ├── main.py             # routes, validation, log redaction
│   ├── sessions.py         # per-visitor GPU lifecycle, idle stop
│   ├── chat.py             # streaming tool loop and metrics
│   └── settings.py         # limits from environment variables
├── scripts/
│   ├── smoke_test.py       # GPU side, end to end
│   └── api_test.py         # API, end to end (a visitor's session)
├── tests/                  # unit tests, no GPU needed
├── Dockerfile              # the API server's image
├── pyproject.toml          # dependencies (pinned), lint and test settings
└── LICENSE
```

## Getting started

**Prerequisites:** Git, Python 3.12 (macOS: `brew install python@3.12`), and a [Modal](https://modal.com) account, which is needed only for the GPU runs. No local GPU is needed: vLLM runs only on Modal.

```bash
git clone https://github.com/HardikLGupta/vllm-modal-chat.git
cd vllm-modal-chat
python3.12 -m venv .venv           # a separate environment for this project
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"            # the project plus pytest and ruff; versions pinned in pyproject.toml
python -m pytest && ruff check .   # unit tests and lint, no GPU or Modal account needed
```

The unit tests replace Modal and vLLM with fakes. They cover the vLLM command (pinned model, no key on the command line), the store's tools, the chat loop (tool calls arriving in pieces, the three-round limit, trimming, the adapter getting no tools), sessions (isolation, idle stop, stopping during startup, no token kept) and the API routes (cookie flags, no token in error responses).

## Running on a GPU

**Prepare a Modal token.** A token works like a password for your Modal account: set a monthly spending limit in Modal's settings, create a token just for testing (an ID `ak-…` and a secret `as-…`), and delete it when you are done. Save it locally once; it is stored in `~/.modal.toml`, outside the repository:

```bash
modal token set --token-id ak-... --token-secret as-...
```

A T4 costs roughly $0.60 per hour on Modal, billed per second, so each run below costs a few cents.

### Smoke test: the GPU side

```bash
python -m scripts.smoke_test --use-modal-profile     # add --gpu L4 if no T4 is available
```

It starts a T4 with vLLM and checks, directly against vLLM: that requests without the API key are rejected (and which utility endpoints stay open), that the base model and the adapter are served, multi-turn memory, the streaming metrics of each model, that each model calls the right tool, that the full tool loop answers from the tool's result, and that tool calls survive streaming. It always stops the GPU, even on errors or Ctrl+C, and writes a JSON report and vLLM's log to `.smoke/`.

### API server and API test: the whole service

Start the server in one terminal:

```bash
COOKIE_SECURE=false uvicorn api.main:app --port 8000   # COOKIE_SECURE=false only for local http
```

In a second terminal, run the API test, which plays a visitor's whole session through the API: it starts a GPU and records how long it takes to be ready, sends four chats (an order question and a product search that must each go through their tool, a multi-turn question, and a request to the adapter that must return intent JSON without tools), then stops the GPU and writes a report to `.smoke/`:

```bash
python -m scripts.api_test --use-modal-profile
```

Add `--check-idle-stop` (with the server started with `IDLE_TIMEOUT_S=60`) to wait for the idle stop instead, or `--url https://…` to test a deployed server. To explore by hand, open FastAPI's interactive page at http://localhost:8000/docs.

<details>
<summary>Watch a reply stream with curl</summary>

The token is read without echoing it, and never lands in your shell history.

```bash
read -rs TOKEN_ID; read -rs TOKEN_SECRET         # paste each and press Enter; nothing is shown
curl -s -c /tmp/shopnest-cookie -H 'Content-Type: application/json' -d @- localhost:8000/api/session <<EOF
{"token_id": "$TOKEN_ID", "token_secret": "$TOKEN_SECRET", "gpu": "T4"}
EOF
unset TOKEN_ID TOKEN_SECRET

curl -s -b /tmp/shopnest-cookie localhost:8000/api/session              # repeat until "state":"ready"

curl -N -b /tmp/shopnest-cookie -H 'Content-Type: application/json' localhost:8000/api/chat \
  -d '{"model": "qwen2.5", "messages": [{"role": "user", "content": "Where is my order ORD-1001?"}]}'

curl -s -b /tmp/shopnest-cookie -X DELETE localhost:8000/api/session    # stop the GPU
```

`-N` makes curl print each event the moment it arrives.

</details>

### In a container

The API server also runs from its Docker image, exactly as it will when deployed (requires [Docker Desktop](https://www.docker.com/products/docker-desktop/)):

```bash
docker build -t shopnest .
docker run --rm -p 8000:8000 -e COOKIE_SECURE=false shopnest
```

The API test and the curl commands above work against it unchanged. The image holds only the server's code (`inference/`, `shop/`, `api/`) and its pinned dependencies on Python 3.12, runs as an unprivileged user, and listens on the port given in `PORT` (8000 by default). Stopping the container stops every GPU it started.

**Other commands:** `python -m inference.image` builds the GPU image without starting a GPU, and `modal volume delete vllm-modal-chat-cache` removes the cached weights from your Modal account.

## Deployment

The API server runs on [Railway](https://railway.com), built from the Dockerfile. Railway has deprecated its configuration file (`railway.json`) for new services, so the settings below are made in the dashboard.

1. **New Project → Deploy from GitHub repo**, and pick this repository. Railway builds the Dockerfile and tells the server its port through `PORT`.
2. In the service's **Settings**:
   - **Healthcheck path:** `/healthz`.
   - **Draining time** (between the stop signal and the kill): **30 s**, set as the variable `RAILWAY_DEPLOYMENT_DRAINING_SECONDS=30` in the **Variables** tab. Railway's default is 0 s, which would kill the server before it can stop the visitors' GPUs on a redeploy.
   - **Serverless (app sleeping): off.** Sessions live in the server's memory, so it must not be put to sleep.
   - **Restart policy:** On Failure (the default).
3. **Networking → Generate Domain** gives the public HTTPS address.

That draining variable is the only one needed: the server's own defaults are the production values, and it holds no secrets. Every push to `main` redeploys it. To check a deployment end to end on a real GPU:

```bash
python -m scripts.api_test --url https://<your-app>.up.railway.app --use-modal-profile
```

## API

| Route | Purpose |
|---|---|
| `POST /api/session` | Start a GPU in the visitor's Modal account: `{"token_id", "token_secret", "gpu"}`. Returns at once and sets the session cookie. |
| `GET /api/session` | The state (`starting`, `ready`, `failed` or `stopped`), a message, and the seconds left before the idle stop. |
| `POST /api/chat` | `{"model": "qwen2.5" or "ecommerce", "messages": [...]}`, the whole conversation so far. Streams `text`, `tool_call`, `tool_result` and `metrics` events, then `done` (or `error`). |
| `DELETE /api/session` | Stop the GPU. |
| `GET /healthz` | Liveness check for the hosting platform. |

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `IDLE_TIMEOUT_S` | 600 | Stop a GPU after this many seconds without a chat message |
| `MAX_LIFETIME_S` | 3600 | Hard limit on a GPU's lifetime, enforced by Modal |
| `MAX_SESSIONS` | 20 | How many GPUs may be starting or running at once |
| `COOKIE_SECURE` | `true` | Set to `false` only for local testing over plain http |

## Limitations

- **Startup takes minutes**, because each visitor's GPU starts from nothing: about 1.5 minutes when the cache is warm, 4.5 minutes the first time.
- **One server process.** Sessions live in memory, so the server cannot be scaled out without sticky sessions, and a restart ends every session (their GPUs are stopped on the way down).
- **The adapter does not chat.** It was trained to turn a request into intent JSON, so it answers in JSON and gets no tools.
- **Orders are not tied to customers.** Anyone can look up any order ID; a real store would check ownership inside the tool.

## License

[MIT](LICENSE) © 2026 Hardik Gupta
