"""Streaming chat: the tool loop, and the metrics of the reply the visitor reads.

`chat_events` yields events as they happen:
    {"type": "text", "text": ...}                      a piece of the reply
    {"type": "tool_call", "name": ..., "arguments": ...}
    {"type": "tool_result", "name": ..., "result": ...}
    {"type": "metrics", ...}                           once, at the end
    {"type": "done"}
"""

import json
import time
from collections.abc import AsyncIterator

from openai import AsyncOpenAI

from inference.config import BASE_MODEL_NAME
from shop.tools import SYSTEM_PROMPT, TOOLS, run_tool

MAX_MESSAGES = 20        # conversation turns sent to the model, so a long chat stays within 4,096 tokens
MAX_TOOL_ROUNDS = 3      # after this, the model must answer in words
SAMPLING = {"temperature": 0.3, "top_p": 0.9, "max_tokens": 512}   # explicit: the model's own config overrides vLLM's


def build_messages(model: str, conversation: list[dict]) -> list[dict]:
    if model == BASE_MODEL_NAME:
        return [{"role": "system", "content": SYSTEM_PROMPT}, *conversation[-MAX_MESSAGES:]]
    return conversation[-1:]   # the adapter turns one request into intent JSON; it was not trained on chats


async def chat_events(llm: AsyncOpenAI, model: str, conversation: list[dict]) -> AsyncIterator[dict]:
    messages = build_messages(model, conversation)
    use_tools = model == BASE_MODEL_NAME          # the adapter gets no tools (it writes broken tool calls)
    start = time.monotonic()
    first_token = round_first_token = None
    tokens, tool_rounds, tool_seconds = 0, 0, 0.0

    for round_number in range(MAX_TOOL_ROUNDS + 1):
        extra = {}
        if use_tools:    # in the last round the model may no longer call tools, so it has to answer
            extra = {"tools": TOOLS, "tool_choice": "auto" if round_number < MAX_TOOL_ROUNDS else "none"}
        stream = await llm.chat.completions.create(model=model, messages=messages, stream=True,
                                                   stream_options={"include_usage": True}, **SAMPLING, **extra)
        text, calls, round_first_token = "", {}, None
        async for event in stream:
            if event.usage:
                tokens = event.usage.completion_tokens
            if not event.choices:
                continue
            delta = event.choices[0].delta
            if delta.content:
                round_first_token = round_first_token or time.monotonic()
                first_token = first_token or round_first_token
                text += delta.content
                yield {"type": "text", "text": delta.content}
            for piece in delta.tool_calls or []:         # a tool call arrives in pieces
                call = calls.setdefault(piece.index, {"id": "", "name": "", "arguments": ""})
                call["id"] = piece.id or call["id"]
                if piece.function:
                    call["name"] += piece.function.name or ""
                    call["arguments"] += piece.function.arguments or ""
        if not calls:
            break

        tool_rounds += 1
        tool_start = time.monotonic()
        messages.append({"role": "assistant", "content": text or None, "tool_calls": [
            {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
            for c in calls.values()]})
        for call in calls.values():
            yield {"type": "tool_call", "name": call["name"], "arguments": call["arguments"]}
            result = run_tool(call["name"], call["arguments"])
            yield {"type": "tool_result", "name": call["name"], "result": result}
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)})
        tool_seconds += time.monotonic() - tool_start

    yield {"type": "metrics", **reply_metrics(start, first_token, round_first_token, time.monotonic(), tokens,
                                              tool_rounds, tool_seconds)}
    yield {"type": "done"}


def reply_metrics(start, first_token, answer_first_token, end, tokens, tool_rounds, tool_seconds) -> dict:
    """TTFT is what the visitor waits before text appears (tool rounds included). Inter-token latency and
    tokens per second are measured on the final answer; `tokens` is vLLM's count for that answer."""
    metrics = {"ttft_ms": round((first_token - start) * 1000) if first_token else None,
               "inter_token_ms": None, "tokens_per_s": None, "completion_tokens": tokens,
               "tool_rounds": tool_rounds, "tool_ms": round(tool_seconds * 1000, 1),
               "total_ms": round((end - start) * 1000)}
    if answer_first_token and tokens > 1 and end > answer_first_token:
        decode = end - answer_first_token
        metrics["inter_token_ms"] = round(decode / (tokens - 1) * 1000, 1)
        metrics["tokens_per_s"] = round((tokens - 1) / decode, 1)
    return metrics
