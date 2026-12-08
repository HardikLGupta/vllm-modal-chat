"""The chat tool loop, against a fake vLLM that streams scripted replies."""

import asyncio
from types import SimpleNamespace as NS

from api.chat import MAX_MESSAGES, MAX_TOOL_ROUNDS, chat_events
from inference.config import BASE_MODEL_NAME
from shop.tools import SYSTEM_PROMPT


def text(content):
    return NS(choices=[NS(delta=NS(content=content, tool_calls=None))], usage=None)


def tool_call(name, arguments):
    piece = NS(index=0, id="call-1", function=NS(name=name, arguments=arguments))
    return NS(choices=[NS(delta=NS(content=None, tool_calls=[piece]))], usage=None)


def usage(tokens):
    return NS(choices=[], usage=NS(completion_tokens=tokens))


class FakeLLM:
    """Plays one scripted stream per request and remembers what each request asked for."""

    def __init__(self, *rounds):
        self.rounds, self.requests = list(rounds), []
        self.chat = NS(completions=NS(create=self.create))

    async def create(self, **request):
        self.requests.append(request)
        chunks = self.rounds.pop(0)

        async def stream():
            for chunk in chunks:
                yield chunk
        return stream()

    async def close(self):
        pass


def run(llm, model, conversation):
    async def collect():
        return [event async for event in chat_events(llm, model, conversation)]
    return asyncio.run(collect())


QUESTION = [{"role": "user", "content": "Where is ORD-1001?"}]


def test_plain_answer_streams_text_then_metrics():
    llm = FakeLLM([text("Hello"), text(" there"), usage(3)])
    events = run(llm, BASE_MODEL_NAME, QUESTION)
    assert [e["type"] for e in events] == ["text", "text", "metrics", "done"]
    assert llm.requests[0]["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert events[2]["completion_tokens"] == 3 and events[2]["tool_rounds"] == 0


def test_tool_loop_runs_the_tool_and_sends_the_result_back():
    llm = FakeLLM([tool_call("get_order_status", '{"order_id": '), tool_call("", '"ORD-1001"}'), usage(12)],
                  [text("It shipped via BlueDart."), usage(6)])
    events = run(llm, BASE_MODEL_NAME, QUESTION)
    assert [e["type"] for e in events] == ["tool_call", "tool_result", "text", "metrics", "done"]
    assert events[0]["arguments"] == '{"order_id": "ORD-1001"}'          # the pieces were joined
    assert events[1]["result"]["carrier"] == "BlueDart"
    tool_message = llm.requests[1]["messages"][-1]
    assert tool_message["role"] == "tool" and "BlueDart" in tool_message["content"]
    assert events[3]["tool_rounds"] == 1


def test_after_max_tool_rounds_the_model_must_answer():
    keep_calling = [tool_call("get_order_status", '{"order_id": "ORD-1001"}'), usage(10)]
    llm = FakeLLM(*[keep_calling] * MAX_TOOL_ROUNDS, [text("Done."), usage(2)])
    run(llm, BASE_MODEL_NAME, QUESTION)
    assert len(llm.requests) == MAX_TOOL_ROUNDS + 1
    assert llm.requests[-1]["tool_choice"] == "none"


def test_adapter_gets_only_the_last_message_and_no_tools():
    llm = FakeLLM([text('{"intent": "track_order"}'), usage(8)])
    conversation = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}, *QUESTION]
    run(llm, "ecommerce", conversation)
    assert llm.requests[0]["messages"] == QUESTION and "tools" not in llm.requests[0]


def test_long_conversations_are_trimmed():
    conversation = [{"role": "user", "content": f"message {i}"} for i in range(MAX_MESSAGES + 10)]
    llm = FakeLLM([text("ok"), usage(1)])
    run(llm, BASE_MODEL_NAME, conversation)
    sent = llm.requests[0]["messages"]
    assert len(sent) == MAX_MESSAGES + 1 and sent[-1] == conversation[-1]     # system prompt + last 20
