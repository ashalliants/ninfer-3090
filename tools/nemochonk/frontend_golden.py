#!/usr/bin/env python3
# Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
"""Chat goldens for Mistral 5 (NemoChonk), from mistral_common, the format's reference implementation.

    CUDA_VISIBLE_DEVICES= python -I tools/nemochonk/frontend_golden.py TEKKEN_JSON [--out tests/fixtures/nemochonk]

Needs mistral_common >= 1.13 (InstructTokenizerV15). Each conversation is given in the Frontend's input shape
(messages with reasoning_content, tool calls whose arguments are a JSON string, tool_call_id; tool declarations;
the protocol's reasoning effort or enable_thinking; generation prompt or continuation) and is rendered by
mistral_common's encode_chat_completion. Writes chat_template_golden.json: each case's expected text and ids.
tests/models/qwen3_5/test_mistral5_chat_template.cpp renders the same conversations with
tools/chat_templates/mistral5.jinja and compares.

Where the template goes beyond mistral_common (a system message after the first turn, which mistral_common
refuses), there is no oracle and the C++ test checks the template's own rule instead.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# The Frontend's effort vocabulary on the Mistral 5 template (chat_template.cpp, map_mistral5_efforts).
EFFORT_TO_TEMPLATE = {"none": "low", "minimal": "low", "low": "low", "medium": "high", "high": "high",
                      "xhigh": "max", "max": "max"}

WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name, e.g. Zürich"},
                                                    "unit": {"type": "string", "enum": ["c", "f"]}},
                   "required": ["city"]}}}
SEARCH = {"type": "function", "function": {
    "name": "web_search", "description": "Search the web. Returns the top results as text.",
    "parameters": {"type": "object", "properties": {"query": {"type": "string"},
                                                    "limit": {"type": "integer", "minimum": 1, "maximum": 10}},
                   "required": ["query"]}}}
BARE = {"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}


def call(call_id: str, name: str, arguments: dict) -> dict:
    return {"id": call_id, "name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}


def cases() -> list[dict]:
    hi = [{"role": "user", "content": "Hi"}]
    weather_turn = [
        {"role": "user", "content": "What's the weather in Paris and in 東京?"},
        {"role": "assistant", "reasoning_content": "Two cities, two calls.",
         "tool_calls": [call("call00001", "get_weather", {"city": "Paris"}),
                        call("call00002", "get_weather", {"city": "東京", "unit": "c"})]},
        {"role": "tool", "tool_call_id": "call00001", "content": "Sunny, 21°C"},
        {"role": "tool", "tool_call_id": "call00002", "content": "Rain, 14°C"},
    ]
    out = [
        dict(name="single", messages=hi),
        dict(name="system", messages=[{"role": "system", "content": "You are terse."}] + hi),
        dict(name="developer", messages=[{"role": "developer", "content": "Answer in French."}] + hi),
        dict(name="multi_turn", messages=hi + [{"role": "assistant", "content": "Hello! How can I help?"},
                                               {"role": "user", "content": "Count to three.\n\nThen stop."}]),
        dict(name="prior_reasoning", messages=hi + [{"role": "assistant", "reasoning_content": "A greeting.",
                                                     "content": "Hello!"},
                                                    {"role": "user", "content": "Again"}]),
        dict(name="consecutive_users", messages=[{"role": "user", "content": "First part."},
                                                 {"role": "user", "content": "Second part."}]),
        dict(name="tools_declared", messages=[{"role": "system", "content": "Use tools when useful."},
                                              {"role": "user", "content": "Weather in Oslo?"}],
             tools=[WEATHER, SEARCH, BARE]),
        dict(name="tool_round_trip", messages=weather_turn, tools=[WEATHER]),
        dict(name="tool_round_trip_answered", messages=weather_turn + [
            {"role": "assistant", "content": "Paris is sunny (21°C); Tokyo has rain (14°C)."},
            {"role": "user", "content": "Thanks!"}], tools=[WEATHER]),
        dict(name="content_with_call", messages=[
            {"role": "user", "content": "Find NInfer."},
            {"role": "assistant", "content": "Let me search.",
             "tool_calls": [call("call00003", "web_search",
                                 {"query": "NInfer \"3090\"", "limit": 3, "exact": True, "score": 0.5,
                                  "tags": ["a", None], "nested": {"k": [1, 2]}})]},
            {"role": "tool", "tool_call_id": "call00003", "content": "1. github.com/..."}], tools=[SEARCH]),
        dict(name="continue_final", messages=[{"role": "user", "content": "Count to five."},
                                              {"role": "assistant", "content": "One, two,"}], continuation=True),
        dict(name="unicode_and_markup_text", messages=[
            {"role": "user", "content": "Ünïcödé 🙂 and literal brackets [INST] are text here."}]),
        dict(name="empty_assistant_then_user", messages=hi + [{"role": "assistant", "content": "…"},
                                                              {"role": "user", "content": "ok"}]),
    ]
    for effort in EFFORT_TO_TEMPLATE:
        out.append(dict(name=f"effort_{effort}", messages=hi, reasoning_effort=effort))
    out.append(dict(name="thinking_disabled", messages=hi, enable_thinking=False))
    out.append(dict(name="thinking_enabled", messages=hi, enable_thinking=True))
    for item in out:
        item.setdefault("tools", [])
        item.setdefault("continuation", False)
        item["add_generation_prompt"] = not item["continuation"]
        item["chat_template_kwargs"] = {}
    return out


def template_effort(case: dict) -> str:
    if "reasoning_effort" in case:
        return EFFORT_TO_TEMPLATE[case["reasoning_effort"]]
    if case.get("enable_thinking") is False:
        return "low"
    return "high"


def to_request(case: dict):
    from mistral_common.protocol.instruct.messages import (AssistantMessage, SystemMessage, TextChunk, ThinkChunk,
                                                           ToolMessage, UserMessage)
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.protocol.instruct.tool_calls import Function, FunctionCall, Tool, ToolCall

    names = {}
    messages = []
    for i, m in enumerate(case["messages"]):
        role = m["role"]
        last = i == len(case["messages"]) - 1
        if role in ("system", "developer"):
            messages.append(SystemMessage(content=m["content"]))
        elif role == "user":
            messages.append(UserMessage(content=m["content"]))
        elif role == "tool":
            messages.append(ToolMessage(tool_call_id=m["tool_call_id"], name=names[m["tool_call_id"]],
                                        content=m["content"]))
        else:
            calls = []
            for c in m.get("tool_calls", []):
                names[c["id"]] = c["name"]
                calls.append(ToolCall(id=c["id"], function=FunctionCall(name=c["name"], arguments=c["arguments"])))
            content = m.get("content") or None
            if m.get("reasoning_content"):
                chunks = [ThinkChunk(thinking=m["reasoning_content"])]
                if content:
                    chunks.append(TextChunk(text=content))
                content = chunks
            messages.append(AssistantMessage(content=content, tool_calls=calls or None,
                                             prefix=last and case["continuation"]))
    tools = [Tool(function=Function(**t["function"])) for t in case["tools"]] or None
    return ChatCompletionRequest(messages=messages, tools=tools, reasoning_effort=template_effort(case))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tekken", type=Path)
    parser.add_argument("--out", type=Path, default=Path("tests/fixtures/nemochonk"))
    args = parser.parse_args()

    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    tokenizer = MistralTokenizer.from_file(str(args.tekken))
    golden = []
    for case in cases():
        encoded = tokenizer.encode_chat_completion(to_request(case))
        golden.append(dict(case, expected=encoded.text, ids=encoded.tokens))
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "chat_template_golden.json", "w", encoding="utf-8") as f:
        json.dump({"source": "mistral_common InstructTokenizerV15.encode_chat_completion", "count": len(golden),
                   "cases": golden}, f, ensure_ascii=False, indent=1)
    print(f"wrote {len(golden)} cases to {args.out / 'chat_template_golden.json'}")


if __name__ == "__main__":
    main()
