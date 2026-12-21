#!/usr/bin/env python3
# Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
"""Output-parsing goldens for Mistral 5 (NemoChonk), from vLLM's Mistral parser (vllm/parser/mistral.py).

    CUDA_VISIBLE_DEVICES= python -I tools/nemochonk/output_golden.py MODEL_DIR [--out tests/fixtures/nemochonk]

MODEL_DIR holds tekken.json. Needs vLLM >= 0.34 (its ParserEngine-based MistralParser) and mistral_common. Each
reply is a list of pieces: a marker ([THINK], [/THINK], [TOOL_CALLS], [ARGS]) is that one special token, any other
piece is text the tokenizer encodes. vLLM parses the reply's text and ids (tools declared, tool_choice auto) into
reasoning, content and calls. Writes output_golden.json; tests/models/qwen3_5/test_mistral5_output.cpp decodes the
same pieces with src/models/qwen3_5/frontend/mistral_output.cpp and compares.

Only replies where NInfer's rules agree with vLLM's are written. The decoder deliberately differs on calls it
cannot return (mistral_output.h): vLLM returns a call cut mid-JSON with its partial arguments, an undeclared tool
name, `{}` for a call without [ARGS], and drops text after the JSON; NInfer publishes such a call as content. The
C++ test checks those rules itself.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MARKERS = {"[THINK]": 34, "[/THINK]": 35, "[TOOL_CALLS]": 9, "[ARGS]": 32}

TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}},
    {"type": "function", "function": {"name": "web_search", "parameters": {
        "type": "object", "properties": {"query": {"type": "string"}, "filters": {"type": "object"}}}}},
]

CASES = {
    "reasoning_then_answer": ["[THINK]", "Let me think: 2 + 2.", "[/THINK]", "The answer is 4."],
    "whitespace_around_markers": ["[THINK]", "\nplan\n\n", "[/THINK]", "\n\nAnswer\n"],
    "no_reasoning": ["Just an answer, no thinking."],
    "one_call": ["[THINK]", "Need the weather.", "[/THINK]", "[TOOL_CALLS]", "get_weather", "[ARGS]",
                 '{"city": "Paris", "days": 3}'],
    "call_straight_from_reasoning": ["[THINK]", "hmm", "[TOOL_CALLS]", "get_weather", "[ARGS]", '{"city": "Paris"}'],
    "answer_then_two_calls": ["[THINK]", "Both.", "[/THINK]", "Checking both.\n\n", "[TOOL_CALLS]", "get_weather",
                              "[ARGS]", '{"city": "Zürich"}', "[TOOL_CALLS]", "web_search", "[ARGS]",
                              '{"query": "日本の天気 😀", "filters": {"site": ["a.example", {"b": null}], '
                              '"strict": true, "n": 2.5}}'],
    "three_calls_no_reasoning": ["[TOOL_CALLS]", "get_weather", "[ARGS]", '{"city": "Oslo"}', "[TOOL_CALLS]",
                                 "get_weather", "[ARGS]", '{"city": "Rome"}', "[TOOL_CALLS]", "web_search", "[ARGS]",
                                 '{"query": "a \\"quoted\\" \\\\ path\\nnext"}'],
    "brace_without_args": ["[TOOL_CALLS]", 'get_weather{"city": "Lima"}'],
    "reasoning_cut_by_a_limit": ["[THINK]", "partial reas"],
    "quoted_markers_in_text": ["[THINK]", "The tag is written as [/THINK] in docs.", "[/THINK]",
                               "Write [TOOL_CALLS] literally."],
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model_dir")
    parser.add_argument("--out", default="tests/fixtures/nemochonk")
    args = parser.parse_args()

    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.parser.mistral import MistralParser
    from vllm.tokenizers.mistral import MistralTokenizer

    tokenizer = MistralTokenizer.from_pretrained(args.model_dir)
    for marker, token in MARKERS.items():
        if tokenizer.decode([token], skip_special_tokens=False) != marker:
            raise SystemExit(f"{marker} is not token {token} in this tokenizer")
    cases = []
    for name, pieces in CASES.items():
        ids: list[int] = []
        for piece in pieces:
            ids += [MARKERS[piece]] if piece in MARKERS else tokenizer.encode(piece, add_special_tokens=False)
        text = tokenizer.decode(ids, skip_special_tokens=False)
        request = ChatCompletionRequest(model="m", messages=[{"role": "user", "content": "hi"}], tools=TOOLS)
        reasoning, content, calls = MistralParser(tokenizer, None).parse(
            text, request, enable_auto_tools=True, model_output_token_ids=ids)
        cases.append({"name": name, "pieces": pieces, "ids": ids, "reasoning": reasoning or "",
                      "content": content or "",
                      "calls": [{"name": c.name, "arguments": c.arguments} for c in calls or []]})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    golden = {"source": "vllm.parser.mistral.MistralParser (vLLM 0.34), tools declared, tool_choice auto",
              "tools": TOOLS, "count": len(cases), "cases": cases}
    with open(out / "output_golden.json", "w", encoding="utf-8") as f:
        json.dump(golden, f, ensure_ascii=False, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
