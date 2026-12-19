# Muse Glimmer 1.5

## Frontend

Muse Glimmer is served through the `qwen3_5` frontend (`src/models/qwen3_5/frontend/`). The frontend
knows it is serving Glimmer from `FrontendOptions::architecture == Architecture::Glimmer`, the same way
Dsv4 is recognised. Model integration must set that field, set `vision_enabled = false` (the checkpoint
ships `processor_config.json`, not `preprocessor_config.json`), and copy the checkpoint's
`chat_template.jinja` into the artifact unchanged. Two things key off the files themselves instead:

- the reasoning-effort vocabulary keys off the template text ("Expected one of: low, medium, high, xhigh.");
- the tokenizer loads as the Inkling-2 pipeline (the split regex and ByteLevel setup are the same).

### Tokenizer

- The vocabulary has 202,048 ids. Ids from 200000 up are the 2,048 special added tokens.
- The control tokens are found by their text, and loading fails if one is missing:
  - `<|start|>` 200022 and `<|message|>` 200023;
  - `<|eom|>` 200007, which ends a message;
  - `<|eot|>` 200008, which ends a turn;
  - `<|end_of_text|>` 200001.
- The stop ids come from generation_config: `[200001, 200008]`. `<|eom|>` is not a stop.
- tokenizer.json's `TemplateProcessing` post-processor (prepend `<|begin_of_text|>`) is accepted and not
  run. The chat template writes the BOS itself, so a raw `/v1/completions` prompt gets no BOS.
- transformers 5 wrote no `added_tokens_decoder` into tokenizer_config.json. In that case the
  `added_tokens` in tokenizer.json are the whole set.
- Sampling defaults are temperature 1.0, top_p 0.95, top_k 64, in both reasoning modes.

### Prompt rendering

The vendored Jinja engine renders the stock template byte for byte, as transformers'
`apply_chat_template` does. That needed two engine additions in `third_party/llama-jinja`:

- the unparenthesised test argument with the `sameas` test (`x is not sameas false`);
- the `unique` filter, including `case_sensitive`.

Effort mapping:

| Request | Template's `reasoning_effort` |
| --- | --- |
| `none`, `minimal` | `low` |
| `low`, `medium`, `high`, `xhigh` | the same value |
| `max` | `xhigh` |
| thinking disabled, no effort given | `low` |
| nothing given | the template's default (`xhigh`, "Reasoning strength: 512.") |

- `Current date` comes from `strftime_now` (local time) unless `chat_template_kwargs.current_date` is set.
- Prior reasoning is always rendered. A reply passed back as `reasoning_content` + `content` renders
  exactly as it was generated, so the prefix cache hits.
- Commentary does not round-trip: the model's commentary is returned joined with the answer, and the
  template renders history content as one `to=user` message.
- Prompt layout reads the `<|start|>role ...<|message|>...<|eom|>/<|eot|>` messages for cache and
  execution boundaries.
- A prompt ending in `<|start|>assistant`, or inside an open `to=self` message, starts in reasoning.
  A continued `to=user` answer does not.

### Output

`GlimmerOutputDecoder` (`glimmer_output.h`) turns the generated tokens into channels. Every message is
`<|start|>assistant to=RECIPIENT<|message|>BODY` closed by `<|eom|>` or `<|eot|>`. Header bytes never
reach the client.

| Recipient | Goes to |
| --- | --- |
| `self` | reasoning |
| `user`, `commentary` | content |
| any other name, with tools enabled | a tool call |
| any other name, with `tool_choice: none` or no tools | content text |

- Consecutive messages on the same channel are joined by a blank line.
- A tool body (`<atem:function_calls><atem:invoke name=..><atem:parameter name=..>v</atem:parameter>`)
  becomes `tool_calls` with JSON arguments:
  - a declared string parameter keeps its raw text;
  - another declared type is parsed as JSON, and a value that does not parse is kept as a string and
    counted as a mismatch;
  - an undeclared value is JSON when it parses, else a string, as the checkpoint's `response_template` does;
  - several invokes per message, and several tool messages, are allowed.
- A tool body that does not parse is published as content text and gets a fallback reason. Causes:
  - an undeclared tool;
  - broken XML;
  - trailing text;
  - a call cut off by the output limit.
- `<|eot|>` (or `<|end_of_text|>`) ends the request. `<|eom|>` only closes a message.
- A round may cross any number of channel changes. `PublishedOutput` holds a list of deltas rather than two.

### Not supported

- **Constrained output.** JSON-schema and grammar constraints are refused. So are required or named
  `tool_choice`, `parallel_tool_calls: false` and strict tools. The grammar engine works on the
  vocabulary's text, and Glimmer's message framing is made of special tokens that have no text.
  The server's default "basic" tool protection is downgraded to free generation, with calls checked
  after parsing.
- **Thinking budget and loop guard.** Glimmer has no early-close control sequence, so neither is enforced.
- **Namespace tools.** The template renders `type: namespace` tools, but the server flattens Responses
  namespaces to `ns__fn` before the frontend sees them.

### Tests

- `ninfer_glimmer_tokenizer_test`:
  - a synthetic tokenizer;
  - the real files when `NINFER_GLIMMER_TOKENIZER_DIR` is set, checking encode, decode and chat ids
    against transformers.
- `ninfer_glimmer_chat_template_test`: 23 conversations rendered byte for byte against transformers.
- `ninfer_glimmer_output_test`:
  - channels, tool calls and fallbacks;
  - streaming in rounds;
  - stops and limits;
  - discarded previews;
  - agreement with the checkpoint's response parser.

All three are host-only, `cpu`-labelled tests. Their goldens come from
`tools/glimmer/frontend_golden.py <checkpoint dir>` and are stored in `tests/fixtures/glimmer/`.
