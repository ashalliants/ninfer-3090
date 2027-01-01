# NInfer-3090 v0.29.0

**NInfer now comes with its own chat page, Qwen3.8-27B serves four long conversations 37% faster on an RTX 3090, and Muse Glimmer 1.5 starts with up to 772,096 tokens of context instead of 65,536.** No option was removed, but some defaults moved: see "What changed in behaviour" before you upgrade.

## What this means for you

- **You want to talk to the model without setting up an app.** Start `run.bat` or `run.sh` and the chat page opens in your browser once the model is ready. It takes pictures and text files, and a page or game the model writes runs beside the chat when you press **Preview**. Chats stay in your browser; the server stores none of them.
- **You run several agents on Qwen3.8-27B.** Four conversations of about 80K tokens each now get 226 tokens/s in total, up from 164, and a follow-up's first word takes 0.5 s instead of 0.7 s. While one agent sends a long prompt, the others keep getting words: about 8 updates a second instead of 2.
- **You use the 27B alone.** Chat goes from 131 to 145 tokens/s, code from 186 to 192, and questions after about 100K tokens are 12% faster from the new kernels alone.
- **Your sub-agents all read the same new file.** The first one reads it and the others wait for that part, instead of each reading all of it. Three requests over the same new 15.8K-token document: first word after 6.6 s on average, down from about 17 s.
- **You use Muse Glimmer 1.5.** Far longer context, faster prompts and pictures, and JSON and strict tool calls now work. The price is a slightly lossy cache format by default (below).
- **Your agent writes files through tools.** The file's text now streams as it is written, instead of arriving all at once at the end.
- **You want to know what your server did last week.** `--history FILE` keeps numbers across restarts, with a page to explore them.
- **You serve a single model through the API, one request at a time, without tools.** You change nothing, and apart from the speed you should notice nothing.

## What changed in behaviour

A comparison of every `"--flag"` in the `ninfer` and `ninfer-serve` parsers, every launcher variable, endpoint and metric name between v0.28.2 and this release found additions only. These things do behave differently:

- **The launchers open a browser.** Only when you start them from a terminal on a machine with a screen: never for a service, a container without a display or an SSH session. `NINFER_OPEN_CHAT=off` stops it. If you set an API key, the page asks for it once. `ninfer-serve` on its own does this only with `--open-chat`.
- **Glimmer's default cache is now `k8i4` instead of BF16.** It holds 2.5 times as much, with a small loss: its top choice matches the exact cache's about 97% of the time. `NINFER_KV_DTYPE=bf16` goes back, with up to 214,016 tokens of context on one request (measured before the last memory saving). Glimmer conversations saved by an older version's default are read again once.
- **Qwen3.8-27B from three requests at once reads prompts differently.** Long prompts are read in slices so that others keep moving, and short ones are read together. While somebody else is writing, a long prompt waits about 22% longer for its first word (20K tokens: 10.2 s instead of 8.4 s). A repeated greedy question can be worded differently from its first answer. `--no-prefill-layer-slices` and `--no-prefill-batch-tokens` turn these off.
- **An optional tool argument the model leaves `null` arrives as a real `null`.** It used to be the text `"null"`.
- **If the token limit cuts a streamed tool call, your client now holds part of its arguments.** Before, it got nothing. The finish reason says so (`length`, `max_tokens` or `incomplete`): don't run such a call.
- **Broken tool history gets a clear 400** that names the call, not a 500. A streamed request that times out in the queue within its first 30 seconds gets a 503 (504 on Messages), not a 200 with an error inside.
- **Prompts that carry tools are read again once after upgrading**, because tool definitions now reach the model exactly as your app sent them.
- **The request log is schema 33:** it now records whether an admin key is set, never the key. Requests nested more than 256 levels deep are refused.

## The chat page and the dashboard

- **Chat** (`/chat`): replies as they are written, with thinking folded away, tables, formulas and highlighted code. **Try again** and **Edit** keep the earlier version. PDFs are refused with a hint.
- **Preview** runs a page the model wrote in a sealed frame: it can't read your chats or key, or reach this server or the internet. Browsers have no rule against WebRTC. The preview removes it, but a page built to get round that could still send out what you type into it.
- **The dashboard** now has a small graphics card that shows each request being read and written, and two more themes.
- **What it costs:** watching a reply costs the 27B about 0.6% of its speed, the live page about 1%, and a running game about 9% (114 to 104 tokens/s), all with the browser on the same RTX 3090. **Pause animation** stops the movement.
- **History** is off by default. It keeps numbers, model names and outcomes, never prompts, replies or keys, in at most 256 MiB unless `--history-max-mib` says otherwise.
- Only Chrome was tested.

## Qwen3.8-27B on the RTX 3090

One card at 315 W, Windows, launcher settings, same weights and cache format.

| | v0.28.2 | Now |
|---|---:|---:|
| Chat, one request | 131.5 tokens/s | **145.5** |
| Code, one request | 186.1 | **192.1** |
| 4 conversations of ~80K tokens, total | 162-167 | **225-226** |
| The same, sampled with thinking | 125-127 | **172-176** |
| 8 requests, total | 436-439 | **493-494** |
| Context for two requests, shared, on a Windows desktop | 173,056 | **188,416** |

- **Where it comes from:** drafts are checked as a tree instead of a chain, and new kernels read long caches and mid-sized batches faster. The rows for several requests were measured just before the last round of changes, not on v0.28.2 itself.
- **Not everything gained:** JSON output and returning edited files didn't change with draft trees. On two particular 120K-token questions an earlier build of the new kernels was slower (95.5 against 102.1 tokens/s); over eight such questions it was 12% faster.
- **Against open-jet on the same card:** we lead most workloads and read prompts 1.4-1.6x as fast. It is about 5% ahead around 11K tokens of context. The two engines run different quantizations. [Details](https://github.com/ashalliants/ninfer-3090/blob/master/docs/performance.md#against-other-engines).

## Muse Glimmer 1.5 on the RTX 3090

| Launcher defaults, Windows desktop | v0.28.2 | Now |
|---|---:|---:|
| Context, one request | 65,536 | **772,096** |
| Context, two requests, shared | not measured | **698,368** |
| Context without drafting | 134,144 | **1,048,576**, the model's own limit |
| Reading a 15K-token prompt | 2,610 tokens/s | **2,982** |
| Encoding a 1920 x 1080 picture | 1.92 s | **1.13 s** |

- **Long prompts take time.** A 585K-token prompt took 9.8 minutes to read, and a 1,040K-token one 26.6 minutes; the follow-ups started within 0.25 s. Facts hidden in them were found 4 of 4 and 3 of 4 times. Two prompts show that it works, not how good the model is at that length.
- **Constraints now work:** JSON schema, JSON mode, grammars, choices, regex, required or named tools and strict tools. Thinking counts towards `max_tokens`, so give it room or send `"reasoning_effort": "none"`.
- **A tool called `Read.Read` or `Read.call` is understood as `Read`.**
- The faster prompts, pictures and much of the longer context build on work by [dnllln](https://github.com/dnllln) in #886. Thank you!

## Also new

- **`--admin-key`:** a second key for loading, unloading, sleeping and flushing, so that the ordinary key can only ask questions. Off unless you set it.
- **Smaller caches for the Qwen4 models:** Qwen3.8-Flash-Next, Qwen4-27B and Qwen4-35B-A3B take `--kv-dtype rk8v4` (21% smaller) and `rk4v4` (44% smaller) on the RTX 3090. Opt-in, because answer quality and speed on a real model were not measured.
- **A too-long prompt now says how long it is,** so an agent knows how much to trim.
- **Response IDs can't be guessed.**

## Also fixed

- Requests arriving together at a freshly started 27B server could wait 4-5 s although there was room (3 of 6 starts before, 0 of 12 now).
- JPEG colours were slightly off at sharp edges. They now match what models are trained on, for 1-2 ms more per small picture and about 40 ms for a 12-megapixel one. Whether answers change was not measured.
- Every decoded picture or video leaked at least 32 KiB.
- The first tool request after a start waited about two seconds; the server now prepares for it while warming up.
- The launchers' links didn't open when serving on an IPv6 address.
- Damaged model files and extreme requests are refused with a message instead of sizing memory from what they claim.

## Install and upgrade

- **Windows (RTX 3090):** unpack `ninfer-rtx3090-windows-x64-0.29.0-rtx3090.zip`, run `.\run.bat`.
- **Linux (RTX 3090):** unpack `ninfer-rtx3090-linux-x64-0.29.0-rtx3090.tar.gz`, run `./run.sh`.
- **Linux (Tesla V100):** unpack `ninfer-v100-linux-x64-0.29.0-rtx3090.tar.gz`, run `./run-v100.sh`.
- The 3090 downloads do not start on a V100, and the V100 download does not start on a 3090.
- Checksums: `SHA256SUMS-v0.29.0-{windows,linux,linux-v100}.txt`.
- Your model files stay as they are.

## The Tesla V100 archive

Built for sm_70 with CUDA 12.8. **Nothing in this release was run on a real V100.** It gets the chat page, history, admin key, tool and JSON changes. Draft trees, the larger contexts and the smaller Qwen4 caches are for the RTX 3090 and stay off. The 27B's new way of reading prompts from three requests up also applies here, and its effect on a V100 is not known; the two options above turn it off.

## Verification

All three were built from the same source with CUDA 12.8. In each, every file matches its checksum, the programs start and report 0.29.0, and the launcher's `--help` runs.

- **Windows zip** (about 1.3 GB): from an unpacked copy, with only Windows on `PATH`, `run.bat` started Qwen3.8-27B and Muse Glimmer 1.5 on an RTX 3090. Both answered a question, made a correct tool call and served the chat, dashboard and history pages. Glimmer started with 772,096 tokens of context.
- **Linux RTX 3090 tarball** (about 500 MB): under WSL, `run.sh` started Qwen3.8-27B on the same card; it answered a question and served the three pages. Glimmer was not run from this archive. The libraries it needs are the ones its README lists.
- **Linux Tesla V100 tarball** (about 400 MB): built and dependency-checked on the RTX 3090 PC. It holds sm_70 code only. Not run on a V100.
- **Not run for the release itself:** the full test suite and the real-model tests. Each change's pull request lists the tests that ran for it. The automatic opening of the chat page was not tried on a Linux desktop.

## Pull requests

#890-#922 since v0.28.2.
