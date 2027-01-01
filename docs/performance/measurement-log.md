# Measurement log

Every dated benchmark, experiment and rejected idea, with its method and conditions. **To look up a speed, use the
[performance page](../performance.md) instead.** Entries record what was true on their date. Later ones, and the
performance page, supersede earlier ones, and comparisons with other engines are as of the date in their heading.

> **Read the hardware label before the numbers.** This index and the per-model pages it links to
> carry measurements from two different GPUs, and they must not be read against each other:
>
> | section | hardware | measured by |
> |---|---|---|
> | [RTX 3090 (`sm_86`) findings](#rtx-3090-sm_86-findings--this-fork) below | RTX 3090, `sm_86`, CUDA 12.8 | this fork |
> | [Vision residency on RTX 3090](qwen3.8-27b.md#vision-residency-on-rtx-3090-groupwise-int-sm_86) | RTX 3090, `sm_86` | this fork |
> | [Ternary Bonsai 2 27B on RTX 3090](bonsai2-27b-rtx3090.md) | RTX 3090, `sm_86`, CUDA 12.8 | this fork |
> | Every per-model page under `performance/` | **RTX 5090, `sm_120a`, CUDA 13.1** | upstream |
>
> The upstream campaign is kept because it is the only corpus-scale evidence published for these
> artifact profiles, and all of its tested revisions are reachable in this fork's history. It is
> **not** a statement about how this fork performs on an RTX 3090. The two parts answer different
> questions: upstream's tables characterise the artifact profiles, and this fork's measurements
> characterise `sm_86` kernel behaviour — where upstream's inherited route boundaries were wrong by
> 12–41%.

## Qwen3.8-27B: four long conversations (RTX 3090, 2027-01-01)

Four people, or four agents, each about 80K tokens into their own conversation, are now served **37% faster**, and the gap between
sending a follow-up and its first token is a quarter to a third shorter. The output rules haven't changed: same weights, same cache format, same drafter.

One RTX 3090 at 315 W, native Windows 11, `--profile tuned --max-concurrency 4 --host-context-mib 2048`. Four users with a
different document each (68-82K tokens), six follow-up questions sent at the same moment, exactly 300 tokens per answer. Total is every
answer's tokens over the time from sending to the last token. Runs in the order before, now, now, before:

| 4 × ~80K tokens | Before | Now | |
|---|---:|---:|---:|
| Total, greedy | 162.4 / 166.5 tok/s | **224.8 / 226.2** | +37% |
| Each user, greedy | 49 / 50 tok/s | **67 / 67** | +35% |
| Mean first token of a follow-up, greedy | 0.69 / 0.68 s | **0.52 / 0.49 s** | -26% |
| Total, sampled at 0.6 with thinking | 127.3 / 125.0 tok/s | **175.5 / 171.8** | +38% |
| Mean first token, thinking | 1.56 / 1.54 s | **1.09 / 1.09 s** | -30% |
| One round of four users | 56.1-57.0 ms | 42.5-43.2 ms | -24% |

What changed:

- **Attention over a long rk4v4 cache has its own kernel.** Keys and values go from the cache to the tensor cores without passing
  through shared memory. Four users at 82K, four tokens each: 1,244 to 524 µs a layer. Under 2K keys the old kernel stays.
- **The weight kernels for 9 to 32 columns** fetch scales and high bits for several blocks at once. This is most of the gain on short prompts.
- **A follow-up turn is read in one pass.** With four lanes there was no spare device slot for its checkpoint, so each turn took
  several narrow passes. Each layer's checkpoint state now goes straight to system memory, and turns that arrive together share a pass.
  On short turns (27K tokens each, 150-token answers) this alone took the mean first token from 0.46-0.50 to 0.33 s and the total from
  247.4-252.3 to 253.9-256.8 tok/s.
- **Prompts of 17 to about 112 new tokens** use the narrow kernels in passes: 64 tokens took 121 ms, now 85 (no context).

**The published workloads**, before and now, two runs each in the order before, now, now, before:

| | Before | Now |
|---|---:|---:|
| Chat, eight prompts, one request | 137.1 / 136.9 | **145.5 / 145.4** |
| Code, six prompts, one request | 184.6 / 184.8 | **191.9 / 192.1** |
| Eight questions after 102K tokens, one request | 95.7 / 95.7 | **107.1 / 107.2** |
| Four requests (MTP3, INT8 KV), total | 336.7 / 334.8 | **355.5 / 354.1** |
| Eight requests (MTP3, INT8 KV), total | 435.9 / 439.2 | **492.5 / 494.3** |

The code figure on this page was 194.6 in November, and master measured 185 today on the same kind of run. That drop is older than this
change and hasn't been explained. The 103.4 tok/s at 120K published on 2026-12-30 came from two questions. On those same two, an earlier
build of this change gave 95.5 tok/s against 102.1, because its drafts happened to be accepted less often; each round was 4% shorter.
Eight questions are less sensitive to that.

**Against open-jet** 0.5.6 on the same card, with the settings of the [comparison below](#qwen38-27b-against-open-jet-on-the-same-rtx-3090-2026-12-31):

| | NInfer | open-jet | Ours / theirs |
|---|---:|---:|---:|
| Short prompts, greedy, mean of 4 | **170.4 / 169.9** | 155.7 / 155.7 | 1.09x |
| Short prompts, sampled with thinking, mean of 8 | **149.1 / 148.7** | 137.8 / 137.9 | 1.08x |
| Eight questions after 11K tokens | 116.1 / 115.8 | **122.0** (one run) | 0.95x |
| Eight questions after 38K tokens | 117.9 / 118.0 | **120.4** (one run) | 0.98x |
| Eight questions after 102K tokens | **107.1 / 107.2** | 100.9 (one run) | 1.06x |
| Reading an 11.6K-token prompt | **4.1 s** | 6.7 s | 1.6x |
| Reading a 38K-token prompt | **15.4 s** | 24.1 s | 1.6x |
| Four short coding prompts, total | **359-379**, mean 370 | 363-371, mean 365 | 1.01x |
| Four at 23K tokens of context each, total | **335-349** | 301-302 | 1.13x |
| Four users at 21-28K tokens, four follow-up turns, total | **270.0 / 272.6** | 211.5 / 211.2 | 1.28x |
| The same, mean first token | **0.26 / 0.27 s** | 0.83 / 0.83 s | |

- **Four users at 80K don't fit in open-jet on this card:** four slots of 90,000 tokens with its q8_0 cache ask for 14.2 GB with 7.0 GB free, and
  four of 60,000 ask for 9.8 GB.
- **The models still differ.** open-jet runs Unsloth's UD-Q4_K_XL (16.4 GiB, KLD 0.0156 to the full model), which is more precise than ours
  (14.7 GiB, 0.0288). Its q8_0 cache is more precise than our rk4v4 too.
- **While a long prompt arrives**, the other request still gets more updates from open-jet (11.0-12.2 a second against 8.3). The long prompt's first
  token comes sooner from ours (10.1 against 15.2 s).

**Is MTP3 still the right drafter for four users?** Yes. Four users, greedy, total tok/s, on a build with the new attention kernel:

| Drafter | 4 × 80K | 4 × 40K |
|---|---:|---:|
| MTP, 2 drafts | 184.3 | — |
| **MTP, 3 drafts** (the default) | **201.6** | **219.6** |
| MTP, 4 drafts | 187.6 | — |
| MTP, 5 drafts | 173.1 | — |
| DFlash2, 4 drafts | doesn't fit | 205.9 |
| DFlash2, 7 drafts | doesn't fit | 195.4 |

DFlash2's own state leaves room for 184K cached tokens at four lanes, where MTP has 328K.

- **Cost.** With batched prompt steps on, a greedy answer at three or more lanes may differ between a first run and a repeat that starts from cache,
  because a token's rounding depends on the width of the step it was read in. Lane count already had that effect. `--prefill-batch-tokens 0` turns batching off.
- **Throttling.** Sampled every second. No sample showed a thermal slowdown during a run of the new build quoted here. Two one-second samples did, both while a server of
  the old build was loading. The document questions and the open-jet comparison weren't sampled.
- **Not run:** a Tesla V100. Its kernels and tables are unchanged, but batched prompt steps are now on for the 27B from three lanes there too.

## Qwen3.8-27B against open-jet on the same RTX 3090 (2026-12-31)

open-jet's megakernel engine publishes figures above ours, so we ran both on one card with open-jet's own test client.
**Writing speed is close, with small wins on both sides. We read prompts 1.4-1.6x as fast. open-jet is ahead with four
requests at once and around 11K tokens of context.**

One RTX 3090 at 315 W, native Windows 11. Two full runs per engine for one request, in the order ours, theirs, theirs, ours.

| One request | NInfer | open-jet | Ours / theirs |
|---|---:|---:|---:|
| Short prompts, greedy, mean of 4 | **165.0 / 167.2** | 154.2 / 155.9 | 1.07x |
| Short prompts, sampled with thinking, mean of 8 | 133.7 / 132.0 | **136.8 / 137.7** | 0.97x |
| 12 questions about an 11K-token document (one run) | 108.6 | **117.5** | 0.92x |
| After 38K tokens | 108.8 / 110.3 | **111.2 / 111.8** | 0.98x |
| After 102K tokens | 97.4 / 98.3 | 97.7 / 98.1 | 1.00x |
| Reading an 11.6K-token prompt | **4.2 / 4.1 s** | 6.7 / 6.7 s | 1.6x |
| Reading a 38K-token prompt | **15.5 / 15.4 s** | 24.4 / 24.1 s | 1.6x |
| Reading a 102K-token prompt from nothing | **55.0 / 54.7 s** | 78.1 s (one run) | 1.4x |

| Four requests at once | NInfer | open-jet |
|---|---:|---:|
| Short coding prompts, all tokens over wall time | 317-354, mean 336 | **341-363, mean 352** |
| 23K tokens of context each, the same | 272-296 | **284-307** |
| A 20K-token prompt arriving while another request writes: its first token | **10.2 s** | 15.5 s |
| Updates a second the other request gets meanwhile | 8.3 | **12.0** |

- **The models differ.** Ours is this fork's Q4/Q5 mix (14.7 GiB of weights, mean KLD 0.0288 to the full model). open-jet
  ran Unsloth's UD-Q4_K_XL (16.4 GiB, KLD 0.0156), which is more precise and has more to read each round.
- **Settings.** Ours: `--profile tuned`, `--host-context-mib 1024`, and `--max-context 120000`, or `--max-context 32000
  --max-concurrency 4` with both changes of that day (the queue fix and the layer slices). The 23K-token row was measured
  without them. Theirs: 7 drafts, q8_0 KV, `--exact-reuse` for one request, `--agents 4` for four.
- **Total speed is ours to compute.** open-jet's client adds up each request's own rate from its first token, which hides
  time spent waiting. By that sum we get 360-376 and open-jet 386-406.
- **Updates are not tokens.** One of our stream updates often carries several tokens, so the last row understates ours.
- **One prompt misleads.** Their client asks one question at 11.6K tokens, where open-jet led by 42%. Over 12 questions it
  leads by 8%.
- **Where their lead comes from.** We accept as many guesses (3.2 tokens a round against 3.1 on those 12 questions) but a round takes 29 ms against
  26. open-jet stops drafting when its drafter is unsure and checks about 4 guesses, where we check 7. Checking fewer every
  round doesn't help us: 3, 4, 5 and 6 drafts gave 98, 104, 112 and 110 tok/s on the same questions.
- **Their published figures** were taken at 480 W (423.7 for four requests, on another quant), so this run neither confirms
  nor refutes them.
- **Not checked:** clock-throttle reasons weren't sampled. The card read 57-77 °C at the start and end of runs, at 1,500-1,650 MHz
  when warm, for both engines.

## Qwen3.8-27B: a long prompt beside other requests (RTX 3090, 2026-12-31)

From three requests at once, the 27B's `tuned` profile now reads long prompts in eight layer slices, and the other
requests write between slices. A 20K-token prompt arriving while another request writes:

| | Without slices | Now |
|---|---:|---:|
| Updates a second the other request gets | 1.7-1.8 | **8.3-8.4** |
| The long prompt's first token | **8.3-8.5 s** | 10.2 s |
| Four short prompts at once, total | 298-348, mean 333 | 333-347, mean 340 |

The cost is the long prompt's own wait, 22% longer, and only while another request is writing.

**Slices now scale with the step.** Before, a 30-token chat prompt was cut into as many slices as a full 2,048-token chunk,
with a round of the other requests after each. That cost a burst of four short prompts about 13% of its total speed (283
tok/s against 325, two runs of two rounds each). A shorter step now gets proportionally fewer slices, and a short prompt runs whole.

One RTX 3090 at 315 W, native Windows 11, `--profile tuned --max-context 32000 --max-concurrency 4 --host-context-mib 1024`,
`--prefill-layer-slices 0` against `8`, four runs each in the order A B B A B A A B. The short-prompt row is each run's second
round: the first was disturbed in both arms by a queueing bug fixed separately.

## Qwen3.8-27B: three requests over the same new document (RTX 3090, 2026-12-30)

Requests that arrive together and start with the same new document now read it once
([how it works](../serving.md#several-requests-over-the-same-new-document)). Before, each read it in full unless the shared part
ended at a planned boundary, such as the end of the system prompt.

One RTX 3090 at 315 W, native Windows 11, `--spec mtp --draft-tokens 3 --lm-head-draft --kv-dtype rk4v4 --gdn-state-fp16
--prefill-cublas --prefill-chunk 2048 --max-context 131072 --kv-capacity 131072 --max-concurrency 4 --host-context-mib 8192`. Three requests sent at
once, each a cached 3.9K-token system prompt, the same new document and its own question. Servers ran in the order before, after,
after, before; both runs are shown.

| New document | Mean first token, before | now | Last first token, before | now |
|---|---:|---:|---:|---:|
| 4.0K tokens | 4.4 / 4.5 s | **1.9 / 1.9 s** | 4.5 / 4.6 s | 2.0 / 2.0 s |
| 7.9K tokens | 7.7 / 7.1 s | **3.4 / 3.4 s** | 9.0 / 9.2 s | 3.6 / 3.6 s |
| 15.8K tokens | 17.0 / 16.6 s | **6.6 / 6.6 s** | 18.6 / 18.8 s | 6.8 / 6.9 s |

- **All four bursts** (the 7.9K size ran twice): 41.6 and 42.1 s before, 16.4 and 16.7 s now; 106,719 prompt tokens read
  before, 36,127 now.
- **Nothing shared:** one request alone waits 3.0 s for its first token either way. A burst that shares only the system prompt does the
  same reading and finishes within 5% either way (7.4 / 7.5 s before, 7.2 / 7.1 s now), but its mean first token moved with the order the
  requests were admitted in: 4.7 / 4.8 s before, 5.1 / 5.3 s now. Six such bursts in a separate run, on an earlier build of the change
  and without the document bursts before them, averaged 4.80 / 4.89 s before and 4.79 / 5.05 s after.
- **Text.** Greedy answers were identical in all four runs for 16 of 17 requests. A prompt read in different steps rounds slightly
  differently, as with any cached prefix.

**Many users at once.** `tools/bench/run_hosted_workload.py --preset bursty-32 --tenants 16 --duration-s 300`, with `--max-context 262144
--kv-capacity 262144 --max-concurrency 8` and the other flags as above. One run each, on a saturated server, so read the times as indicative:

| | Before | Now |
|---|---:|---:|
| Prompt tokens read by the 15 fan-out requests | 127,779 | **47,645** |
| Their first token, median / mean | 31.2 / 31.2 s | 25.6 / 31.1 s |
| Every request's first token, median / mean | 30.2 / 36.0 s | **23.8 / 31.4 s** |
| Every request's first token, 95th percentile | 78.5 s | 79.2 s |

- **Repeats:** one of the 15 still read a document that one of its siblings read; an earlier build, which did not look at requests stuck
  behind a slow one in the queue, had three.
- **Spread between sessions:** the same pair with that earlier build, on the same day, ran faster on both sides: every request's first token went from
  a median of 19.2 s to 10.3 s, and the fan-out requests' mean from 24.8 s to 19.5 s. Trust the token counts more than the times.

**Throttling:** mostly the power cap. Some 2 s samples showed the software thermal flag: two in the second "now" burst run, one in the second
"before" burst run, and two (before) and three (now) in the many-user runs.

## DFlash2 graph memory: several times the context with several lanes (RTX 3090, 2026-12-30)

DFlash2 replays its rounds from recorded CUDA graphs, and the memory plan sets room aside for them before it sizes the
context. It charged up to 192 MiB for every graph class of every lane, to cover driver storage the classes in fact share.
The plan now charges 16 MiB a class and 512 MiB once, or the old figure where that is lower.

What the graphs really take, as this process's own device memory (DXGI) before and after every capture:

| Setup | Reserved before | Used |
|---|---:|---:|
| Qwen3.8-27B, one lane, 16K / 172K context | 704 / 928 MiB | 64 / 78 MiB |
| Two lanes, 16K / 131K | 1,408 / 1,856 | 128 / 154 |
| Four lanes, 16K | 2,576 | 194 |
| Muse Glimmer 1.5, one lane 32K / two lanes 131K | 1,288 / 3,256 | 124 / 252 |

A class costs 6 to 10 MiB at any context, batch and KV format, and requests on one to four lanes added nothing afterwards.

The largest context `--fit-context` starts with, native Windows 11 with 1.3 to 1.6 GiB held by the desktop, tuned DFlash2 flags, no
Vision, no Host tier:

| Setup | Before | Now |
|---|---:|---:|
| Qwen3.8-27B, `rk4v4`, one lane | 209,920 | **223,232** |
| two lanes, shared | 140,288 | **196,608** |
| three lanes, shared | 78,848 | **175,104** |
| four lanes, shared | 32,768 | **153,600** |

With the launcher's own settings (`--profile tuned`, Vision and Host tier on):

| Setup | Before | Now |
|---|---:|---:|
| Muse Glimmer 1.5, one lane | 593,920 | **772,096** |
| two lanes, shared | 262,144 | **698,368** |
| four lanes, shared | 155,648 | **591,872** |
| eight lanes, shared (1,024-token prefill chunks) | 32,768 | **722,944** |
| Qwen3.8-27B, one lane | 188,416 | 188,416 (the profile's ceiling on Windows) |
| two lanes, shared | 173,056 | 188,416 (the same ceiling) |

- **Speed holds:** one 27B lane at its largest context decoded short chats at 82.8 tok/s against 83.2 (ABBA, five prompts
  of 300 tokens a start). Glimmer with one lane was the same (88, and 2,528 tok/s on a 63,204-token prompt). Eight Glimmer lanes
  gave 206 tok/s in all against 211 (ABBA, 16 chats a start, first tokens included), and the same 2,160 to 2,190 tok/s on a
  27,440-token prompt.
- **Why 512 MiB stays:** `cudaMemGetInfo` also moves when Windows cuts the process's video-memory budget. That happened
  during some captures (463 MiB, at a different graph each time) and first looked like a graph cost. Separately, one lane decoded
  3-5% slower with 385 to 425 MiB of the card free than with 466 MiB or more. A first version that kept 256 MiB ran into that.
- **Nothing spilled:** with that tighter first version, prompts filled about 90% of the pool on one, two and four 27B lanes and
  two Glimmer lanes. Shared GPU memory did not move.
- **Unchanged:** MTP (86 MiB reserved a lane, about 8 used), MoE models, DFlash and the Tesla V100, which were not measured this way
  or have little to gain.

## Qwen3.8-27B: draft trees for DFlash2 (RTX 3090, 2026-12-30)

`--draft-tree auto` now verifies the drafter's best tree of seven nodes in place of its one chain of seven
on the 27B too ([how it works](../maintainer/dflash.md#tree-verification)). The verify is as wide as
before, so a round costs about the same and keeps more drafts. It helps most where the drafter is unsure; where the
chain already keeps most of its drafts there is little left to gain.

| Prompts, one request | Chain | Tree | Change | Tokens per round |
|---|---:|---:|---:|---:|
| Two questions after 120,000 tokens of this repository's docs, 512 tokens each | 90.9 tok/s | **103.4 tok/s** | +13.6% | 3.38 → 3.88 |
| Eight short chat prompts, 512 tokens each | 98.5 tok/s | **109.2 tok/s** | +10.8% | 2.96 → 3.27 |
| Four questions after 22,000 tokens of source, 512 tokens each | 96.2 tok/s | **105.1 tok/s** | +9.3% | 3.16 → 3.47 |
| syv-ai's eight chat prompts, 1,024 tokens each (the published chat figure) | 131.5 tok/s | **136.1 tok/s** | +3.5% | 3.80 → 3.93 |
| The same, 512 tokens each, temperature 1, top-p 0.8, top-k 20 | 111.0 tok/s | **114.1 tok/s** | +2.8% | 3.31 → 3.41 |
| Six code-writing prompts, 1,024 tokens each | 186.1 tok/s | 187.1 tok/s | none | 5.31 → 5.37 |
| JSON-schema answers, 24 short ones (these keep the chain) | 92.0 tok/s | 92.2 tok/s | none | 2.66 → 2.68 |
| Two files returned with an edit (mostly copy rounds) | 417.5 tok/s | 414.3 tok/s | none | 14.63 → 14.63 |

**Conditions.** RTX 3090 at 315 W, native Windows, `ninfer-serve` through `tools/bench/run_chat_decode.py`: greedy unless
stated, thinking off, one request at a time, `--spec dflash2 --draft-tokens 7 --lm-head-draft --ngram-draft-tokens 15
--kv-dtype rk4v4 --gdn-state-fp16 --prefill-cublas --prefill-chunk 4096`, against the same build with `--draft-tree off`.
Means of two alternated runs an arm (four on the short chat prompts: chain 95.4-100.7, tree 108.0-111.5); the
others' pairs agree within 2.2%. Throttle reasons were sampled every second: the power cap, and single
software-thermal samples as a server shut down between runs. The code and file prompts are not those of the
[2026-11-26 figures](#qwen38-27b-against-other-published-rtx-3090-figures-2026-11-26).

**Cost of the tree.** By kernel time (Nsight Systems, three of the chat prompts), a round gains about 0.35 ms of
some 28: 0.16 in the recurrence, 0.09 in the convolution, the rest in building the tree and moving
the accepted path. Attention costs the same per call.

**Sizing.** Offline, over 2,091 greedy rounds from 28 prompts, the chain kept 3.30 tokens a round, a tree of 7 nodes 3.56, of
15 nodes 4.07 and of 31 nodes 4.37. Wider rounds cost more than they keep: 24.1, 26.8 and 31.0 ms at 3, 7 and 12 drafts.

## Muse Glimmer 1.5: images encode in 40% less time (RTX 3090, 2026-12-30)

The vision tower's matrices had no tuned kernels and ran the general route's 32x64 tile. They now have their own table,
by [dnllln](https://github.com/dnllln) in [#886](https://github.com/ashalliants/ninfer-3090/pull/886), with tiles up to 128x128.

One RTX 3090 at 315 W, native Windows 11, `--profile tuned` (`k8i4` KV, DFlash2, overlay vision), one new image a request,
medians of three images a size:

| Image | Prompt tokens, text included | Encode, before | Encode, now | First token, before | First token, now |
|---|---:|---:|---:|---:|---:|
| 300 x 300 | 290 | 0.17 s | 0.17 s | 0.41 s | 0.42 s |
| 640 x 480 | 560 | 0.23 s | **0.19 s** | 0.65 s | 0.60 s |
| 1280 x 720 | 1,365 | 0.83 s | **0.48 s** | 1.50 s | 1.05 s |
| 1920 x 1080 | 2,860 | 1.92 s | **1.13 s** | 3.12 s | 2.18 s |
| 4000 x 3000 (scaled to 4,096 tokens) | 4,184 | 2.97 s | **1.78 s** | 4.89 s | 3.51 s |

- **"First token, now" includes that day's other Glimmer prompt changes** (the entries below). The new vision kernels alone gave
  1.17, 2.34 and 3.72 s for the three largest sizes. Encode times were within 2% either way.
- **Steady over four comparisons:** encode medians stayed within 2% from 1280 x 720 up. Greedy answers to one image of
  each size were the same text before and after.
- **Throttling:** the driver reported its software thermal flag in isolated 0.3 s samples (3 of 261 in one run, at 53-62 C), never two
  in a row where we looked. The card's target limit is 83 C.
- **Tile choice from 1,025 patches:** 64x128 with two stages and two blocks a multiprocessor measured the same as 128x128 with
  three stages and one block. 64x128 with three stages was 10-13% slower.
- **The V100 keeps the general route.** These tiles were not measured there.

## Muse Glimmer 1.5: up to 1,048,576 tokens (RTX 3090, 2026-12-30)

Glimmer was trained for 1,048,576 positions, but the engine's attention refused more than 262,144. That limit is lifted for
Glimmer's attention shape, and the launcher's ceiling is now the model's own. Setup as in the entry below, whose build is
"before":

| Context at start | Before | After |
|---|---:|---:|
| DFlash2, one request | 262,144 | **593,920** |
| No drafting, one request | 262,144 | **1,048,576** |
| DFlash2, two requests at once, shared | 262,144 | 262,144 |
| DFlash2, four, shared | 155,648 | 155,648 |

Only the first two rows were held back by the old limit; the others are what the card's memory holds.

One long prompt each: a list of numbered entries, with a code before it, a password in the middle, and questions at the end about
both, one entry a quarter of the way in and the last entry. No thermal slowdown sampled, nothing in system RAM.

| | DFlash2 | No drafting |
|---|---:|---:|
| Prompt | 585,341 tokens (44,642 entries) | 1,040,319 tokens (79,285 entries) |
| Reading it | 585.5 s (1,000 tok/s) | 1,595.1 s (652 tok/s) |
| Decode after it | 97 tok/s | 27 tok/s |
| Next turn, first token | 0.18 s | 0.24 s |
| Answers | 4 of 4 right | 3 of 4: it gave a wrong number for the entry a quarter of the way in |

Two prompts are a check that it works, not a measure of quality at that length.

**The kernels are exact there.** Every `k8i4` and BF16 route Glimmer uses, at the last of the 1,048,576 positions, passed against an FP64
reference (`ninfer_softmax_attention_glimmer_test --million`, about five minutes).

## Muse Glimmer 1.5: 262,144 tokens with drafting (RTX 3090, 2026-12-30)

39 of Glimmer's 52 layers read only the last 2,048 tokens, but the KV cache kept the whole context for all of them. Those
layers now keep a ring of recent pages, an idea from [dnllln](https://github.com/dnllln) in
[#886](https://github.com/ashalliants/ninfer-3090/pull/886). Here the ring is part of the state a checkpoint saves, so prompt
reuse still works ([design](../maintainer/glimmer-model.md#the-sliding-kv-ring)).

Native Windows 11, 315 W, about 2 GB of the card in use by the desktop, `glimmer15-vision.ninfer`, `--profile tuned` with
images on. The context the server starts with:

| | Before | After |
|---|---:|---:|
| DFlash2, one request | 157,696 | **262,144** (3.7 GiB still free) |
| DFlash2, two requests at once, shared | 83,968 | **262,144** |
| DFlash2, four, shared | 75,776 | **155,648** |
| DFlash2, eight, shared (1,024-token chunks) | 32,768 | 32,768 |
| DFlash2, one request, exact BF16 cache | 62,464 | **214,016** |
| No drafting, one request | 262,144 (2.3 GiB free) | 262,144 (6.5 GiB free) |

With eight requests, sixteen conversation states would each need a ring, which is more than the layers' plain cache takes.

**Same output.** Before and after gave the same greedy text for every request compared: 10 turns of three conversations of 2.8K to
36.7K tokens, with prompt reuse and a branch, on `k8i4` with and without drafting and on BF16; 12 requests on a two-request
server; 10 with a 32,768-token pool smaller than the conversations in it; 4 across a restart with `--context-store`; and 4 around an image.
`ninfer-perplexity --kld-write` over 6,144 tokens wrote the same file, byte for byte (1.24 GB of log-probabilities).

**Same speed.** Medians, servers in mirrored order: 3,138 against 3,145 tok/s at 4,103 tokens and 3,013 against 3,020 at 14,195.
Decode was within 1% on each of the ten drafted `k8i4` turns. A context-store folder of two conversations took 750 MB instead of 913.

**A very long prompt.** 261,882 tokens read in 164.5 s (1,592 tok/s) and decoded at 142 tok/s. The next turn reused
261,879 of them and started in 0.13 s. Asked at the end of a 167,940-token prompt for a code given at its start, it answered
correctly. One run each; no thermal slowdown was sampled in the long-prompt or mirrored runs.

## Muse Glimmer 1.5: an INT8 attention kernel for k8i4 prompts (RTX 3090, 2026-12-30)

With the `k8i4` cache, prompt chunks wider than 256 tokens expanded the keys and values to 16-bit floats and ran the BF16
attention kernel. They now run a kernel written for this cache, by [dnllln](https://github.com/dnllln) in
[#886](https://github.com/ashalliants/ninfer-3090/pull/886): it multiplies INT8 queries by the cache's INT8 keys, unpacks the
INT4 values in registers, and undoes their rotation on the output. Narrower calls, decode and draft trees are unchanged, and so
is the V100.

Setup as in the entry below, whose build is "before". No thermal slowdown sampled in these runs.

| Prompt, tok/s | Before | After |
|---|---:|---:|
| 4,453 tokens, no drafting | 2,818 | **2,900** (+2.9%) |
| 16,399 tokens, no drafting | 2,854 | **3,015** (+5.7%) |
| 4,103 tokens, DFlash2 | 3,005 | **3,094** (+3.0%) |
| 15,074 tokens, DFlash2 | 2,828 | **2,982** (+5.4%) |
| 79,125 tokens, DFlash2 | 2,036 | **2,428** (+19.3%) |

**Quality is level.** The kernel rounds queries to INT8, which the old route did not. Both columns are the `k8i4` cache,
compared with the exact BF16 cache on four texts from this repository:

| | Before | After |
|---|---:|---:|
| KLD, mean (4 chunks of 4,096 tokens, 8,188 scored, decode window 8) | 0.00621 | 0.00595 |
| KLD, median | 0.00067 | 0.00065 |
| KLD, 99th percentile | 0.069 | 0.075 |
| Same top choice | 97.44% | 97.34% |
| Perplexity over the same texts, 17,527 tokens at 8,192 context (BF16: 3.3676) | 3.3769 | 3.3757 |

## Muse Glimmer 1.5: faster prompts and more context from the Q4_K prefill route (RTX 3090, 2026-12-30)

Three changes to the cuBLAS int8 prefill route, two of them by [dnllln](https://github.com/dnllln) in
[#886](https://github.com/ashalliants/ninfer-3090/pull/886). The passes that unpack Q4_K weights and cast activations use a
block size that suits the matrix width, and the passes that store results handle four rows a thread as vectors. The
gate/up matrix now applies SwiGLU while it stores its result, so the full gate/up plane is never written. That plane was
the largest prefill buffer, and its memory goes to the KV cache.

Native Windows 11, 315 W, `glimmer15-vision.ninfer`, `--profile tuned` (`k8i4` KV, 4,096-token chunks), one request, no
prefix reuse, one output token. Medians, servers in mirrored order, no thermal slowdown sampled:

| Prompt, tok/s | Before | Block sizes and vector stores | And SwiGLU in the store |
|---|---:|---:|---:|
| 4,453 tokens, no drafting | 2,617 | | **2,814** (+7.5%) |
| 16,399 tokens, no drafting | 2,649 | | **2,870** (+8.3%) |
| 4,103 tokens, DFlash2 | 2,769 | 2,926 | **3,015** (+8.9%) |
| 15,074 tokens, DFlash2 | 2,610 | 2,755 | **2,831** (+8.4%) |
| Context, DFlash2, about 2 GB of the card in use | 142,336 | 142,336 | **157,696** |

- **Lossless.** `ninfer-perplexity --kld-write` over three 2,048-token chunks wrote the same file, byte for byte, before and
  after (Glimmer, 1.24 GB of log-probabilities). So did Qwen3.8-27B with `--prefill-cublas`, which shares the first two changes.
- **The SwiGLU step rounds gate and up to BF16 first,** as the separate pass did. #886's version skipped that rounding, which
  changed greedy text.
- **The 768-column threshold stays.** #886 lowers it to 256 on an RTX 3060. That would change which arithmetic short chunks
  use, and it was not measured here.

## Muse Glimmer 1.5: the k8i4 cache by default, and draft trees for it and for sampled requests (RTX 3090, 2026-12-30)

Tree verification took only greedy requests without penalties, on the BF16 cache. It now runs on `k8i4` too, and for sampled
and penalised requests. With that, the launcher's Glimmer profile moved from BF16 at up to 65,536 tokens to `k8i4` with the
context fitted to the card. Native Windows 11, driver defaults, 315 W, `glimmer15-vision.ninfer`, one request, DFlash2 15/7
with n-gram copies. Two servers an arm, in mirrored order; no thermal slowdown while a request ran, nothing in system RAM.

| Decode, tok/s (tokens a round) | `k8i4` chain | `k8i4` tree | BF16 tree |
|---|---:|---:|---:|
| Eight chat prompts, greedy | 100.4, 102.4 (2.64) | **111.5**, 109.7 (2.89) | 106.7, 113.0 (2.93) |
| Four 28K-token prompts, greedy, 1,024 tokens each | 113.5, 114.9 (3.13) | 128.4, **133.5** (3.61) | 130.2, 130.2 (3.56) |
| Eight chat prompts, temperature 1, 512 tokens | 117.6, 111.1 (2.94) | 119.9, **121.2** (3.09) | not run |
| Four chat prompts with penalties, two of them greedy | 106.3 | 121.1 | not run |

- **Greedy:** 9% and 15% faster than the chain, and as fast as the BF16 cache. Measured 2026-12-29.
- **Temperature 1:** 5.6% over both servers. The arms draw different text, so part of the spread is the text. The penalties
  row is one server an arm.
- **These are not the published 162.5 and 253.1 tok/s,** which are other prompts, under WSL.

The launcher's defaults (`--profile tuned`) with about 2 GB of the card in use by the desktop:

| | Context, before | Context, now | Free after start |
|---|---:|---:|---:|
| DFlash2, one lane | 65,536 | **142,336** | 1.2 GiB |
| DFlash2, eight lanes, shared | 18,432 | **32,768** | 3.5 GiB |
| No drafting, one lane | 134,144 | **262,144** (the engine's limit then) | 1.2 GiB |

The "before" figures are the earlier entries', under WSL. A 132,561-token prompt with one fact near its start was answered
correctly at DFlash2's default: reading at 1.57k tok/s, 84 s to the first token, then 111 tok/s, with the free memory
unchanged. That is one check, not a measure of long-context quality. The cache's accuracy was measured on 2026-12-23 over
18,423 tokens of text: KLD 0.00945 from the BF16 cache, 97.43% the same top choice.

## Overlay Vision and hot-embedding buffers in registered private memory (RTX 3090, 2026-12-26)

The large pinned buffers a Qwen3.8-27B server still had in `cudaHostAlloc` memory, identified by tracing each pinned
allocation to its mapping, moved to `RegisteredHostBuffer`. Setup as in the entry below. Tuned profile, 4 GiB Host
context, two server configurations, two servers a side each, in old/new/new/old and new/old/new/old order. A: four
lanes, no hot-embedding table. B: the profile unchanged (one lane, `--hot-embedding-rows 8192`).

| Shared (`rw-s`) pinned memory, MiB | A before | A after | B before | B after |
|---|---:|---:|---:|---:|
| eviction pool window mirror | 1,050 | 0 | 1,044 | 0 |
| pinned weight block (Vision tower; in B also the embedding table) | 284 | 0 | 928 | 0 |
| Vision result slots, 160 a lane | 640 | 0 | 160 | 0 |
| small round buffers, and CUDA's own (76 in a process that pins nothing) | 78 | 78 | 78 | 78 |
| total | 2,052 | 78 | 2,210 | 78 |

- **Start-up.** From weights read to engine ready, A took 6.8 and 7.0 s against 8.6 and 9.0 s. Reading the weights
  varied by more than that (67-90 s).
- **Speed: no difference, same text in every run.** A: prefill of 36,900 tokens 2,413-2,432 tok/s against 2,401-2,433;
  decode over three prompts 110.6-110.7, 139.9-140.0 and 92.4-93.9 tok/s against 109.8-110.8, 138.9-140.0 and
  93.2-94.0; time to first token with a 3,097-token image 1.98 and 2.01 s against 1.97 and 2.04 s. B: prefill
  2,537-2,561 against 2,532-2,571; decode 116.7-116.8, 213.5-213.8 and 87.9 against 116.4-117.0, 212.7-214.0 and
  87.5-88.1; the image 1.86 and 1.95 s against 1.87 and 1.87 s. Four images at once finished in 5.4 s against 5.5-5.8 s
  (A) and 7.5-7.6 s against 7.5 s (B).
- **Compaction.** Beside the idle server in A, free memory was fragmented and huge pages faulted in, for 20 s a run.
  Before, 552-2,014 sightings of the shared buffers' pages part-way through a migration in each of four runs, and
  11,472-25,146 failed migrations/s. After, no sighting in five runs, and 2,475-4,953/s (in a sixth the kernel compacted
  nothing, so it is not counted). The effect on serving speed was not measured.

## Host context cache in registered private memory (RTX 3090, 2026-12-25)

On Linux the Host context cache moved from `cudaHostAlloc` (shared `/dev/zero` pages) to private anonymous memory
registered with `cudaHostRegister`. WSL2 (kernel 6.18), 32 GB RAM, driver 621.47, 315 W, no thermal throttling.

- **Start-up.** Pinning 12 GiB inside `ninfer-serve` took 11.0 and 9.6 s against 13.0 and 14.0 s. A probe that only pins
  took 4.4-5.5 s against 9.5-14.3 s for 12 GiB, and 3.4 s against 6.3-6.9 s for 8 GiB.
- **Speed: no difference.** Qwen3.8-27B (tuned profile, 65,536 context), two servers a side in new/old/old/new order:
  prefill of 38,021 tokens 2,485-2,505 tok/s against 2,483-2,498; decode over three prompts 109.0-110.5, 205.4-209.9 and
  138.4-141.2 tok/s against 109.1-109.4, 204.6-206.8 and 137.9-138.6, same text. Median time to first token over three
  conversations taking turns: 3.89 and 3.92 s against 3.91 and 3.93 s.
- **Compaction.** With 4 GiB pinned and the rest of RAM fragmented so that the kernel compacts, pinned shared pages were
  seen part-way through a migration in five of six runs (9 to 4,838 sightings), pinned private pages in none of six.
  Failed migrations: 0-28,393/s against 0-4,230/s. Neither slowed a CPU copy out of the pinned memory here.
- **Not used: `MADV_HUGEPAGE`.** Pinning 12 GiB took 9.7 s, then 2.6 s, with about 1,050 direct-compaction stalls in the
  first run and no gain in bandwidth.

## RTX 3090 (`sm_86`): NemoChonk-Nano-95B-A7B (2026-12-22)

Mistral 5 Nano (95.2B, 6.7B active) from Mistral's own MXFP4 weights, unchanged. About 6.1 GB of dense weights
live on the card (the 1.5 GiB token embedding is in pinned RAM): 8.5 GB as BF16, of which the large matrices are coded at load as
MXFP8 or 12.5-bit BF16 without changing a value. All 44.6 GiB of routed experts are pinned in RAM and
the VRAM left over is a cache of them that the GPU runs itself: after a MoE block's router, each routed record that
is not in VRAM is copied once, straight into the place of the record least worth keeping (its RAM copy is still
there, so nothing is copied back). The router runs before the block's attention or GDP mixer, so these copies cross PCIe on
a second stream while the mixer computes. With two lanes or more the next block's router also runs a block early, on the streams as
they are then, and the records it names are copied ahead; its real run still decides what is read. A decode round is one CUDA graph with no host synchronization. With a little
less free RAM (down to about 45 GiB) some records live in VRAM only, at the same speed; with less than that
each record is in VRAM or in RAM and moves between the two (the eighth row below); with less still, the startup pins
what fits and the GPU faults the rest in from the model file as they are routed (partial residency). Below that the
experts are read through a pinned file cache.

Served through `run.bat nemochonk` (4 lanes, 32,768 tokens of context each, 2,048-token prefill chunks), native
Windows 11, driver 621.47, 315 W limit, PCIe 4.0 x16, 64 GB of RAM, the model on NVMe. Two fresh server sessions a
row; the throttle state was sampled every 2 s with no thermal flag (peak 70 C). Greedy, effort
`low`, 400-token answers to different questions:

| | 1 stream | 4 at once (total) | 4 at once (each) |
|---|---:|---:|---:|
| tokens chosen by a block scan of the logits (2026-12-22; 4,469 records in VRAM) | **62.2 tok/s** (61.7-62.2; 65.1-65.6 decode on the 400-token answer) | **105.7 tok/s** (105.3-105.7) | 26.3-26.4 |
| the same at temperature 0.7, top-p 0.95 (57.2-57.4 and 91.5-92.9 before the scan) | 62.2-62.4 (65.8 decode) | 105.9-106.1 | 26.4-26.5 |
| the next block's records copied ahead too (same day; the first row gave 59.1-59.2 and 97.8-98.0 without its scan in its ABBA) | 59.3-59.4 (62.4 decode) | 97.4-97.8 | 24.4-24.5 |
| the same without, 1.5 GiB of VRAM kept free instead of 2 (same day, ABBA with the row above) | 58.5-58.6 (61.5-61.6 decode) | 88.1-88.5 | 22.0-22.1 |
| the dense weights coded, 2 GiB kept free (same day; 4,309 in VRAM) | 58.1 (61.0-61.1 decode) | 85.5-86.2 | 21.4-21.5 |
| every expert in RAM, VRAM as their cache, copies beside the mixer, dense weights as BF16 (same day, ABBA with the row above; 3,638 in VRAM) | 50.1-50.4 (52.6-53.0 decode) | 73.1-73.4 | 18.3-18.4 |
| the same, copies after the mixer (same day; the row above gave 49.2-49.5 and 68.7-72.1 in its ABBA) | 39.0-42.4 (40.5-44.2 decode) | 62.8-63.5 | 15.7-15.9 |
| each expert in VRAM or RAM, staged misses (same day; 3,606 in VRAM) | 36.9-37.2 (38.5-38.7 decode) | 48.9-50.3 | 12.2-12.6 |
| resident, misses read in place (2026-12-21; 3,157 records in VRAM) | 32.4 (36.5 decode) | 30.3-30.5 | 7.9 |
| file-backed, 20 GiB cache (8,192 context, cache still warming) | 23.0 | 28.7 | 7.5 |

**One request at a time** (`--max-concurrency 1`, or `NINFER_CONCURRENCY=1` with the launcher) drafts with the model's MTP layer by
default, up to two tokens a round: **71 tok/s** (70.8-71.0) over eight different 400-token answers, against 64.1-64.2 with
`--spec none` (2026-12-23, two fresh sessions each, ABBA, 32,768 tokens of context, `--ram-headroom-mib 8000`, peak 71 C, no thermal flag, no VRAM spill;
later single sessions gave 70.3, and 69.2 with 49 GB of RAM free and fewer experts pinned).
The gain depends on the text and no prompt lost:

| 400-token answer | drafting (default) | `--spec none` |
|---|---:|---:|
| JSON | 86.0-86.1 (95.2-95.3 decode) | 64.3 |
| maths | 75.9-76.0 | 63.3-63.5 |
| Python code | 70.5-70.6 | 62.9-63.4 |
| code, temperature 0.7 | 69.3-69.5 | 62.7-62.9 |
| chat, temperature 0.7 | 70.4 | 66.9-67.3 |
| story | 67.3-67.9 | 65.0 |
| hash map explained | 66.5-66.6 | 62.9-63.0 |
| chat | 64.6-64.9 | 64.6 |

All eight texts, the sampled ones too, are the same with and without drafting. The layer's experts take RAM as well (46.2 GiB of
records instead of 44.6), so with too little RAM to keep the expert cache beside it the server starts without it and says so in its log. Windows decides how
much RAM it lets a process pin, and not always the same way: with 51 to 54 GB free four starts of five drafted, and one was refused
at 40.6 GiB with 11 GiB still available and ran without drafting, at 63.6 tok/s. Starting the server again can bring it back.

With several lanes drafting is off by default, because only a lone request drafts and the loaded layer leaves less VRAM for experts. With
`--spec mtp --draft-tokens 2` and four lanes (2026-12-22, two fresh sessions each, ABBA, the settings above, peak 71 C)
one stream gives **64.6 tok/s** (63.6-64.6; 67.4-68.4 decode) against 61.0-61.3 without it in the same ABBA, and four at once
98.2-98.6 in total against 102.3-102.7. At temperature 0.7: 63.1-63.3 against 61.1, and 99.0-99.9 against 104.1-104.6. The
output is the same with and without it, and since the same day a request's output no longer depends on the requests
decoded beside it.

TTFT is 0.34 s for one 36-token prompt and 0.24-0.59 s for four arriving together (0.46-0.47 and 0.66-1.4 s in the
fourth row). Greedy output matches `reference.py` (Mistral's architecture in PyTorch) for the golden capital prompt,
and all five 400-token answers were the same text in every session of the first four rows.

Coding the dense weights below the engine (`ninfer_nemochonk_decode_bench`, `--bf16` against the default, 96 rounds after 192):
one lane 19.1 to 16.5 ms a round, four lanes 55.2 to 47.5 ms, with every logit of the prefills and the 288 rounds the same bits
(`--digest`). A token reads about 2.3 GB less, and the VRAM saved holds 670 more records (182 copies a round instead of 228 for four lanes).

The cache's gain below the engine (`ninfer_nemochonk_decode_bench`, one real prompt a lane, 128 rounds after 128, `--exclusive`
against the default): one lane 23.3-23.7 to 21.4-21.6 ms a round, four lanes 71.8-72.5 to 59.0-60.8 ms. Four lanes
copy 222 records a round (742 MB; 79% of the routed records are in VRAM already), where before the copies of the
misses came with about 120 promotions and 120 demotions. Starting the copies before the mixer then took one lane from 22.5 to 19.5 ms and four from 57.8
to 54.5 (96 rounds after 96; 16 copy blocks, since with 82 or 328 the copy takes the SMs the mixer needs: 21.2-21.3 ms for one lane). (The bench leaves more VRAM to the cache than the server's 32,768-token lanes:
4,280-4,310 records. In most of these bench runs one 0.5 s sample carried the software thermal flag, at 53-58 C and full clocks.)

The figures below are the earlier placement's, which smaller machines still use. Staging the misses: below the engine (`ninfer_nemochonk_decode_bench`, real prompts, 128
rounds after 256, the same build with `--staging 0` against the default 32, ABBA), one lane went from 27.95 /
25.42 to 24.27 / 23.84 ms a round and four lanes with different questions from 105.4 / 105.8 to 74.8 / 75.5 ms
(37.9 to 53.2 tok/s in total). The pinned embedding gave the experts 449 more VRAM frames. About 30% of a
four-lane round's routed records still come from pinned RAM over PCIe; the move budget decides how many.
Below the engine (`ninfer_nemochonk_decode_bench`, one prompt per lane), 8, 64, 128 and 256 promotions a round
give 36%, 56%, 70% and 73% of routed records in VRAM and 190, 140, 108 and 117 ms a round, so 128 is the
default. One lane needs 32 to 40 a round: 18.1-18.6 ms a round (54-55 tok/s) on the capital prompt, 27 ms on a longer
explanation. At 8,192 tokens of context (more VRAM for experts) the four streams served 32.8 tok/s in total.

Partial residency, measured below the engine (one lane, 20 GiB of slots, the rest from the file): 19.3 ms a round
against 18.1 ms with every record in VRAM or RAM and 24.5 ms file-backed with the same 20 GiB cache (four lanes asking different
questions: 120 ms against 108 fully resident); 1.2 records a round come from
the file. The first row needs about 50 GiB free at startup (the
experts, the embedding and 4 GiB of headroom, `--ram-headroom-mib`), so close WSL and other large programs on a 64 GB
desktop; the second about 40. The startup logs which mode it chose and why
([nemochonk-model.md](../maintainer/nemochonk-model.md)).

## RTX 3090 (`sm_86`): Muse Glimmer 1.5, images (2026-12-24)

Glimmer reads images through the shared vision encoder, its 3.6 GiB tower in pinned host memory (`--vision-residency
overlay`, the tuned setting). One RTX 3090 at 315 W, native Windows 11, tuned settings (DFlash2, BF16 KV, 65,536
tokens of context, one lane), one new image a request, served. Three passes; the throttle state was sampled every
0.25 s and showed only idle and the power cap (peak 72 C).

| Image | Prompt tokens, text included | Encode | First token |
|---|---:|---:|---:|
| 300 x 300 | 282 | **0.17 s** (0.17-0.18) | 0.44-0.48 s |
| 640 x 480 | 552 | **0.25 s** (0.25-0.26) | 0.70-0.75 s |
| 1280 x 720 | 1,357 | **0.85 s** (0.85-0.96) | 1.58-1.74 s |
| 1920 x 1080 | 2,852 | **2.08 s** (2.08-2.16) | 3.41-3.58 s |
| 4000 x 3000 (scaled to 4,096 tokens) | 4,176 | **3.24 s** (3.24-3.28) | 5.46-5.59 s |

A repeated image comes from the prefix cache: 38 ms to the first token in a 895-token prompt. Text requests are not
slower with vision on: the same three 1,024-token answers decoded at 162-197 tok/s with it and 162-196 without.
Vision takes no context at one lane and 1,024 tokens of the shared pool at two and four (41,984 and 38,912 tokens
left); without drafting it takes 1,024 of 134,144. The tower's matrices run on the untuned BF16 route, so encode time has not been optimised.

## RTX 3090 (`sm_86`): Muse Glimmer 1.5, tree verification for DFlash2 (2026-12-21)

A greedy DFlash2 round now verifies a tree instead of a chain. The drafter scores 16 candidates at
each of 15 positions and a score for every (previous candidate, candidate) pair. The chain verified the
one path the selector walked; the round now verifies the 15 most probable nodes of that lattice, best
first, in the same 16 target columns, and accepts the longest branch the target's argmax follows
(`--draft-tree auto`, the default; [how it works](../maintainer/dflash.md#tree-verification)). Each column
attends to its ancestors only, through a 64-bit ancestor mask per column in the BF16 attention kernel,
and the accepted path's logits, hidden, drafter features and cache rows then move into the chain's
places, so acceptance and publication are unchanged. Sampled, penalised and constrained requests keep
the chain.

One RTX 3090 at its 315 W cap under WSL, BF16 KV, one request, greedy, `--spec dflash2 --draft-tokens 15
--adaptive-draft-tokens 7 --ngram-draft-tokens 15`, A B B A against `--draft-tree off` on the same binary,
throttle sampled every second (the one thermal-slowdown sample fell in the last two seconds of B2):

| | chain (A1 / A2) | tree (B1 / B2) | |
|---|---:|---:|---:|
| Chat, syv-ai's eight thinking-off prompts, 1,024 tokens | 146.0 / 145.2 tok/s | **162.5 / 162.3** | +11% |
| tokens a round (drafts accepted) | 3.66 (29%) | 4.16 (32%) | |
| Code, an ISO 8601 parser with tests, 1,536 tokens | 227.7 / 225.5 | **253.1 / 252.5** | +12% |
| Prose, a 300-word explanation | 171.4 / 170.2 | **197.9 / 197.8** | +16% |

Over 60 greedy prompts (20 each of HumanEval, GSM8K and MT-Bench, effort `high`, up to 1,024 tokens):

| | HumanEval | GSM8K | MT-Bench |
|---|---:|---:|---:|
| tokens a round, chain | 4.97 | 5.20 | 3.03 |
| tokens a round, tree | **5.58** | **5.93** | **3.41** |
| decode, chain | 187.2 tok/s | 189.2 | 118.5 |
| decode, tree | **202.4** | **208.5** | **131.3** |

Several lanes (the LRU prompt, launcher flags): four greedy lanes measured 463-476 tok/s in all
against 423-455 with the chain. Sampled requests keep the chain, so the temperature-1 figures in the
next section are unchanged (measured the same within noise at 2 and 4 lanes).

Every token is still the target's argmax for its own prefix. Text can differ from a chain run where
two candidates are tied, as it does between draft lengths (K = 7 and K = 15 chains gave the same text
on 4 of 12 prompts). The masked attention sums the same keys in another grouping. A logit dump showed
the target's top-1/top-2 gap at each of 12 first differing tokens was 0 to 0.25, in both runs: zero to
two BF16 steps at that scale, against a median gap of 4.9.

Offline, on 12,271 recorded greedy rounds at K = 15, the chain accepted 4.23 tokens a round, a 15-node
tree 4.86, 31 nodes 5.31 and 63 nodes 5.64; the best path through the whole lattice would accept 6.74.
Wider trees need a wider verify: each verify linear costs 37-44% more at 32 columns than at 16 (the
table in the next section), against 9% more tokens a round, so the tree stays at the chain's width.

## RTX 3090 (`sm_86`): Muse Glimmer 1.5, several requests at once (2026-12-20)

Glimmer now serves several requests at once, prefill and decode, through the same engine scheduler and
shared KV pool as the other models. `NINFER_CONCURRENCY=N scripts/run.sh glimmer15` (or `run.bat`) sets
the lanes. Two engine changes made it work and pay:

- **CUDA graphs at batch widths.** The attention input's split into q, k, gate and v ran as four strided
  2D copies, which `cudaGraphExecUpdate` cannot retarget, so `--max-concurrency` above 1 failed at
  startup. A small split kernel replaces them (`ggml_attn_input_split.cu`, bit-exact).
- **Verify batches of 17 to 64 columns on the small-T route.** Two or more requests verifying 8 or 16
  drafts each made batches past the route's old 16 columns. Those went to the prefill GEMM, which pads
  to 128-column tiles and so costs as much at 17 columns as at 128. The route now takes up to 64
  columns (as 32- and 64-column tiles).

| per call (us) | 16 columns | 17-128 columns before | 32 columns | 64 columns |
|---|---:|---:|---:|---:|
| FFN gate/up [39936, 6656] | 198 | 968 | 271 | 511 |
| FFN down [6656, 19968] | 112 | 640 | 160 | 265 |
| attention input [8704, 6656] | 54 | 215 | 78 | 137 |
| attention output [6656, 4096] | 38 | 134 | 52 | 92 |

A column's sums are the same at every width from 17 to 64 (`ninfer_linear_ggml_test`). Their error
against the one-column reference (2.7-3.9e-5 relative RMS) matches the 16-column band's (2.7e-5), and the
2- to 16-column calls are bit-identical to the previous kernel. The 202048-row head is not whole
128-row tiles, so above 16 columns it stays on MMQ.

Served through the launchers' defaults, under WSL at a 315 W limit, with the throttle state sampled
every second (power cap only, peak 71 C). The request is an LRU cache with tests at temperature 1.0,
top-p 0.95 and top-k 20 (the API's limit then; Meta's 64 is now the default, at a cost inside the noise:
[glimmer-model.md](../maintainer/glimmer-model.md)), effort `low`, up to 2,048
tokens, with each request tagged so none shares a prefix. Aggregate is all completion tokens over the
wall time of a wave of N requests, two waves each:

| lanes | DFlash2 (launcher default) | aggregate | per request | plain (`NINFER_SPEC=none`) | context fitted |
|---:|---|---:|---:|---:|---|
| 1 | 15/7 adaptive + n-gram copies | 322.9 tok/s decode (median of 8) | | 49.1 | 65,536 / 134,144 |
| 2 | 15/7 adaptive | 352-361 | 209-223 | 85-89 | 43,008 / 134,144 |
| 4 | 7 drafts | **443-446** | 140-142 | 162-166 | 39,936 / 133,120 |
| 8 | 7 drafts, 1,024-token prefill chunks | **483-486** | 80-82 | 257-292 | 18,432 / 132,096 |

The context is one pool shared by the lanes (`--kv-capacity` equal to the context, fitted to the
memory free at startup with `--fit-context`), so a single long request can still use all of it. At
three or more lanes the launcher drafts 7 tokens a round: 4 lanes measured 424-437 with 7 against
363-424 with 15/7, as a batch of 4 x 8 columns costs less than 4 x 16. DFlash2's per-lane graphs and
buffers grow with the lanes. On a 24 GB card 5 lanes fit beside 4,096-token prefill chunks, 6 need
2,048, and 8 fit only with 1,024 and a 16,384-token floor. From 5 lanes the launcher uses 1,024 unless
`NINFER_PREFILL_CHUNK` is set.

Prefill of simultaneous prompts (N prompts of about 3,800 tokens arriving together, one output token
each): 2.76k tok/s for one, **2.78k aggregate for four** (2.64-2.69k plain), and 1.92-1.93k for eight
at the 8-lane default's 1,024-token chunks.

## RTX 3090 (`sm_86`): Muse Glimmer 1.5 with DFlash2 (2026-12-20)

Meta's DFlash2 drafter beside the INT4 target, with these engine changes:

- a small-T Q4_K route for the verify linears (int8 tensor cores, every weight read once for all columns,
  `ggml_q4k_small_t.cu`; Glimmer's shapes only): 64-row CTAs, every stage's weights and activations
  copied into shared memory two stages ahead;
- `--adaptive-draft-tokens` opened to any narrow window below `--draft-tokens`;
- the drafter's attention-output and MLP projections at GGML Q4_K (ggml's own quantizer, byte for byte), so
  they run on the same small-T route instead of Q8;
- a prefill Q4_K GEMM at the same shapes beyond 16 columns, all but the vocabulary head (`ggml_q4k_gemm.cu`;
  its 202,048 rows are not whole 128-row tiles, so it keeps MMQ): MMQ's Q8_1 activations,
  each 32-value sub-block's sum exact in int32 and scaled once, and Glimmer's unit sub-block scales
  skipped, so the FFN gate/up runs at 105 TOP/s against MMQ's 67;
- from 768 columns, cuBLAS int8 (`w4_cublas_prefill.cu`'s rotated form): the weight materialised as
  int8 with one scale per row and the activations with one per token, both sides first multiplied
  block by block by a 256-point Hadamard transform with fixed sign flips, so one scale holds a row's
  outliers. Gate/up runs at 198 TOP/s at 4,096 columns (the GEMM 106), and the launchers prefill in
  4,096-token chunks.

One RTX 3090 at its 315 W cap under WSL, BF16 KV, one request, greedy, throttle sampled every second
(power cap only in the timed runs).

| | plain | DFlash2 15/7 + n-gram copies |
|---|---|---|
| Chat, syv-ai's eight thinking-off prompts, 1,024 tokens | **49.22** / 49.00 tok/s | **142.86** / 141.69 tok/s (28% accepted, 3.65 tokens a round) |
| Code, an ISO 8601 parser with tests, 1,536 tokens | | **218.1** / 217.9 tok/s (see below) |
| Prose, a 300-word explanation | | 171.6 / 163.7 tok/s (1,354 tokens) |
| Prefill at 4.5K / 17K (served, `--prefill-chunk 4096`) | **2.61k / 2.61k** | **2.52k / 2.55k tok/s** |
| Context, `--fit-context 32768` | 134,144 (`--vram-headroom-mib 1024`) | 65,536 |

DFlash2 flags: `--spec dflash2 --draft-tokens 15 --adaptive-draft-tokens 7 --ngram-draft-tokens 15`
(`scripts/run.sh glimmer15`). Decode figures are the build with the fused residual norms
(`ops::rmsnorm_residual_add_rmsnorm`, 2026-12-20), two passes each, interleaved with the build before it
(`tools/bench/run_chat_decode.py --reps 2`; chat 48.40 / 48.22 plain and 141.05 / 141.05 with DFlash2
before, the same tokens; code 216.1 / 215.1 in an A B B A run). The fusion's output is bit-identical.
The code prompt runs greedy, so its answer, and with it how many drafts DFlash2 gets accepted, changes whenever a route sums in another order: on this prompt 41.8% of drafts were accepted since the prefill GEMM, against 50.4% for the 235.9 tok/s measured just before it (and 47.3% one build earlier). A round costs the same; the figure moves with the answer. The prose answer also changed since the 215.8 tok/s measured earlier: it now ends at
1,354 tokens instead of running to the limit.
Prefill is the B1 arm of an A B B A run against the build with only the prefill GEMM (chunk 1024), a
prompt of docs/serving.md with one output token, each profile's own context fit, with no thermal slowdown
sampled: 1.65k / 1.60k plain before, 1.61k / 1.56k with the drafter; B2 matched B1 (2.57k-2.61k plain
over the four prompts). By chunk, plain at 65,536 tokens: 1.99k / 1.97k at 1,024, 2.33k / 2.35k at
2,048, 2.56k / 2.60k at 4,096. The chunk costs context without DFlash2: 154,624 tokens on the GEMM,
146,432 / 141,312 / 134,144 with the cuBLAS route at chunk 1,024 / 2,048 / 4,096
(`NINFER_PREFILL_CHUNK` overrides the launchers' 4,096). KLD through the prefilled half of each
`--kld-base` chunk, against the BF16 reference:

| prefill route | KLD mean | p99 | same top-1 |
|---|---:|---:|---:|
| MMQ | 0.000807 | 0.0040 | 98.04% |
| Q4_K GEMM | 0.000757 | 0.0036 | 97.26% |
| cuBLAS int8, channel equalisation (the Qwen3.8 route's form) | 0.001284 | 0.0065 | 97.46% |
| cuBLAS int8, rotated (shipped) | **0.000757** | 0.0036 | 97.26% |
Code and prose are the B arms of an A B B A run against that build (203.5 / 201.5 on code), with no
thermal slowdown sampled; acceptance is the same (1,284 and 1,293 tokens accepted on code).

The prose answer changed. The down projection now splits K three ways rather than four, so its sums run
in another order, and the greedy answer took another branch at a near-tie: its reasoning counts the
words and runs to the 1,536-token limit, text DFlash2 predicts well (the earlier build answered in 720
tokens at 107.1 / 106.9 tok/s). The figures are not comparable; the chat prompts, which average over
such changes, gained 11%.

How the speed was reached on the code prompt, 1,536 tokens, one run each (not throttle-sampled):

| step | code | prose |
|---|---|---|
| DFlash2 K = 7 + copies, dp4a verify | 92 | 82 |
| small-T verify route (first version) | 149 | 86 |
| cp.async-staged small-T route, K = 7 / 10 / 15 | 168 / 172 / 180 | 101 / 86 / 82 |
| K = 15 with an adaptive window of 7 | 194 | 104 |
| activation prefetch in the small-T route | 197 | 103 |
| drafter projections at GGML Q4_K | 204 | 107 |
| 64-row CTAs, activations staged in shared memory | 236 | 216 (another answer) |

The small-T route per call, against the dp4a route at 8 columns:

| shape | dp4a | small-T |
|---|---|---|
| gate/up [39936, 6656] | 350 us | 186 us |
| down [6656, 19968] | 352 us | 108 us |
| attention input [8704, 6656] | 100 us | 53 us |
| head [202048, 6656] | 1,635 us | 869 us |

A verify layer at 8 columns drops from 854 us to 383 us (16 columns: 413 us). Its columns agree with the
GEMV to within one BF16 rounding (0.02% of values differ). The decode-path KLD against the FP32
reference is 0.000797 at 8 and 16 columns, against 0.000791 at one (0.000765 with the down projection's
K split four ways, as before: the same sums in another order).

## RTX 3090 (`sm_86`): Muse Glimmer 1.5 at first light (2026-12-20)

Meta's 30B dense model from its INT4 QAT checkpoint (Q4_K, codes unchanged; [maintainer
doc](../maintainer/glimmer-model.md)). One RTX 3090 at its 315 W cap under WSL, BF16 KV, one request,
greedy; throttle state sampled every second through the runs, power cap only.

| | |
|---|---|
| Decode, chat | 48.13 / 47.97 tok/s (two passes): syv-ai's eight thinking-off prompts, 1,024 tokens, `tools/bench/run_chat_decode.py --spec none --kv-dtype bf16` (Glimmer maps effort `none` to `low`) |
| Prefill | 1.16k tok/s at a 4,552-token prompt (served; time to first token), on MMQ; 1.65k with the prefill GEMM above; 2.61k with the cuBLAS route at chunk 4,096 |
| Context | 134,144 tokens with `--fit-context 32768 --vram-headroom-mib 1024 --prefill-chunk 4096` (154,624 before the cuBLAS route) |
| Quality | KLD 0.000791 (p99 0.0037), 97.85% same top-1, PPL 8.2778 against 8.2729: the decode path (T = 1) against an FP32 NumPy forward of the same INT4 weights, 1,024 tokens of prose |

Decode started at 44.9 tok/s (`ninfer_bench` tg128). It reached 48.6 after two changes:

- a 256-thread `ops::rmsnorm` route for the 6656-wide rows;
- one kernel for the weightless q/k norms and the sliding layers' RoPE, which took three before.

Under WSL, the default 256 MiB `--fit-context` headroom sizes the pool to 168,960 tokens. That fills
the card past the driver's budget, and prefill falls to 265 tok/s (the lock helper's spill watch
reports 11 GiB in system RAM), so the figures above use a 1 GiB headroom.

## Tesla V100 (`sm_70`): Qwen4-35B-A3B n-gram copies beside MTP alone (2026-12-16)

`--spec mtp --ngram-draft-tokens 15` now runs copy rounds without the DFlash2 drafter (it was refused before). Greedy,
1,024 tokens, 200 W, no thermal throttling, warm servers with the n-gram table loaded into RAM, byte-identical answers
with and without copies:

| tok/s | edited Python file | edited shell script | code | story |
|---|---:|---:|---:|---:|
| Q5_K/Q6_K requant, MTP3 + copies (router flags otherwise) | **494-511** | **543-547** | 195-197 | 121 |
| Q5_K/Q6_K requant, MTP3 | 217 | 221 | 201 | 121 |
| UD-Q4_K_XL, MTP2 + copies (batch preset, one request) | **509** | **513** | 180 | 126 |
| UD-Q4_K_XL, MTP2 (batch preset, one request) | 195 | 194 | 180 | 126 |
| Flash-Next UD-IQ3_XXS, MTP3 + copies (router flags otherwise) | **76-77** | **122** | 61-62 | 49 |
| Flash-Next UD-IQ3_XXS, MTP3 | 71 | 87 | 62 | 49 |

With two requests decoding together the batch preset's rounds copy nothing, and its speed and answers were unchanged.
When the VRAM expert cache holds under 95% of the routed experts (Flash-Next) a copy round takes at most 7 tokens:
15-token rounds there ran 55 / 88 tok/s on the two edits (expert misses grow with the round's width), 3-token rounds
79 / 99. Measuring note: right after a start the n-gram table is still loading into RAM in the background, and decode
reads rows from the drive meanwhile (one run read 1,795 blocks, 1.25 s, on a 1,024-token answer); runs above waited
for it. RTX 3090 NOT RUN.

## Ternary Bonsai 2.5 verification on Volta (2026-12-22)

On an 80-SM Tesla V100 PCIe at 150 W, Ternary Bonsai 2.5 27B with MTP3 and INT8 KV
served a sorting tutorial at 84.4–88.3 tok/s at 2K (per-run medians) and 73.2–75.4 at 16K.
Two simultaneous 2K requests reached 82.4–87.0 tok/s aggregate, up from 64.7–65.6 with
`NINFER_SM70_T2_HMMA=0`. Some narrow operators slowed down, and four of six greedy outputs
changed between settings. See the [full sweep and serving conditions](../tesla-v100.md#ternary-verification-on-an-80-sm-v100).

## Tesla V100 (`sm_70`): prompt processing ported from volta-revival-35B (2026-12-16)

The `sm_70` prefill kernels and defaults of [ddominet's volta-revival-35B](https://github.com/ddominet/volta-revival-35B)
(Apache-2.0) are ported, built only for `sm_70`. Through `ninfer-serve`, one request, `NINFER_SM70_TENSOR_CORES=1`,
200 W, peak 70 C, no thermal throttling, A B B A against master, needle-recall prose (prompt tokens over time to first
token), every answer correct:

| Prefill, tok/s | port | master |
|---|---:|---:|
| Qwen4-35B-A3B, Q5_K/Q6_K-expert requant (router flags: DFlash2 K7 + n-gram 15, INT8 KV, 524,288 context, chunk 4096), 37.6K | **4,747-4,821** | 2,803-2,846 |
| the same, 72.8K / 7.9K | 4,703-4,738 / 4,725-4,726 | 2,661-2,700 / 2,742-2,967 |
| Qwen4-35B-A3B, UD-Q4_K_XL (MTP2, `--max-concurrency 8 --prefill-chunk 4096 --prefill-batch-tokens 4096`, INT8 KV, 32,768 context), 7.9K | **4,800-4,840** | 3,142-3,165 |
| the same, 28.9K | 4,830-4,839 | 2,954-2,989 |
| Qwen3.8-27B NVFP4 QAD (MTP3 + draft head, cuBLAS prefill, chunk 2048, INT8 KV, 262,144 context), 8K / 30K / 72.8K | 1,129-1,145 / 923-934 / 766-767 | 1,063-1,077 / 878-887 / 736 |
| Ternary Bonsai 2.5 27B (MTP3, chunk 2048, INT8 KV, 262,144 context), 8K / 30K / 72.8K | 1,080-1,094 / 899-907 / 746-748 | 1,017-1,033 / 856-863 / 717-718 |
| Qwen3.8-Flash-Next UD-IQ3_XXS (router flags), 8K | 900-938 | 900-938 |

The Qwen4 Q5_K/Q6_K build's first leg at 7.9K was cold (3,777-3,824) and is left out. The Qwen4 Q8_0 build was not
re-measured. Decode is unchanged to slightly better, following the drafts accepted (Qwen4 code / story / explainer:
Q5_K/Q6_K 204-205 / 118 / 159 against 193 / 117 / 144; UD-Q4_K_XL 179 / 127 / 158 against 167 / 122.5 / 145).
Quality on Qwen4-35B-A3B (the router's Q5_K/Q6_K requant): KL to an FP32-math reference (master, `NINFER_SM70_TENSOR_CORES=0`; 28 prompts, top 20
logprobs) 0.0100 against master's 0.0153; a 190-item task set (GSM8K, AIME25, tool calls) 176/190 against 175/190.
Returning an edited file is faster too: a copy round now verifies up to 15 copied tokens instead of 7 (every op on the `sm_70` verify path is column-exact to 16; `ninfer_qwen4_exp_ngram_copy_test` passes at 15 with ids identical to plain decoding). Q5_K/Q6_K, router flags (DFlash2 + MTP + n-gram copies), greedy, 1,024 tokens, A B B A: an edited Python file **437-439 tok/s** against 280-297 and an edited shell script **532-537** against 330-344, byte-identical output.
Details in [tesla-v100.md](../tesla-v100.md#qwen4-35b-a3b). RTX 3090 NOT RUN (an RTX 3090 build takes master's code).

## INT8 attention split caps on Volta (2026-12-22)

On an 80-SM V100 PCIe at 150 W, Bonsai 2.5 27B with MTP3 and INT8 KV served one sorting
tutorial request at a time. The default attention split caps gave 82.5–83.0 tok/s at 2K
(per-process medians), 70.8–71.4 at 17K and 59.2 at 45K. The largest operator
gains were at multiple rows. This experiment measured single-stream serving only.
See the [split sweep and serving comparison](../tesla-v100.md#int8-attention-split-caps-on-an-80-sm-v100).

## Qwen3.5-family frontend: follow-up questions resume at the end of the history (2026-12-16, Tesla V100)

The frontend now offers the end of the history before a final user message as a cache boundary (from
[volta-revival-35B](https://github.com/ddominet/volta-revival-35B)), so separate questions about one document,
a regenerated last message and parallel requests over one conversation resume there instead of re-reading the
whole history. Qwen3.8-27B NVFP4 QAD, router preset (MTP3, `--prefill-chunk 2048`, int8 KV, 262,144 context),
Tesla V100 at 200 W, A B B A against master: a 37.7K-token document, the assistant's "OK", then three different
questions. The second and third questions reach their first token in **0.121-0.123 s** against 42.6-42.7 s on
master; the first question is unchanged (55.9-57.1 s against 54.3-57.3 s; a CPU compile ran beside both arms).
All 12 answers correct. Qwen4-35B-A3B (Q5_K/Q6_K requant, router flags: DFlash2 + n-gram copies, `--prefill-chunk 4096`, int8 KV), the same test: follow-up questions **0.27-0.33 s** against 13.3-13.4 s, and an ordinary five-turn chat on a 23K-token document keeps master's time to first token (0.11-0.14 s against 0.10-0.12 s; Qwen4 skips a history capture that would save under 512 tokens, as the Qwen3.5 Program does). RTX 3090 NOT RUN (the change is frontend and capture selection, so it applies there too).

## Tesla V100 (`sm_70`): Qwen4-35B-A3B with Qwen's updated MTP weights (2026-12-07)

Qwen re-published the MTP drafter; `tools.convert.graft_mtp` writes it into a converted artifact in place. Greedy,
six prompts, router flags at a 65,536-token envelope, 200 W, no thermal throttling, A B B A between the drafters,
identical answers: on the Q8_0 build MTP3 alone 132.0 -> **148.4** tok/s geometric mean (+12.4%) and MTP2 132.6 ->
139.9; on the Q5_K/Q6_K-expert requant MTP3 142.7 -> **166.0** (+16.3%) and MTP2 142.8 -> 154.3. The later draft
positions improved most (MTP3, Q8_0: 0.782 / 0.617 / 0.457 -> 0.720 / 0.676 / 0.613), so the launcher's MTP-alone
default is now 3 drafts. DFlash2 + MTP is unchanged (157.2 -> 156.4, 189.1 -> 190.7). The published files (V100 Q8_0,
RTX 3090 UD-Q4_K_XL and UD-IQ4_XS) carry the new drafter since 2026-12-07; re-download to update an older copy. Details in [tesla-v100.md](../tesla-v100.md#qwen4-35b-a3b). RTX 3090 NOT
RE-MEASURED (its UD-Q4_K_XL and UD-IQ4_XS figures use the earlier drafter).

## Tesla V100 (`sm_70`): Qwen4-35B-A3B Q8_0 linears at verify widths on the tensor cores (2026-12-07)

The Q8_0 projections run on `mma.m8n8k4` from 5 columns (7 at K = 4096) to 16 instead of the dp4a GEMV, bit for
bit the GEMV in every column (`src/ops/linear/ggml/ggml_q8_hmma.cuh`). 8192 x 2048 alone: 36.3 us at 8 columns
against 42.7-47.7, 45.3 us at 16 in one pass. Serve level (Q5_K/Q6_K-expert build, router flags, greedy, A B B A,
identical answers): code 234.8-235.0 -> 238.4-238.5 tok/s, maths 215.9-216.0 -> 219.0-219.1, a Python file edit
326.3-326.4 -> 334.2-334.4, prose and the other languages +0.2-0.5%. On the Q8_0 artifact, whose experts are served from RAM, the change is within the
run-to-run spread (code 168.0-169.2 -> 169.3-169.4). Details in
[tesla-v100.md](../tesla-v100.md#qwen4-35b-a3b). RTX 3090 NOT RUN (sm_70 only; the 3090 has int8 MMA).

## Tesla V100 (`sm_70`): Qwen4-35B-A3B prefill reads its n-gram rows through the whole call (2026-12-07)

The next prefill call's n-gram rows (thousands of random 4 KiB reads from the volume) are now read on a
worker thread from the start of each call, instead of after the call had queued its forward, which left
the device idle ~110 ms at the end of most calls. Real text through `ninfer-serve`, router flags,
`NINFER_SM70_TENSOR_CORES=1`, chunk 1024, 200 W, A B B A, the same greedy replies: the Q8_0 build
prefills 24.7K tokens in 15.93-15.97 s against 17.75-18.07, 79K in 47.8-47.9 s against 52.7-53.6 and 99K
in 61.4 s against 65.4-66.2 (1.62k tok/s); the Q5_K/Q6_K-expert build 24.7K in 10.04 s against 11.25 and
8.2K in 3.55 s against 4.24. That build with `--prefill-chunk 4096 --ngram-ram-mib auto` prefills
2.83-2.90k tok/s from 9.5K to 34.5K and 2.60k at 99K (since the volta-revival-35B port, 4,747-4,821 at 37.6K;
[above](#tesla-v100-sm_70-prompt-processing-ported-from-volta-revival-35b-2026-12-16)). Details in
[tesla-v100.md](../tesla-v100.md#qwen4-35b-a3b). RTX 3090 NOT RUN.

## Tesla V100 (`sm_70`): Qwen4-35B-A3B fresh start fills the expert cache (2026-12-07)

On a slow link (the V100's x4 eGPU), the startup fills every free expert frame in the background,
including experts no saved state has seen. With no saved state, the first 16,780-token prompt took
**12.6 s** to the first token at a 100% expert hit rate, against 1 min 58 s at 7.2% before (a
Q5_K/Q6_K-expert requant whose frames hold every expert, router flags, 200 W). Warm starts are
unchanged; the published Q8_0 build was not re-measured. Details in
[tesla-v100.md](../tesla-v100.md#qwen4-35b-a3b). RTX 3090 NOT RUN (an x16 link does not take this path).

## Qwen3.5-family frontend: preparing a long chat turn (2026-12-07, CPU side)

Each turn of a long agentic chat re-sends the whole conversation, and preparing it redid the same
work every time. Ordinary-text runs of 256 bytes or more now keep their token ids (64 MiB, least
recently used out), a long conversation's two proof renders of the chat template run beside the
prompt's render, each image is hashed once per request, and a large n-gram copy index reuses the
previous request's storage. Same output as before. `ninfer_qwen3_5_frontend_prepare_bench`, a
synthetic 112K-token, 118-message coding-agent chat with 16 screenshots and Qwen4-35B-A3B's frontend
resources, on the V100 host's Ryzen 7 8845HS: `Frontend::prepare` **38-45 ms against 87-137 ms**
(tokenization 2-4 ms against 23-37), and building the n-gram index at 1,048,576 context 8 ms against
19-33. On a 144K-token text-only chat through `ninfer-serve` (Tesla V100, 200 W) the follow-ups'
TTFT moved by less than the log's 0.1 s resolution (1.3-1.5 s both ways, A B B A); the saving is
larger with images, which that run did not include.

## Tesla V100 (`sm_70`): Qwen4-35B-A3B follow-up turns without a restore (2026-12-07)

With one lane, a finished request's state stays on the GPU and the conversation's next turn continues
from it, instead of restoring its checkpoint from the host RAM tier over the x4 link. On a
144,278-token agentic chat, six follow-ups (560-840 new tokens each, 99.5-99.6% cached) reached the
first token in **0.79-0.98 s**, against 1.3-1.5 s with the restore (552-565 ms of it), A B B A, identical
replies, 200 W, no throttling; the router's Q5_K/Q6_K-expert build with its flags. Any other request
in between, or two lanes, restores as before. The same change keeps a conversation's endpoint when the
Host tier is full, releasing that conversation's own superseded checkpoints to make room: before it, 64
of 151 turns of a router agent loop (110-170K tokens, 4 GiB tier) dropped their endpoint, and each next
turn prefilled the previous reply again (9.18 s against 1.56 s). Details in
[tesla-v100.md](../tesla-v100.md#qwen4-35b-a3b). RTX 3090 NOT RUN.

## Tesla V100 (`sm_70`): Qwen4-35B-A3B from Unsloth's Q8_0 GGUF (2026-12-04)

The model's first figures, served through `ninfer-serve` at 200 W, 2026-12-04, with no thermal
throttling. Each figure is the mean of warm runs of 512 tokens at temperature 0.6, with MTP2 or MTP3 and
`--cpu-verify-misses`. MTP2 and MTP3 come from an A B B A run: MTP2 is the better default by 0.25%
on the geometric mean (with the earlier MTP weights; with Qwen's 2026-12-07 weights MTP3 is the default, see above).

| | story | code | Chinese | French | thinking |
|---|---:|---:|---:|---:|---:|
| Decode, MTP3, tok/s | 108.9 | 138.5 | 102.2 | 110.6 | **135.6** |
| Decode, MTP2, tok/s | **109.8** | **139.4** | **103.7** | **111.8** | 133.5 |

These come from 84 / 98 / 79 / 86 / 103 on the first serving build. In between, a series of
kernel changes kept 12 greedy answers identical. The largest were:
- the CPU miss-service plan returning early when every expert is cached (+2.3%);
- the fused hyper-connection mixer fitted to H = 2048;
- one launch per Q8_0 projection pair;
- an IQ4_XS draft head.

**DFlash2 beside MTP** (`--spec dflash2 --draft-model DIR --draft-tokens 7`, RadixArk's drafter; the
launcher's default when it is downloaded), A B B A against MTP2, the same conditions:

| | story | code | Chinese | French | thinking |
|---|---:|---:|---:|---:|---:|
| Decode, DFlash2, tok/s | 105.2 | **163.2** | 95.8 | 108.5 | **163.1** |
| Decode, MTP2 (same session), tok/s | **110.0** | 139.7 | **103.9** | **112.0** | 133.8 |

Geometric mean 123.8 against 119.0 (+4.0%); over 8 sampling seeds 121.8 against 117.4 (+3.7%). Greedy maths: 253.6
against 155.0 tok/s, with byte-identical answers.

**N-gram copies beside DFlash2** (`--ngram-draft-tokens 15`, the launcher's default with the drafter; 2026-12-06,
greedy, A B B A, the router's flags): returning a ~1,000-token file with one edit decodes **345.6 tok/s** against
293.2 (+18%) for a Python file and 308.9 against 239.5 (+29%) for a shell script, with byte-identical answers;
code (193.1 against 194.1) and story (111.0 against 110.9) copy almost nothing. A copy round verifies up to 7 tokens
so greedy output stays the plain decode's; see [tesla-v100.md](../tesla-v100.md#qwen4-35b-a3b).

Context reaches 1,048,576 tokens. Prefill runs at **1,269-1,342 tok/s** at 285K tokens with the FP16 tensor-core expert kernels (1,151-1,183 with them off, the same session, A B B A); 842 tok/s at 840K was measured before them and not re-measured.
Conditions, flags and what was tried without gain are in
[docs/tesla-v100.md](../tesla-v100.md#qwen4-35b-a3b) and
[the maintainer doc](../maintainer/qwen4-exp-model.md#qwen4-35b-a3b-from-unsloths-q8_0-gguf).
RTX 3090: NOT RUN.

## Tesla V100 (`sm_70`): Qwen4-35B-A3B batch labelling (2026-12-05)

The UD-Q4_K_XL build, 160 requests of a shared 190-token instruction, a unique 150-word item and a
one-word label (greedy, thinking off, the first 20 as warm-up). Flags: MTP2 with joint acceptance,
`--gdn-async-commit --shared-expert-stream --gdn-head-map --moe-precast-input`, int8 KV, a 32K
context. Run through `ninfer-serve` at 200 W with no thermal throttling:

| UD-Q4_K_XL on a Tesla V100, 160 requests | Requests/s |
|---|---:|
| **8 in flight**, `--prefill-batch-tokens 4096 --prefill-chunk 4096 --ngram-ram-mib auto` (3 runs) | **7.79-8.21** |
| 8 in flight, batched, n-gram table on disk (2 runs: cold, then in the page cache) | 6.17, 8.00 |
| 8 in flight, no batching (2 runs) | 4.82-4.85 |
| 1 in flight, the same flags (2 runs) | 5.37-5.38 |
| Qwen3.6-35B-A3B, the same job, 8 in flight (1 in flight) | 6.67 (5.85) |

Batched prefill, the sm_70 expert kernels (barrier-free warp kernels for the K-quant records) and the
n-gram table in RAM make up the gain. The 1-in-flight and no-batching rows were re-measured on 2026-12-06
with the sm_70 hyper-connection mix (5.02-5.04 and the 9.1K prompt in 3.09-3.10 s without it, the same
session); the 8-in-flight rows did not move (7.97-8.25 without it, 7.96-8.27 with it). A finish also no longer waits for its context-cache endpoint to
be written to RAM. The same server then prefilled a 9.1K-token prompt in 3.06-3.07 s (about 2,960-2,970 tok/s,
request time with 8 tokens out); since the volta-revival-35B port it prefills 4,800-4,840 tok/s at 7.9K
([above](#tesla-v100-sm_70-prompt-processing-ported-from-volta-revival-35b-2026-12-16)). Details are in [tesla-v100.md](../tesla-v100.md#qwen4-35b-a3b). RTX
3090 NOT RUN.

## Tesla V100 (`sm_70`): Qwen3.6-35B-A3B batched prefill of a burst (2026-12-01, opt-in)

`--prefill-batch-tokens N` prefills several waiting prompts as one step: each layer's projections and
FFN read their weights once for the whole burst, and only attention and the Gated DeltaNet recurrence
run per prompt. Bursts of unique chat prompts through `ninfer-serve` with the router's 35B flags and
`--prefill-batch-tokens 4096`, 32 tokens out, 200 W, three runs each, no throttling:

| Burst | Mean time to first token, off → on | p90 | Whole burst |
|---|---|---|---|
| 8 × 250 tokens | 707 → **502 ms** | 1,286 → 504 ms | 1.68 → 1.10 s |
| 8 × 1,000 tokens | 1,375 → **1,148 ms** | 2,444 → 1,519 ms | 2.77 → 2.06 s |
| 4 × 500 tokens | 498 → **456 ms** | 768 → 457 ms | 1.07 → 0.82 s |

Output matches unbatched prefill to rounding, not bit for bit (see
[serving.md](../serving.md#execution-behavior)). Off by default. RTX 3090 NOT RUN.

## RTX 3090 (`sm_86`): Inkling-2-Mini keeps its prefix cache across interleaved requests (2026-11-30)

Before this change Inkling-2 kept one prefix snapshot per slot and left the global KV rows on the device, so any other
request in between (a frontend's title task, another user) made the next turn of every conversation prefill from 0
(issue #666). The cache is now a pool in pinned host memory: the global rows are kept in shared one-chunk pages, and
the position where a prompt leaves pages another prompt already left gets an entry of its own (a system prompt shared
by many users). Details in the [maintainer spec](../maintainer/inkling2-model.md).

Workload: 5 conversations that share a system prompt of over 6,000 tokens (tool descriptions), each with its own
document (prompts of about 9,000 tokens), 4 turns each, round robin, and a short title request after every turn (as
Open WebUI sends). Greedy, 48 tokens per answer, `--max-context 65536`. Windows, RTX 3090 at 315 W, no thermal throttling in any run; master
`05367686c` against this build, run in the order master, this build, this build, master.

| One request at a time | master | this build |
|---|---:|---:|
| Whole workload (20 turns, 20 title requests) | 89.0 s, 89.0 s | **32.9 s, 33.0 s** |
| Turns 2-4: prefill / whole request (mean) | 3.72 s / 4.23 s | **0.44 s / 0.95 s** |
| First turns: prefill (mean; users 3-5 resume at the shared prompt) | 3.71 s | **2.32 s** |
| Prompt tokens reused | 0 of 180,110 | 141,312 |

With `--max-concurrency 4` (chunk 256): the whole workload 166.9 s on master and **39.2 s** with this build; turns 2-4
8.08 s per request against **0.68 s**; the same 20 answers (hash of every reply identical).

The cost is the copy of a cold prompt's new pages to the host: the first two users' first turns prefill in 3.95-3.99 s
against 3.80-3.81 s on master (about 4%). A prompt repeated after 110 s with no other traffic reused 6,144 tokens on
both builds; the losses the issue reports after idle come from requests in between. Restart survival (the context
store) is still not available for Inkling-2.

## Tesla V100 (`sm_70`): Ternary Bonsai 2.5 27B, ternary prefill on cuBLAS and decode on `dp4a` (2026-11-30)

Volta has no int8 tensor-core instructions, so every ternary (`T2_G128_FP16`) GEMM ran on emulated
m16n8k32 s8 `mma`. Prefill now dequantises each ternary matrix to FP16 (exact) and runs cuBLAS
(#659); decode, verify and draft widths run a native `dp4a` kernel (#683). Both are
contributions from [jajmangold](https://github.com/jajmangold). Tesla V100-PCIE-32GB, 200 W, CUDA
12.9, the published `bonsai2_5_27b.ninfer`, `ninfer_bench --kv-dtype int8 -r 2 --warmup 1`, no
thermal slowdown:

| | master `ff334f836` | after |
|---|---:|---:|
| Prefill 1,024 / 4,096 / 16,384 | 325 / 321 / 311 tok/s | **1,095 / 1,068 / 979** |
| Decode, plain (`-pg 2048,256`) | 34.0 | **67.6** |
| Decode, MTP3 | 85.1 | **112.8** (78% accepted, 3.32 per round) |

Quality: FP16 prefill +0.03% prefill-scored perplexity; `dp4a` decode against the emulated kernel
mean KLD 7.3e-4, same top-1 98.8%. Details in [docs/tesla-v100.md](../tesla-v100.md#ternary-bonsai-25-27b).

## Tesla V100 (`sm_70`): Qwen3.6-35B-A3B, MTP drafts by batch width (2026-11-29)

`--mtp-batch-drafts` (on by default for the 35B-A3B on this card) drafts three tokens a round for one or two
requests, one for three or four, and none from five, where a plain step still advances the MTP head. Total
decode, N different greedy chats of 256 tokens at once through `ninfer-serve` with the router's 35B flags,
200 W, two runs each:

| Requests at once | by batch width | MTP3 at every width (before) |
|---:|---:|---:|
| 1 | 251-260 | 250-259 |
| 4 | **398-411** | 316-330 |
| 8 | **435-437** | 337-348 |

A labelling job (24 passages of about 1,800 tokens, 200-token labels, 8 at once) runs 75.7-75.9 requests a
minute against 67.2-67.9 (171.6-171.8 against 135.9-138.9 with its prompts cached). Output is the same as
master at each width's setting. Every width and the method are in
[tesla-v100.md](../tesla-v100.md#qwen36-35b-a3b). RTX 3090 NOT RUN.

`--max-concurrency` now takes up to 16 for the Qwen3.5 family when rounds above eight requests draft nothing (the
35B-A3B's default on this card). Sixteen chats at once total 412-419 tok/s against 408-435 at eight, about 27 tok/s
each: every request starts at once, but the total does not grow, because the routed experts' small-batch route
costs about the same per token from eight tokens up. The router stays at eight. RTX 3090 NOT RUN.

## Tesla V100 (`sm_70`): Qwen3.8-27B NVFP4 QAD, the output head on the verify stream (2026-11-29)

The QAD's NVFP4 output head (248,320 x 5,120) ran its verify widths (3 to 8 tokens) on the A16 sliced-K kernel:
4.6 ms a call against 0.9 ms for the int8-activation `dp4a` stream at one token, 11% of an MTP3 run. Those widths now
take the stream wherever one-token decode does (`--verify-a8`, on by default on `sm_70`; inert on the RTX 3090).
Served, router settings (two lanes, INT8 KV, overlay vision, 262,144), five prompts, 400 tokens, greedy, 200 W,
A B B A against master `c043c2069`:

| Prompt | MTP3, master | MTP3, this build | DFlash2 K=7 + n-gram, master | this build |
|---|---:|---:|---:|---:|
| Code | 89.7-90.4 | **99.2** | 115.2 | **123.6** |
| JSON | 92.9-93.6 | **102.7-102.9** | 114.0 | **121.8** |
| Explanation | 66.2-66.7 | **76.8-77.0** | 63.2 | **70.1** |
| Story | 58.2-58.5 | **64.3** | 48.6 | **52.2** |
| French | 57.7-58.0 | **65.3-65.4** | 46.4 | **47.2-47.3** |

Plain decode is unchanged (42.7 tok/s, same output). Three of the five prompts give master's text; two differ at
near-ties, as `--verify-a8` already allows. RTX 3090: not affected (the stream is compiled for `sm_70` only).

## Tesla V100 (`sm_70`): Inkling-2-Mini shared KV pool (2026-11-30, opt-in)

With `--max-concurrency` above 1, `--kv-capacity N|auto` now gives Inkling-2's lanes one pool of KV pages instead of a
ring of `--max-context` each (issue #669). Decode speed is unchanged and so is every output: 200 W, 8,192 context, N
different greedy chats of 256 tokens at once, A B B A against the rings, 215.4 / 215.1 tok/s rings and 215.6 / 215.4
pooled at 8 lanes, 257.9 / 257.7 and 257.8 / 257.5 at 16. What changes is the context: at 16 lanes asking for
131,072, the rings fit 20,992 positions per request (and a 256-token prefill chunk), while `--kv-capacity auto` shares
287,104 positions (720,576 with `--kv-dtype rk8v4`) and lets each request take the full 131,072 at a 2,048 chunk.
RTX 3090: NOT RUN. Details: [Inkling-2-Mini spec, "Shared KV pool"](../maintainer/inkling2-model.md#shared-kv-pool---kv-capacity-issue-669).

## Tesla V100 (`sm_70`): Inkling-2-Mini batched decode of up to 16 requests (2026-11-28)

`--max-concurrency` now takes up to 16 for Inkling-2 (other models stay at 8). The batched decode attends in groups of
8 columns (the split attention's limit), so each request still gets its solo output, token for token. 200 W, 8,192
context, N different greedy chats of 256 tokens at once (prefill included), two runs each, interleaved with master
`592337dcc`:

| `--max-concurrency` | master | this build |
|---|---|---|
| 8 | 210.5-210.8 | 210.6-210.8 |
| 16 | refused | **246.7-248.2** (17.2 tok/s per request) |

Every request's output equals its one-at-a-time output (16 of 16). RTX 3090: NOT RUN. Details in the
[maintainer spec](../maintainer/inkling2-model.md#batched-decode).

## Tesla V100 (`sm_70`): Inkling-2-Mini cheaper NVFP4 expert decode (2026-11-28)

The NVFP4 expert kernels decode each e2m1 nibble to its float in fewer instructions: one byte permute builds the
float's top two bytes from small in-register tables, where the old decode put a biased byte under 2^23 and subtracted
the bias. The values are the same bits on every one of the 2^32 words (`ninfer_inkling2_fp32_ops_test` checks all of
them), so the output is unchanged (same md5 on every set). 200 W, 12 chats at 8,192, A B B A against master
`592337dcc` the same day:

| Configuration | master | this build |
|---|---|---|
| plain | 80.11 / 80.11 | **80.61 / 80.61** |
| DSpark | 111.9 | **112.7-112.8** |

262,144-context figures were not re-measured with this change. RTX 3090: NOT RUN (it takes the same decode).

## Tesla V100 (`sm_70`): Inkling-2-Mini DFlash2 drafter (2026-11-28)

`--spec dflash2 --draft-model DIR` drafts with Inco's DFlash2 drafter (`incoai/Inkling-2-Mini-DFlash2`, read from its
release directory) in DSpark's place, with the same rounds and options. It accepts more drafts a round (3.4 against
2.4 of 7 in a reference run). Same output as plain decode (same md5 on every set). 200 W, untraced, the same build
(MXFP8 experts):

| Configuration | DSpark | DFlash2 |
|---|---|---|
| 12 chats, 262,144 context, vision, INT8 KV | 112.5 | **129.0** |
| 12 chats, 8,192 | 111.8 | **130.6** |
| Lapilli's conv / prose / struct prompts | 94.4 / 76.0 / 172.7 | **106.0** / **92.6** / **172.7** |
| `--speed fast` (lossy): 12 chats | 125.8 (before MXFP8 experts) | **140.5** |

RTX 3090: NOT RUN. Details in the [maintainer spec](../maintainer/inkling2-model.md#dflash2-drafter).

## Tesla V100 (`sm_70`): Inkling-2-Mini MXFP8 experts and per-entry NVFP4 verify (2026-11-28)

V100 builds now hold layers 20-23's experts as MXFP8 by default (`--mxfp8-experts auto`; they are the checkpoint's
MXFP8 values, re-encoded at load and checked exact; 4.0 GiB instead of 7.6 GiB of BF16), and run NVFP4 expert calls of
up to 11 columns on the per-entry kernels instead of the expert-major ones (so DSpark's 8-column verify). Same output,
bit for bit (same md5 on every set). 200 W, untraced, against master `feb203752` on the same box and day:

| Configuration | master | now |
|---|---|---|
| 12 chats, 262,144 context, vision, INT8 KV, DSpark | 110.5 | **112.5** |
| 12 chats, 262,144 context, vision, INT8 KV, plain | 78.2 | **79.8** |
| 12 chats, 8,192, DSpark | 111.3 | **111.8** (111.8 / 111.8) |
| 12 chats, 8,192, plain | 78.9 (78.95 / 78.94) | **80.1** |
| Lapilli's conv / prose / struct prompts, DSpark | 92.1 / 74.5 / 171.4 | **94.4** / **76.0** / **172.7** (93.0 / 75.7 / 172.5) |
| Prefill, 6.4K-token prompts, default chunk | 2,403-2,412 | 2,389-2,413 (the same) |

The 3.6 GiB it frees also lets 262,144 with DSpark and vision (FP16 KV) start at chunk 2048 with the drafter's 4-bit
head and whole-context window (before: chunk 2048, the target's head and a 16,384 window). RTX 3090: NOT RUN (it
already holds MXFP8 when memory is short, and keeps the expert-major threshold at 64 entries). Details in the
[maintainer spec](../maintainer/inkling2-model.md#mxfp8-experts).

## Tesla V100 (`sm_70`): Inkling-2-Mini DSpark candidate picks, up to 7 drafts (2026-11-28)

Each draft step now scores ~800 candidate tokens (each 2048-id tile's top 8 by the base logits) instead of all
201,088, so a pick costs 10 us instead of ~157, and V100 builds draft up to 7 a round (adaptive, timed by the
columns verified). Same greedy output. 200 W, untraced:

| Configuration | before (`f7e751dd4`) | now |
|---|---|---|
| 12 chats, 262,144 context, vision, INT8 KV | 108.9 | **110.7** |
| 12 chats, 8,192 | 109.6 | **111.4** |
| Lapilli's conv / prose / struct prompts | 93.7 / 75.5 / 140.7 | 92.3 / 74.3 / **170.2** |
| `--speed fast --mxfp8-experts on --dense-q8 all` (lossy): chats / conv / struct | 116.9 / 91.3 / 166.5 | **125.8** / 85.6 / 162.7 |

RTX 3090: NOT RUN (its default stays 3 drafts). Details in the [maintainer spec](../maintainer/inkling2-model.md), "Candidate picks".

## Tesla V100 (`sm_70`): Inkling-2-Mini cheaper DSpark rounds (2026-11-28)

The DSpark drafter's projections now run on int8 activations with dp4a, its copy of the head is 4 bits, and a
verify's history copies go in one launch. Only the drafts change; greedy output is the same (same md5 on the
12 chats). Measured at 200 W, untraced, on the same box and day:

| Configuration | master | this change |
|---|---|---|
| 12 chats, `--max-context 262144 --vision --kv-dtype int8 --spec dspark` | 99.4 | **108.9** (+9.5%) |
| 12 chats, `--max-context 8192 --spec dspark` | 100.0 | **109.6** |
| Lapilli's conv / prose / struct prompts, 8,192 context | 86.0 / 73.3 / 131.8 | **93.7 / 75.5 / 140.7** |
| `--speed fast --mxfp8-experts on --dense-q8 all` (lossy), 12 chats / struct | 111.1 / 157.5 | **116.9 / 166.5** |

RTX 3090: NOT RUN. Details in the [maintainer spec](../maintainer/inkling2-model.md), "Cheaper rounds".

## Tesla V100 (`sm_70`): Inkling-2-Mini `--speed fast`, an opt-in lossy decode mode (2026-11-27)

`--speed fast` (off by default) drafts up to 7 tokens a round, lets a greedy round keep a draft the model gives at least
a tenth of its top token's probability, verifies prompt lookup copies that extend the drafts and reads the 8-bit dense
head. On one V100 at 200 W against `--spec dspark` at its defaults (two ABAB legs, `perf/inkling-speed-fast` at
`42b5ec8e7`): structured output **163.5 tok/s against 133.1 (+23%)**, the 12 greedy chats 109.3-110.3 against
101.1-101.3 (+8.5%), sampled prose 76.0-76.2 against 71.7-74.5, sampled conversation about the same. Greedy text
differs from the default's on some requests and can differ slightly between runs; 40 of 40 maths answers and 10 of 10
JSON outputs held (9 of 10 exact). RTX 3090: NOT RUN. Details: [Inkling-2-Mini spec, "Speed fast"](../maintainer/inkling2-model.md#speed-fast).

## Tesla V100 (`sm_70`): flash prompt attention over rk8v4 / rk4v4 KV (2026-11-25)

In a V100 build prompt attention over an `rk8v4` or `rk4v4` cache takes the FP16 tensor-core flash
route that `int8` KV already took, instead of the emulated FA2 prompt kernel. Qwen3.6-35B-A3B
(rk4v4), one prompt each, 65,536 context, MTP3 flags, 200 W, ABBA: **3,984 tok/s at 4.2K tokens**
(3,201 before), 3,866 at 13.4K (2,211), **3,118 at 40.2K** (1,098): ahead of llama.cpp's 2,745 at
its default batch and 3,280 at `-ub 2048` on this card. Qwen3.8-27B with `--kv-dtype rk4v4`: 1,085
at 4.2K (927), 904 at 40.2K (403). Decode is unchanged. `NINFER_SM70_FLASH_PACKED_KV=0` keeps the
old kernel; the RTX 3090 does not build the route. Details:
[tesla-v100.md](../tesla-v100.md#qwen36-35b-a3b).

## Tesla V100 (`sm_70`): Qwen3.6-35B-A3B experts' prefill tiles (2026-11-25)

In a V100 build the 35B-A3B's WMMA expert prefill kernels (routed and shared) take 128-row tiles and
load the next K step while the current one multiplies. Bit-identical output. One prompt each, 65,536
context, MTP3 flags, 200 W, ABBA: **3,203 tok/s at 4.2K tokens** (2,840 before), 2,208 at 13.4K
(2,017), 1,098 at 40.2K (1,050). Details: [tesla-v100.md](../tesla-v100.md#qwen36-35b-a3b).

## Tesla V100 (`sm_70`): Qwen3.6-35B-A3B shared expert's prefill on the tensor cores (2026-11-25)

In a V100 build the 35B-A3B prefills the shared expert (Q8 gate/up and down) on FP16 WMMA kernels,
as the routed experts already were. One prompt each, 65,536 context, MTP3 flags, 200 W, ABBA:
**2,838 tok/s at 4.2K tokens** (2,409 before), 2,017 at 13.4K (1,796), 1,050 at 40.2K (987), past
llama.cpp's 2,745 at 4.2K on this card. Decode is unchanged. `NINFER_SM70_MOE_PREFILL_SHARED_HMMA=0`
keeps the old kernels; the RTX 3090 does not build the route. Details:
[tesla-v100.md](../tesla-v100.md#qwen36-35b-a3b).

## Tesla V100 (`sm_70`): Qwen3.6-35B-A3B DFlash verify attention off the emulated prompt kernel (2026-11-25)

In a V100 build a 35B-A3B verify of 6-16 columns keeps the small-T attention routes at short
contexts instead of the FA2 prompt kernel (emulated `mma.sync` on Volta). DFlash, rk4v4 KV, 200 W,
greedy, 300 tokens, ABBA: **K7 319.1 tok/s on structured JSON** (293.3 before), 233.6 code (184.8),
94.5 story (82.2); K6 251.6 thinking (186.0), 306.4 structured JSON (280.5). Rounds at the same
acceptance are 8-9% shorter; MTP3 is unchanged. `NINFER_SM70_VERIFY_PROMPT_ATTN=1` restores the
prompt route; the 27B (24 heads) and the RTX 3090 are unchanged. Details:
[tesla-v100.md](../tesla-v100.md#qwen36-35b-a3b).

## Tesla V100 (`sm_70`): Qwen3.6-35B-A3B verify projections on int8 activations (2026-11-25)

In a V100 build the 35B-A3B's Q8 mixer projections of an MTP3 verify (GDN and attention input and
output projections) run the int8-activation `dp4a` streaming GEMV under `--verify-a8` (the default)
instead of the A16 one. MTP3 + draft head, 200 W, greedy, 300 tokens, ABBA: **302.9 tok/s on
structured JSON** (278.5 before), 253.7 code (241.5), 192.7 conversation (180.7), 191.0 French
(168.3), 189.5 Chinese (172.2), 172.6 story (160.8), 265.0 thinking (249.7); two requests 197-200
total (183-188);
plain decode unchanged at 155. Decode-path KLD at four tokens 3.37e-3 against 2.71e-3 (2.66e-3 for the all-A16 reorder-only control).
`NINFER_SM70_Q8_VERIFY_A8=0` or `--no-verify-a8` keeps the A16 projections; the RTX 3090 does not
build the route. Details: [tesla-v100.md](../tesla-v100.md#qwen36-35b-a3b).

## Tesla V100 (`sm_70`): Qwen3.6-35B-A3B Q8 projections on cuBLAS prefill (2026-11-25)

In a V100 build the 35B-A3B prefills the Q8 mixer projections (GDN and attention input, both output
projections) on the cuBLAS FP16 prefill route. One prompt each, 65,536 context, MTP3 flags, 200 W,
ABBA: **2,411 tok/s at 4.2K tokens** (1,160 before), 1,794 at 13.4K (1,000), 987 at 40.2K (685),
against llama.cpp's 2,745 at 4.2K on this card. Decode is unchanged.
`NINFER_SM70_Q8_PREFILL_CUBLAS=0` keeps the old kernels; the RTX 3090 does not admit Q8 to the
route. Details: [tesla-v100.md](../tesla-v100.md#qwen36-35b-a3b).

## Tesla V100 (`sm_70`): Qwen3.6-35B-A3B routed experts' prefill on the tensor cores (2026-11-25)

In a V100 build the 35B-A3B prefills the routed experts' gate/up (Q4) and down (Q5/Q6) prefill GEMMs on FP16 WMMA kernels. One prompt each, 65,536 context, MTP3 flags, 200 W,
ABBA: **1,160 tok/s at 4.2K tokens** (765 before), 1,000 at 13.4K (710), 685 at 40.2K (536).
Decode is unchanged. `NINFER_SM70_MOE_PREFILL_HMMA=0` keeps the old kernels; the RTX 3090 does not build the route. Details:
[tesla-v100.md](../tesla-v100.md#qwen36-35b-a3b).

## Tesla V100 (`sm_70`): Qwen3.6-35B-A3B output head on the streaming GEMV (2026-11-25)

In a V100 build the 35B-A3B's Q6 output head (248,320 x 2,048) runs its 1-32-column calls on the
streaming GEMV (int8-activation `dp4a` passes of eight under `--verify-a8`, the default) instead of
the emulated `mma.sync` sliced-K kernels: an MTP3 verify's head goes from 4.09 to 0.51 ms. MTP3 + draft
head, 200 W, greedy, 300 tokens, ABBA: **241.5 tok/s on code** (189.8 before), 236.1 thinking (187.8),
278.6 structured JSON (221.7), 160.7 story (127.8), 172.2 Chinese (137.0), 168.3 French (133.8);
plain decode 155 (147); two requests 184-188 total (148-150). Decode-path KLD 2.54e-3 against
master's 2.49e-3. `NINFER_SM70_Q6_35_STREAM=0` keeps the old head; the RTX 3090 does not build the
route. Details: [tesla-v100.md](../tesla-v100.md#qwen36-35b-a3b).

## Tesla V100 (`sm_70`): Qwen3.8-Flash-Next draft vocabulary from the tokenizer (2026-11-25)

On the V100 the MTP drafter's token list (`--mtp-draft-vocab auto`) is now derived from the model's
tokenizer at load (90,068 ids: every id below 65,536, the CJK ids below 120,000 and the added tokens)
instead of read from jesdga's Basalt list (106,056), which stays selectable by path. With the router's
flags (200 W, greedy, 300 tokens, warm cache, A B B A against master, the same text) decode is
**129.6 tok/s on code** (126.6 before, 3.90 -> 4.05 tokens a round), **77.2 French** (72.7), 82.6 story
(82.1), 80.7 Chinese (80.4), 109.3 thinking at budget 150 (104.8). Without the graft and presence
penalty (Lapilli's settings): 126.0 code (121.7), 84.3 French (79.8), 89.2 story (86.5), 120.0
thinking at budget 150 (118.5). The French slowdown of the Basalt list is gone. The RTX 3090 keeps the
full head. Details: [tesla-v100.md](../tesla-v100.md#qwen38-flash-next).

## Tesla V100 (`sm_70`): Qwen3.8-27B output head in verifies past eight columns (2026-11-25)

In a V100 build a verify of 9-32 columns (DFlash2 with two requests at once, or `--draft-tokens`
8-15) runs the 27B's Q6 output head as int8-activation `dp4a` passes of eight columns instead of an
`mma.sync` kernel emulated on Volta: 2.6 instead of 9.9 ms per 16-column round, with each column's
logits equal to the head's one-token result. Router flags, `--ngram-draft-tokens 15`, 200 W, ABBA
against master: **DFlash2 K7 with two requests at once 94.6-96.0 tok/s total** (89.3-90.9), and
K = 15 on one request code 101.8 (92.4-92.7) and structured JSON 180.8 (164.8-164.9) with the same
text. Decode-path KLD at a 16-token window 7.0e-4 against 6.2e-4 (the int8 head's class at one to
eight tokens). MTP3 and one-request DFlash2 K7 are unchanged; `NINFER_SM70_Q6_STREAM_WIDE=0` restores
the old head, and the RTX 3090 does not build the route. Details: [tesla-v100.md](../tesla-v100.md#qwen38-27b).

## Tesla V100 (`sm_70`): Qwen3.8-27B long-context attention on the tensor cores (2026-11-24)

In a V100 build the 27B's small-T attention over the INT8 KV cache (speculative verify, three and four
columns from 1K keys, and from 6K / 20K keys the two- and one-column calls) runs on the FP16 tensor cores (`mma.m8n8k4`) in one
launch per layer, where it ran as two-token CUDA-core launches that each re-read the cache. Router
flags, 256 greedy tokens on PG-19 prompts, 200 W, against master: **MTP3 56.7 tok/s at a
172,487-token context** (26.4 before) and 69.5 at 42,663 (53.0); DFlash2 K7 34.9 (14.0) and 50.4
(37.3). An MTP3 round at 172K takes 52 ms instead of 110. Decode-path KLD at 16-32K tokens is the
same as master's own verify reordering (6.2e-4, 98.8-98.9% the same top-1), so greedy text parts at
near-ties. `NINFER_SM70_VERIFY_ATTN_HMMA=0` restores the old kernels; the RTX 3090 does not build
the kernel. Details: [tesla-v100.md](../tesla-v100.md#qwen38-27b).

## Tesla V100 (`sm_70`): Qwen3.8-27B DFlash2 drafter on int8 activations (2026-11-24)

In a V100 build the DFlash2 block drafter's own linears (the Q8 attention input, SwiGLU, output and
down projections at eight columns, and the Q4 proposal head's top-k) run on int8 activations with
`dp4a` instead of `mma.sync` kernels emulated on Volta: about 9 ms less per K = 7 round. With the
router's flags, `--draft-tokens 7 --ngram-draft-tokens 15` (200 W, greedy, ABBA against
`NINFER_DRAFT_A8=0`): **135.5-135.7 tok/s on code** (110.5-111.3 before), 125.0-125.2 thinking
(102.3-103.0), 176.9-177.0 structured JSON (146.3-146.6), 60.6-60.7 story (52.5-52.8), 68.3 French
(55.6-56.0); with `--adaptive-draft-tokens 3` 51.2 Chinese (39.7) and 72.9-73.0 French (56.4). The
target still verifies every draft; acceptance is unchanged on those prompts and greedy text identical
on code, thinking, Chinese, French and structured output at K = 7 (story and one long reply part at a
near-tie, as switching DFlash2's window policy on master does).
MTP3 does not use it and is unchanged. The RTX 3090 does not build the kernel. Details:
[tesla-v100.md](../tesla-v100.md#qwen38-27b).

## Tesla V100 (`sm_70`): Qwen3.8-27B verify on int8 activations (2026-11-24)

`--verify-a8`, the default in a V100 build, runs the 27B's Q4/Q5/Q6 linears at 1-8 tokens on int8
activations with `dp4a`, so an MTP or DFlash2 verify round costs about a plain step's GEMVs. With the
router's flags (200 W, greedy, ABBA against master): MTP3 **110.1 tok/s on code** (81.2-82.1 before),
104.1 thinking (77.2-77.9), 77.0 story (57.0-57.7), 81.4 Chinese (57.2-57.8), 80.7 French (57.2-57.6);
DFlash2 K7 146.5 on structured JSON (97.3); plain decode 45.0 (42.7-43.0); two requests at once
122 tok/s in total (74). Lossy at the noise floor: decode-path KLD 7.2e-4 to 7.8e-4 against the FP32
kernels, 98.9-99.2% the same top-1. The RTX 3090 does not build the kernel and is unchanged. Details:
[tesla-v100.md](../tesla-v100.md#qwen38-27b).

## Tesla V100 (`sm_70`): Qwen3.8-Flash-Next staged GGML verify GEMV (2026-11-24, superseded above)

Flash-Next's GGML dense linears cast their 2-8 verify columns to int8 once per call instead of once
in every CTA (`sm_70` only, the same output bit for bit; `NINFER_GGML_STAGED=0` turns it off). With
the router's flags (200 W, greedy, 300 tokens, warm cache, A B B A against the route off) decode is
**126.7 tok/s on code** (124.6 before), 81.9 story (81.2), 80.4 Chinese (79.5), 72.8 French (72.2) and
103.4 thinking (100.9); French and thinking vary between runs by more than the change. Without the
graft and presence penalty: 121.7 code (119.7), 86.4 story (85.6), 83.7 Chinese (83.0). The RTX 3090
does not compile the route. Details: [tesla-v100.md](../tesla-v100.md#qwen38-flash-next).

## Tesla V100 (`sm_70`): Qwen3.8-Flash-Next hyper-connection collapse (2026-11-24, superseded above)

The hyper-connection mixer's up-collapse kernel is cheaper on the V100 (`sm_70` only, the same output
bit for bit): each MTP round is about 0.3 ms shorter. With the router's flags (200 W, greedy, 300 tokens,
warm cache, A B B A against master) decode is **124.7 tok/s on code** (123.2 before), 81.3 story (80.7),
79.6 Chinese (78.9), 72.1 French (71.7) and 101.0 thinking (100.0); French and thinking vary between
runs by more than the change. Without the graft and presence penalty: 119.7 code (118.7), 85.8 story
(84.8), 83.0 Chinese (82.4). The RTX 3090 keeps the previous kernel. Details:
[tesla-v100.md](../tesla-v100.md#qwen38-flash-next).

## Tesla V100 (`sm_70`): Qwen3.8-Flash-Next MTP draft vocabulary (2026-11-23, superseded above)

On the V100 (200 W, x4 eGPU), `run-v100.sh` now serves Flash-Next with up to seven MTP drafts and a
reduced draft head (`--mtp-draft-vocab`: jesdga's Basalt token list, downloaded at install, 106,056 of
248,077 rows). Decode (greedy, 300 tokens, warm cache, same text) reaches **123.3 tok/s on code** (119.1
before), 100.3 thinking (97.1), 80.5 story (80.1) and 78.8 Chinese (78.6). **French drops to 71.8
(88.7)** because the list covers it poorly; `--mtp-draft-vocab off` restores the full head. The RTX
3090 is unchanged. Details: [tesla-v100.md](../tesla-v100.md#qwen38-flash-next).

## RTX 3090 (`sm_86`) findings — this fork

### Qwen3.8-27B: four-session verify attention fills the 3090's waves (2026-11-26)

With two or more sequences in one MTP verify, the INT8-family small-T attention chose its split
count from CTA targets tuned for a 170-SM card. On the 3090 these kernels run two CTAs per SM (164
per wave), so four 27B sequences past 79,360 keys got 21 splits: 336 CTAs, two full waves and 8 CTAs
in a third. Above 8,198 keys a multi-row launch now takes the smallest split count, at or above the
page limit, that keeps its waves at least 97% full (30 splits for four sequences at 80K). The fp8,
nvfp4 and k8v4 kernels take the same rule, with their resident CTAs per SM read from the CUDA
occupancy API once per device. One sequence, windows of 8,198 keys or fewer and the V100 build keep
the old rule.

**Op bench** (`ninfer_causal_softmax_attention_bench`, d256-h24-kv4, append, 4 columns, graph,
exact envelope, ABBA in one lock hold, WSL build): four `rk4v4` sequences take 1,374 µs a call at
79,872 keys against 1,710 (-19.6%), -19.3% at 81,920, -8.6% at 98,304 and -6.6% at 131,072. One
sequence is unchanged (within ±3%).

The same bench for the other quantised caches (two, three and four sequences, 16K-131K keys in 8K
steps, ABBA): no cell got slower beyond noise (worst +0.4%), and the old rule's cliffs are gone.

| cache | 2 sequences | 3 sequences | 4 sequences |
|---|---|---|---|
| fp8 | -28% at 81,920, -20% at 122,880 | -28% at 24,576 and 49,152, -20% at 81,920 | -24% at 40,960, -14% at 81,920 |
| nvfp4 | -1% to -5% | -18% at 114,688 | -20% at 81,920, -13% at 122,880 |
| k8v4 | -29% at 81,920, -21% at 122,880 | -28% at 49,152, -21% at 81,920 | -25% at 40,960, -15% at 81,920 |

**Four concurrent agent sessions**: the workload, flags and machine of the next section (four
75-84K-token sessions, ~95% cached follow-ups, 1,700 tokens out each, MTP3, `rk4v4`, the
`NINFER_CONCURRENCY=4` launcher flags). Windows 11, 315 W limit, ABBA in one lock hold, throttle
reasons power cap only:

| Build | batch | aggregate | worst wait for a first token |
|---|---:|---:|---:|
| before (#642) | 59.4 / 59.6 s | 114.6 / 114.1 tok/s | 13.5 / 13.6 s |
| **this change** | **56.7 / 56.9 s** | **119.9 / 119.5 tok/s** | 13.4 / 13.4 s |

That is +4.6% aggregate and 2.7 s off each four-session batch. Against the one-context pool of the
earlier launcher (98.7 tok/s, 68.9 s) the four sessions now finish 21% faster in aggregate.

### Qwen3.8-27B: MTP by default from three lanes (2026-12-24)

With `--max-concurrency` 3 or more (`NINFER_CONCURRENCY`) and no `--spec`, the tuned settings on the RTX 3090 now draft
with MTP3 instead of DFlash2. One and two lanes keep DFlash2. Total tok/s for all requests together, prompt reading
included, `ninfer-serve --profile tuned --max-concurrency N` against the same with `--spec dflash2` (the old default):

| lanes | requests | MTP3 (new default) | DFlash2 (old default) | change |
|---:|---|---:|---:|---:|
| 4 | short prompts | **248.9** (240-255) | 200.6 (196-209) | +24% |
| 4 | 6.9K-token prompts, cached | **283.2** (275-291) | 206.6 (203-209) | +37% |
| 3 | short prompts | **208.8** (194-241) | 179.2 (157-223) | +17% |
| 3 | 6.9K-token prompts, cached | **233.0** (225-240) | 178.5 (175-185) | +31% |

The shared KV pool is larger too: 328,128 tokens against 72,704 at four lanes, and 337,600 against 133,120 at three.

Windows 11, 315 W limit, one build, runs in the order new, old, old, new; eight bursts per short figure and four per long
one, 400 tokens an answer, greedy, thinking off; the prompts are code, explanation, maths and a story, or questions about a
part of `docs/serving.md`. No thermal throttling (peak 75 C). The process held the same 10.7 GiB of system RAM in every
three-lane run, with 0.9 GiB or 2 GiB of the card free: its pinned host cache, not spilled VRAM.

DFlash2 can still win when every lane rewrites text from its own prompt: four lanes of code edits decoded at 502 tok/s with
it and 410 with MTP3 in [an earlier test](#per-round-draft-count-at-concurrency-4-measured-not-built-rtx-3090-qwen38-27b).
`NINFER_SPEC=dflash2` selects it.

### Qwen3.8-27B: hot embedding rows and a shared KV pool for long agent sessions (2026-11-26)

Two launcher changes, measured on the desktop RTX 3090 (Windows 11, the desktop holding 1.4-1.9 GiB)
with `rk4v4` KV, vision in overlay residency and the 8 GiB Host context budget:

- **`--hot-embedding-rows 8192`** in every `qwen38-27b` profile except `none` (below; `qwen38-27b-qad` stores a Q8 embedding the option does not take). The Q4 token embedding
  (644 MiB) moves to pinned RAM and only its first 8,192 rows (21 MiB) stay in VRAM, so 622 MiB more
  goes to the KV cache. The output is the same bit for bit (a greedy chat answer byte-identical with
  and without it, MTP and DFlash2). `NINFER_HOT_EMBEDDING_ROWS=0` turns it off.
- **Shared pool at three or more MTP lanes** (`NINFER_SPEC=mtp NINFER_CONCURRENCY=3` or more): each
  request is capped at 131,072 tokens and the lanes' pool is sized to the card (`--kv-capacity auto
  --device-state-slots 0`) instead of being one context.

**Speed: neutral.** Same binary, flag off against on, interleaved, two runs each (WSL build):

| Workload | off (tok/s) | on (tok/s) |
|---|---|---|
| DFlash2 launcher settings, 8 chat prompts, C1 | 129.38 / 129.77 | 129.84 / 129.89 |
| DFlash2, 98,362-token prompt, 512 out | 91.68 / 91.54 | 91.77 / 91.68 |

Acceptance was identical (39.37%, 3.757 tokens a round) and the long prompt's output identical.

**Four concurrent agent sessions** (the target workload): four sessions of 75-84K tokens,
follow-ups ~95% prefix-cached with 2.5-5.8K new tokens, 1,700 tokens out each, greedy, MTP3,
`rk4v4`, prefill chunk 2048, 8 GiB Host context budget, `--max-concurrency 4`. Best clean run first:
the Windows build of this branch on Windows 11, 315 W power limit, throttle reasons power cap only,
two runs:

| Launcher at `NINFER_CONCURRENCY=4` | KV pool | running at once | worst wait for a first token | batch | aggregate |
|---|---:|---|---:|---:|---:|
| before (`--max-context 212992 --kv-capacity 212992 --fit-context 32768`) | 212,992 | 2 of 4 | 41.0 s | 68.9 s | 98.7 tok/s |
| **now** (`--max-context 131072 --kv-capacity auto --device-state-slots 0 --hot-embedding-rows 8192`) | 330,240 | **4 of 4** | **13.4 / 13.8 s** | **59.4 / 59.4 s** | **114.5 / 114.4 tok/s** |

That is +16% aggregate decode, a batch 14% shorter and the worst first-token wait down from 41 s to
about 14 s; each session decoded at 41-52 tok/s. The pool started with 931.8 / 927.8 MiB free and
nothing spilled to system RAM. The "before" row was measured in the earlier session below.

How the pool grows, step by step (the WSL build beside the same Windows desktop, one run each):

| Configuration | KV pool | running at once | worst wait for a first token | batch | aggregate |
|---|---:|---|---|---:|---:|
| `--max-context 212992 --kv-capacity 212992 --fit-context 32768` | 212,992 | 2 of 4 | 34-41 s (two waiting) | 68.9 s | 98.7 tok/s |
| `--max-context 131072 --kv-capacity auto` | 279,488 | 3 of 4 | 47 s (one waiting) | 70.3 s | 96.8 tok/s |
| same + `--device-state-slots 0` | 296,000 | 3 of 4 | not run | not run | not run |
| same + `--hot-embedding-rows 8192` | 328,512 | 4 of 4 | 13.7 s | 63.2 s | 107.7 tok/s |

The automatic pool started with 932 MiB free. An explicit `--kv-capacity 335,872` (200 MiB free at
startup) or 344,064 made Windows page VRAM to system RAM and decode collapsed to 1-5 tok/s aggregate,
so the launcher keeps the automatic sizing's margin rather than a larger fixed pool.

**Startup contexts with the new profiles** (Windows build of this branch, `ninfer-serve` started
with each profile's exact flags; each line is one start):

| Profile | hot rows off | hot rows on |
|---|---|---|
| `mtp`, two lanes, 262,144 | starts, 1.17 GiB free | starts, 1.90 GiB free |
| `mtp`, three lanes, shared pool | | pool 337,728 tokens, 718 MiB free |
| `mtp`, four lanes, shared pool | | pool 328,256 tokens, 592 MiB free (a later start: 330,240, 932 MiB; WSL build: 326,528, 800 MiB) |
| `dflash2` as the launcher starts it (188,416, `--fit-context 32768`) | fitted to 182,272, 1.10 GiB free | starts at 188,416, 1.61 GiB free |
| `dflash2`, one lane, explicit 188,416 | refused (5.30 GB available, 5.62 needed) | starts, 1.48 GiB free |
| `dflash2`, explicit 196,608 | refused | refused once (5.45 GB available, 5.76 needed), started once (1.48 GiB free) |
| `dflash2`, explicit 204,800 | | started once, 1.24 GiB free |
| `dflash2`, explicit 212,992 to 237,568 | | refused |

The DFlash2 edge moves with the desktop: the memory available at startup varied by about 250 MB
between starts, which is why 196,608 and 204,800 each started once after a refusal. The launcher
keeps its 188,416 ceiling: with the hot rows it started there every time (three starts, 1.48-1.61
GiB free), while without them it was refused at 188,416 explicitly and fitted down to 182,272 (it
started with 721 MiB free on 2026-10-02, before the desktop held as much). 196,608 is not yet a
dependable default on this desktop.

Two findings left open:

- **`--fit-context` undersizes on this Windows desktop.** Asked for 262,144, the DFlash2 profile
  fitted 99,328 tokens without the hot rows and 137,216 with them, and then reported 1.86 and 1.80 GiB
  still free; under WSL on the same card it fitted 157,696 and 241,664 (1.35 GiB and 358 MiB free).
  The free memory it measures before sizing is lower, and noisier, than what is free once the
  server runs. Not caused by this change; not yet investigated.
- **`none` keeps the whole embedding in VRAM.** Without speculation, the overlay Vision window
  borrows from the output head and the embedding alone: with the hot rows that tail is 960 MiB, less
  than the 1,056 MiB one encode window needs, and startup refuses. The `none` profile therefore
  leaves the flag off; with `NINFER_VISION=off` it can be set by hand.

The 27B output is unchanged by either change; one 64-token greedy request per start decoded at the
same speed with and without the hot rows (DFlash2 199-201 tok/s, MTP 147-148 tok/s; single requests,
not a speed measurement).

### Qwen3.8-27B verify attention: conflict-free P tile (2026-11-26)

The small-T attention that verifies drafted tokens over the INT8-family caches (INT8 G64, rk8v4,
`rk4v4`) stages its FP16 softmax probabilities in a shared-memory tile that every consumer warp reads
back with `ldmatrix` for the PV MMA. The tile's swizzle XOR-ed the 16-byte chunk with `row & 3`; a
32-key row is half a 128-byte bank line, so rows r and r+4 still shared banks and every P load and
store ran 2-way conflicted. Nsight Compute put that at about 30% of the kernel's shared-memory
wavefronts (`rk4v4`, 8 columns, 98K keys). The chunk now takes `(row >> 1) & 3` for 32-key tiles
and `row & 7` for 64-key tiles, so each 8-row `ldmatrix` phase reads eight distinct bank groups.

Op level (`ninfer_causal_softmax_attention_bench`, 27B geometry, CUDA graph, ABBA medians of four,
RTX 3090 under WSL): 8 columns over 98K / 131K keys 433 → 385 / 575 → 509 µs on `rk4v4` (−11%) and
410 → 359 / 545 → 482 µs on INT8 (−12%); 16 columns −8% (`rk4v4`) and −15% (INT8); 4 columns (MTP3)
−4% (`rk4v4`) and −10% (INT8). No case got slower and no ranges overlapped.

End to end (`ninfer-serve`, the launcher's DFlash2 settings, Windows, 315 W, interleaved A/B on the
same card in one session): the 98K-token prompt decodes at 92.9-93.0 tok/s against 90.6-91.0 before
(+2.3%, identical output), code at short context is unchanged (189.5-189.6 against 189.2-189.6).
Measured alone afterwards it gave 93.8-94.0 tok/s at 98K, the figure in the comparison below.
Tests: `ninfer_softmax_attention_test` (default, `--dflash2-only`, `--long-split-pages-only`) pass.

### Qwen3.8-27B against other published RTX 3090 figures (2026-11-26)

![Qwen3.8-27B on one RTX 3090: ashalliants/ninfer-3090 against other published figures](../assets/rtx3090-qwen38-27b.svg)

How NInfer compares with other engines' published figures for Qwen3.8-27B at about four
bits on one RTX 3090. No other engine was re-run here: every competitor figure is its author's own,
from a different machine, quant, prompt set and power limit, so the ratios are indicative. The chart
is generated by `python tools/docs/v100_charts.py --data tools/docs/rtx3090_charts.json`.

| Workload | NInfer | Other published figure | Ratio |
|---|---:|---:|---:|
| Code, one request | **194.6 tok/s** | 140 (open-jet megakernel) | **1.39x** |
| File rewrite (the answer copies the prompt), one request | **384.4 tok/s** | 381 (syv-ai, answers that quote the prompt, 25K context) | 1.01x |
| Chat, one request, syv-ai's eight prompts, greedy | **133.2 tok/s** | 131.2 (syv-ai HyperQwen, greedy; 127 at its default sampling) | 1.02x |
| No drafts, one request | **47.7 tok/s** | 42.9 (open-jet); llama.cpp 41.5 | 1.11x |
| 98K-token context, one request | 94.0 tok/s | **95.9** (open-jet) | **0.98x** |
| Eight requests at once, syv-ai's prompts | **421.4 tok/s** | 407.3 (syv-ai single-user mode, MTP) | 1.03x |
| Prefill, about 1K tokens | **2,367 tok/s** (1.2K) | 1,940 (syv-ai, 1K) | 1.22x |
| Prefill, about 10K tokens | **2,908 tok/s** (9.8K) | 2,488 (club-3090 #1053, engine not named) | 1.17x |

**Where we lose.** At 98K tokens of context open-jet reports 95.9 tok/s against our 94.0. syv-ai's
batch mode reports about 1,035 tok/s at 64 requests; NInfer serves one to eight.

**Our runs.** One RTX 3090 (24 GB, PCIe Gen4 x16) under Windows 11 at a **315 W** power limit, CUDA
12.8, a Release build of master `178d3b5e` (the 98K row with the small-T P-tile fix above), the
published 27B artifact (17.0 GiB). The clock-throttle
reasons were sampled every 2 s throughout: power cap only, with one software-thermal sample at 58-59
°C while a server shut down between runs, never during a request. Everything goes through
`ninfer-serve` and `tools/bench/run_chat_decode.py` (greedy, thinking off, no prefix reuse) except
plain decode, which is `ninfer_bench --weights <artifact> -n 128 --kv-dtype int8 --max-ctx 8192 -r 5
--warmup 1` (46.7 tok/s with `rk4v4`). Single-request runs use the launcher's default 27B settings:
DFlash2 K7 with the draft head and n-gram copies (`--ngram-draft-tokens 15`), `rk4v4` KV,
`--gdn-state-fp16 --prefill-cublas --prefill-chunk 4096`. Each set ran twice; the table gives the
better run, the other is within 0.6% unless listed.

| Set | Prompts | Result (both runs) |
|---|---|---|
| Code | six code-writing prompts (Python, C++, TypeScript, Rust, Go), 1,024 tokens each | 194.6 / 193.8 tok/s, 64.5% of drafts accepted, 5.56 tokens per round |
| File rewrite | two "return this file with an edit" prompts on `tools/bench/` scripts, 1,024 tokens each | 384.4 / 381.8 tok/s, 94.3% accepted |
| Chat | syv-ai's eight thinking-off prompts (`bench/prompts_real.jsonl`), 1,024 tokens | 133.2 / 132.4 tok/s, 3.76 tokens per round |
| 98K context | this repository's `docs/` (98,362 tokens) plus one of two questions, 512 tokens out, `--max-context 131072` | 94.0 / 93.8 tok/s with the small-T P-tile fix (93.9 / 93.1 before it); prefill 1,838-1,899 tok/s |
| Four / eight requests | syv-ai's prompts; MTP3, INT8 KV and the launcher's `c8` settings (8K context per request, 16K pool) | C4 320.3 / 317.9, C8 421.4 / 415.6 tok/s aggregate (C × 1000 / mean TPOT); DFlash2 at C4: 263.6 / 256.8 |
| Prefill | the same `docs/` text cut to 1.2K and 9.8K tokens | 2,298-2,420 and 2,748-2,914 tok/s per request (server-side prefill time) |

INT8 KV does not fit 98K beside the DFlash2 drafter (it needs 0.7 GB more than the card has left),
which is why the 27B launcher defaults to `rk4v4`. With `rk4v4` the one-request figures are a little
lower than INT8's at short context (chat 133.2 here against 136.9 with INT8 in an earlier session).

**Their figures.** Searched 2026-11-26: GitHub, Hugging Face, Reddit, the club-3090 discussions and
blogs. Each was taken as published and not re-run.

| Engine | Source | Hardware and quant | Figures used | Caveats |
|---|---|---|---|---|
| syv-ai HyperQwen (patched vLLM 0.33) | [README](https://github.com/syv-ai/HyperQwen) and [benchmarks](https://github.com/syv-ai/HyperQwen/blob/main/docs/benchmarks.md) | RTX 3090 capped at 250 W; W4A16 AutoRound plus int8 Marlin layers | chat 127 (default sampling), 131.2 greedy, 121.8 with DFlash2; 407.3 at eight requests (MTP); about 1,035 at 64 in batch mode; prefill 1,850-1,940 at 1K; 78.5 at 100K, 84.7 at 66K; 381 on answers that quote the prompt at 25K | Its card was shared with training jobs, and its harness drops the first run. Its comparison with NInfer used our MTP3 figure from a short, thinking-on run (71 tok/s), not DFlash2. |
| open-jet megakernel | [repo](https://github.com/L-Forster/open-jet/tree/master/megakernel) (2026-11-17) and the [r/LocalLLaMA post](https://www.reddit.com/r/LocalLLaMA/comments/1x37q7b/update_qwen_38_27b_140_toks_on_single_rtx_3090/) (about 2026-10-11) | RTX 3090, power not stated; Unsloth Q4_K_M | 140 on code (4 drafts); 42.9 without drafts; 95.9 at 98K (7 drafts); 121.2 on short prompts (temperature 1.0, thinking on) | Its runs varied (135 and 139, then about 106 tok/s); its llama.cpp baseline used another prompt set. |
| llama.cpp | [thc1006](https://hackmd.io/@thc1006/qwen3-8-27b-speculative-decoding-rtx-3090) (2026-08-29) | RTX 3090 at 420 W; Unsloth UD-Q4_K_XL | 41.55 without drafts at 8K; 66.39 with MTP (2 drafts); 63.13 with DFlash (4 drafts) | Its MTP output was not byte-identical to greedy decoding. |
| unnamed (club-3090 [#1053](https://github.com/noonghunna/club-3090/discussions/1053)) | one user's report, 2026-09-20 | RTX 3090; W4A8, DFlash2, 131K context | 192.1 on code, 110.4 on prose; prefill 2,488 at 10K | One run and the engine is not named, so the code figure is listed but not charted. |

Not charted: an SGLang page claiming 75 tok/s with INT4 AWQ (no method, and the page has red flags);
ik_llama.cpp's "80 tps coding" (anecdotal, no version); Lapilli, which targets the V100 only. No
credible single-3090 figures turned up for ExLlamaV3, TensorRT-LLM, MLC or Aphrodite.

### Qwen4-35B-A3B against other engines' reported RTX 3090 figures (2026-12-06)

![Qwen4-35B-A3B on one RTX 3090: ashalliants/ninfer-3090 against other engines' reported figures](../assets/rtx3090-qwen4-35b-a3b.svg)

Where NInfer stands against the single-card RTX 3090 figures we found from other engines for
Qwen4-35B-A3B (searched 2026-12-06: llamaperf, GitHub, r/LocalLLaMA, blogs). No other engine was re-run
here, and the figures differ in quant, prompt, context, drafting mode and power limit (none states its
power limit), so the ratios are indicative. The chart is generated by
`python tools/docs/v100_charts.py --data tools/docs/rtx3090_charts.json`.

**The short version.** On Unsloth's UD-IQ4_XS, the quant most of these reports use, NInfer is faster
than the MTP figures charted here (1.24x FreeToken's on code, 1.30-1.36x inference.rs's, 1.57-1.68x llama.cpp's) and
than inference.rs without drafts (1.22x). With DFlash2 it is **ahead of Strata** (1.07x, on different
prompts) and still **slower than inference.rs on code** (0.92x). Our published UD-Q4_K_XL build
(v0.24.0's figures) is about 17% slower than UD-IQ4_XS here (more of it is read from host RAM). Whether the quants' quality differs was not
measured by us (inference.rs reports a KL divergence of 0.0652 for UD-IQ4_XS; we have no figure for
either).

| Their figure (single RTX 3090) | Theirs | Ours, UD-IQ4_XS | Ratio |
|---|---:|---:|---:|
| inference.rs, DFlash2 (3 drafts), code, UD-IQ4_XS, 128K | 265 | 244.8 on code with DFlash2 + MTP, 246.1 with MTP2 | **0.92-0.93x** |
| Strata, DFlash2, UD-IQ4_XS, int8 KV, 41K (203 at 249K) | 259 | 276.6 six-prompt mean with DFlash2 + MTP (269.3 over five) | **1.07x** |
| FreeToken, Q8_0 MTP head, fused, short code prompt, UD-IQ4_XS | 198.0 | 246.1 on code with MTP2 | 1.24x |
| inference.rs, MTP 2, code, UD-IQ4_XS, 128K | 181-189 | 246.1 on code with MTP2 | 1.30-1.36x |
| inference.rs, no drafts, UD-IQ4_XS, 128K | 141 | 172.1 on code, no drafts | 1.22x |
| Strata, UD-Q4_K_M, greedy | 170.6 | 269.3 mean | 1.58x |
| llama.cpp with a patched MoE verify kernel, MTP K=2, UD-IQ4_XS, 4K | 158.6 | 248.6 mean with MTP2 | 1.57x |
| llama.cpp b12973, native MTP, UD-IQ4_XS, 57K | 147.6 | 248.6 mean with MTP2 | 1.68x |
| llama.cpp b12969, stock, Q4_K_M, 64K | 113.5 | 269.3 mean | 2.37x |
| llama.cpp b12973, MTP 2, tuned, **UD-Q4_K_XL**, 256K | 109.7 | 206.2 mean with MTP2 on UD-Q4_K_XL (our build) | 1.88x |

"Ours" is the fork on UD-IQ4_XS unless the row says otherwise: the greedy mean of five prompts (code,
story, a word problem, Chinese, French; maths too where "six" is said), or one prompt where the row names
it. Per prompt, with DFlash2 beside MTP / MTP2 / no drafts: code 244.8 / 246.1 / 172.1, story 200.2 /
222.7 / 171.8, word problem 368.0 / 278.7 / 171.3, maths 313.0 / 272.6 / 171.6, Chinese 227.4 / 234.2 /
170.8, French 306.2 / 261.4 / 171.2. DFlash2 gives up 1-10% to MTP2 on code, the story and Chinese, and
gains 15-32% on the rest. Ratios against a theirs-on-code figure use ours on code. On UD-Q4_K_XL (v0.24.0,
the published build): 223.6 with DFlash2 + MTP and 206.2 with MTP2 over the same five prompts, 202.7 and
206.6 on code.

**Where we lose.** inference.rs's DFlash2 on code, by 7-8%: our DFlash2 drafts are accepted less often
than theirs on code and add nothing over MTP2 there. Strata's 259 is a single figure at 41K context on a
prompt it does not state; our six-prompt mean is 7% higher, but our code, story and Chinese prompts
(244.8, 200.2 and 227.4) are below it. Strata reports 203 at 249K, with the experts streamed from SSD on Windows.

**Our runs.** One RTX 3090 (24 GB, desktop attached) under WSL2 at a **315 W** limit, 32,768-token
context, INT8 KV, one request, 600 tokens, greedy, the server's own `predicted_per_second`, the model
card's flags (`--spec mtp --draft-tokens 2`, or `--spec dflash2 --draft-model DIR --draft-tokens 7
--draft-min-p 0.5`). Every arm ran in A B B A order (two server starts per arm, the median of three runs
per cell, the two passes averaged), with the throttle reasons sampled every 5 s through the run: power
cap and idle only, never thermal.

- **UD-IQ4_XS** (2026-12-07, commit `11546b67` of this fork, the int8 hyper-connection mixers on by
  default, plus `--moe-gate-up-registers`, now on by default). In the same sitting, A B B A against the build before that
  night's two kernel changes (`36c27071`), the build is +2.0-3.3% with DFlash2 + MTP and +3.0-3.8% without
  drafts, greedy output identical; the figures published the day before (`7cba05c`, 241.5 / 231.0 / 159.9)
  were lower again, and that build was not re-run beside this one. The model was converted from
  Unsloth's GGUF at `85a51187` (`UD-IQ4_XS/...-00001-of-00002.gguf`, SHA-256
  `513d029c...b813120c`; shard 2 is byte-identical to UD-Q4_K_XL's) with `python -m tools.convert
  --recipe qwen4_exp_gguf --name Qwen4-35B-A3B --device cpu --model <shard 1> --out <model>.ninfer
  --ngram-out <model>.ninfer.ngram`: a 20.9 GB model and an 11.7 GB n-gram volume. Every routed expert
  fits in VRAM (10,239 frames; 9,974 beside the DFlash2 drafter). Published as [WarlaxZ/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-3090](https://huggingface.co/WarlaxZ/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-3090/tree/e5aed9bde549e1bcf980d2ac4f7ca9fefc703494); `download-model qwen4-35b-a3b-iq4-xs` fetches it.
- **UD-Q4_K_XL** (v0.24.0, 2026-12-06): the published artifact (25.3 GB plus an 11.7 GB n-gram volume);
  conditions in the [model card](../../model-cards/Qwen4-35B-A3B-UD-Q4_K_XL-NInfer-3090/README.md#dflash2-drafter-beside-mtp).
- **Holding the n-gram volume in RAM** (`--ngram-ram-mib auto --ngram-flag-wait`, all experts in VRAM so
  the RAM is free) added 1.8% with DFlash2 on UD-IQ4_XS in another sitting (six-prompt mean 261.2 ->
  266.0, A B B A, output identical); it is not in the figures above.

**Their figures.** Each was taken as published and not re-run.

| Engine | Source (pinned) | Hardware and quant | Figures used | Caveats |
|---|---|---|---|---|
| inference.rs | [llamaperf 94929935](https://llamaperf.com/report/94929935-5e8d-4b59-9d07-98228a99f368), 2026-12-04 | RTX 3090, 128 GB DDR4; UD-IQ4_XS (32.04 GB) | 141 plain (code and prose, 128K); MTP 2: 181-189 code, 149 prose; DFlash2 (3 drafts): **265 code, 172 prose** | Version, power, prompt and temperature not stated. |
| Strata | [llamaperf 3be2172b](https://llamaperf.com/report/3be2172b-e2b2-4dfd-911a-43b21fc48f9e), 2026-12-04 | RTX 3090, 31 GB RAM, Windows 11; UD-IQ4_XS, int8 KV, DFlash2 with a 40.5K draft head; experts streamed from SSD | greedy **241 / 259 / 250 / 240 / 203** at 0 / 41K / 96K / 129K / 249K; 41K prefill 12.5 s | Version and power not stated; one report. |
| Strata 0.2.26 | [llamaperf dd2b1759](https://llamaperf.com/report/dd2b1759-0283-46ca-87b5-a72ef91d2b65), 2026-12-05 | RTX 3090; UD-Q4_K_M | 170.6 (171.2 with a control vector on) | Temperature 0, thinking off; context, drafting and power not stated; the run was a control-vector experiment. |
| FreeToken (`UnsignedChad/qwen4-freetoken-mtp`) | [repo @ bd210ed](https://github.com/UnsignedChad/qwen4-freetoken-mtp) | RTX 3090 PCIe 3.0 x16, i7-4790K, 32 GiB DDR3; UD-IQ4_XS, external Q8_0 MTP head | 177.0 (experts in host RAM, 8K) and **198.0** (experts on the GPU, 57K) on a 60-token coding prompt, greedy, median of three; 174.7 on a 5,464-token prompt; its DFlash2 headline is 203.2-251.3 on replays | Power not stated; 160-token outputs. The same page measures llama.cpp b12973 at 109.6 plain and 147.6 with native MTP. |
| llama.cpp, patched | [llamaperf 4c977734](https://llamaperf.com/report/4c977734-80c8-4bd9-b3b4-f2e680f18467), 2026-12-04 | RTX 3090; UD-IQ4_XS, q8_0 KV, 4,096 context | **158.56** inline MTP K=2 with a custom "SoA-MMA v2" MoE verify kernel; 128.25 plain; 147.07 with K=1 on stock | Not stock llama.cpp; prompt and power not stated. |
| llama.cpp b12969 | [llamaperf e2646ed5](https://llamaperf.com/report/e2646ed5-2ae5-4ad6-8426-d9d4de774bd1), 2026-12-04 | RTX 3090 on a RunPod host; stock b12969, Q4_K_M | **113.5** at 64K | A scored benchmark (MMLU-Pro, GSM8K, ARC), temperature 0; drafting not stated; the 128K run failed to load. |
| llama.cpp b12973 | [thomaswildetech](https://thomaswildetech.com/software-development/ai-agents/hardware-comparison/qwen4-35b-a3b/), 2026-12-04, citing a community comment | RTX 3090, 64 GB DDR4, Ryzen 5900X; **UD-Q4_K_XL**, IQ4_NL engram in RAM, Q8_0 KV, 256K | **109.7** MTP 2 tuned (14 GB expert cache, no mmap); 94.4-98.5 with mmap; 54.3 stock `--fit on`; ~739 tok/s prefill | Undated row, power not stated; the comment itself was not opened. |
| llama.cpp b13023 | [lifeidle matrix, rows 32-35](https://github.com/lifeidle/Qwen4-35B-A3B-Benchmarks/blob/main/assets/BENCHMARKS.md), 2026-12-06 | RTX 3090; Q4_K_M, Q8_0 KV, `--n-cpu-moe 4`, 131,072 | 43.6 plain; 66.8 / 70.1 / 60.1 with MTP 1 / 2 / 3 | A 128K prompt with 256 output tokens; listed, not charted (a heavily offloaded setup). |

**Listed, not charted.**

- thc1006's llama.cpp MTP study ([repo](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090), `c60056df`): a 127.3 tok/s baseline and a 1.354x gain at K=2 on UD-IQ4_XS, on a card overclocked by +100 MHz and +800 MT/s at 420 W. It gives no absolute MTP figure, and its author says it is not comparable with other setups.
- inference.rs on Q4_K_M with the KV cache in host RAM ([llamaperf 96d1fb48](https://llamaperf.com/report/96d1fb48-761a-489c-a9f3-b21d40f681aa)): 115.0 at 32K (118 with the KV in VRAM), 55 at a 983K prompt. A long-context setup, not a speed one.
- Strata on UD-Q4_K_XL over an OCuLink eGPU ([llamaperf cba2d82b](https://llamaperf.com/report/cba2d82b-990b-413a-a387-9fffeb71c610)): 140-180 at 320K. Our quant, a different link; from the report's listing, not the page.
- Qengine, 450 tok/s ([llamaperf 142d069d](https://llamaperf.com/report/142d069d-a904-477d-b904-c6d4f6cd0c06)), and seppia, 598.3 ([lifeidle row 26](https://github.com/lifeidle/Qwen4-35B-A3B-Benchmarks/blob/main/assets/BENCHMARKS.md)): the model and quant of the first are not confirmed, and the second is a block-diffusion peak on one short HumanEval prompt that its own page says is not ordinary decode speed.
- Two or more cards, not comparable with one: vLLM on two 3090s, 172 (FP8 with MTP) and 183 (NVFP4 with MTP) ([doug.sh](https://doug.sh/posts/qwen4-vllm-llamacpp-rtx-3090/)); six 3090s, 172.6 at one request ([localmaxxing](https://www.localmaxxing.com/en/inference-benchmarks/cmxa4wmuy0116r001wmi4hgzu)).
- A "Strata 198 vs llama.cpp 113" post on X: its page would not load and no primary source for it was found, so it is not used.

**Not compared.** Prefill: we have not measured prefill on the 3090 for this model (the model card's prompts were 34-39 tokens), while others report 2,371 (llama.cpp b12973 at 5.5K), 3,678 (FreeToken, fused) and about 3,300 (Strata, 41K in 12.5 s). Long context: ours stops at 32,768 tested. Batch and several requests at once. Quality: no perplexity or task score for our artifact.

### Inkling-2-Mini on the RTX 3090 (2026-11-23)

The V100 artifact runs on the 3090 (WSL, 315 W limit, PCIe Gen4 x16). Its layers 20-23 experts are held as their
exact MXFP8 re-encoding (`--mxfp8-experts auto`, the default on a 24 GB card), which frees 3.7 GiB and reads half the
bytes for those layers: decode 103.5-103.6 tok/s against 100.6 in BF16 (12 greedy chats, ABBA at 8,192 context), and
the largest context grows from 17,408 to 137,216 (89,088 with DSpark and vision; all 262,144 with `--kv-dtype rk4v4`). Plain decode is 104 tok/s; DSpark
averages about the same on chats (103.5) and reaches 115.5 on code. Prefill is 2,410 tok/s at 8.4K tokens with
vision on, 1,090 at 112K (FP16 rings) and 887 at 254K with `--kv-dtype rk4v4`, which fits the full 262,144. Several requests at once: 282 tok/s aggregate at `--max-concurrency 8` (153 at 2, 228 at 4). Natively on Windows (master `311ad169a`, same card and limit) the output is the same; plain decode is 101.4-101.8 tok/s (2% under WSL), prefill 2,421 tok/s at 8.4K with vision, and 277 tok/s aggregate at 8. Details: [Inkling-2-Mini spec, "MXFP8 experts"](../maintainer/inkling2-model.md#mxfp8-experts).

### Re-measured on a stock-power RTX 3090 (2026-10-24)

One session on a rented RTX 3090 at its stock 350 W (Linux, CUDA 12.8, driver 615.71, build
`1d3e508f`), against the artifacts `download-model` fetches. Earlier sections were measured on the
fork host's card, capped at 315 W; the same `ninfer_bench` int8 depth sweep on the 35B read 14-18%
faster here than in September, which is the power limit plus decode work since then. The README
headline carries whichever of a figure's measurements is higher, each with its own date.

| Figure | Model | Method | Result |
|---|---|---|---:|
| Prefill, 4K prompt | Qwen3.8-27B | `ninfer_bench -p 4096 --prefill-cublas --prefill-chunk 4096 --kv-dtype rk4v4 -r 3 --warmup 1` | **3,222 tok/s** |
| Prefill, 4K prompt | Qwen3.6-35B-A3B | same | 8,762 tok/s |
| Decode, one stream | Qwen3.6-35B-A3B | `ninfer_bench -n 512 --kv-dtype rk8v4 --spec mtp --draft-tokens 3 --lm-head-draft -r 3 --warmup 1` | 311.0 tok/s (199.4 without speculation) |
| Decode, C1 / C2 / C4 / C6 | Qwen3.6-35B-A3B | `ninfer_bench --concurrency N -n 128 --kv-dtype int8 --max-ctx 4096 --spec mtp --draft-tokens 3 -r 3 --warmup 1` | 231.1 / 323.0 / 411.3 / **452.8 tok/s** aggregate |
| Prefill, 1K / 4K / 16K | Ternary Bonsai 2 27B | the model card's command (`-p 1024,4096,16384 -n 16 --kv-dtype int8 --max-ctx 20480`) | 2,905 / 2,820 / 2,618 tok/s |
| Decode, tg128 / pp4096, 8K context, `rk4v4` | Qwen3.8-27B | the model card's `ninfer_bench` protocol | 48.7 / 1,771 tok/s |
| Decode, pp2048+tg256, MTP3 + head / DFlash2 K=7 + head | Qwen3.8-27B | same | 150.8 / 262.4 tok/s |
| Chat decode C1, DFlash2 K=7 | Qwen3.8-27B | `tools/bench/run_chat_decode.py`, syv-ai's 8 prompts, 1,024 tokens, INT8, greedy, 2 reps | 136.9 tok/s, 40.8% acceptance |
| Chat decode C1 / C8, MTP3 | Qwen3.8-27B | same | 116.7 / 433.5 tok/s |
| Chat decode C1, DFlash2 K=7 / MTP3 | Qwen3.8-27B | `run_chat_decode.py`, `bench/fixtures/chat_prompts.jsonl` (24), 512 tokens, `rk4v4` | 120.9 / 111.0 tok/s |

The chat-prompt rows came in 2-10% below the README's 2026-10-02 figures (140, 118.9 and 477 on
syv-ai's prompts; 133.5 and 115.4 on the 24 prompts), so the README keeps those. The KV-format
sweep, perplexity and every memory term behind the fit calculator were measured in the same session;
the calculator's engine cross-checks (to the byte without speculation, 0.021% with MTP3 and the
draft head, exact for DFlash-3 on the 35B) are in `docs/config-calculator.test.mjs`.

**Found on the way:** on the 3090 conversion of Qwen3.8-27B, `--spec dflash2` *without*
`--lm-head-draft` stops at load with `linear_topk: unsupported head profile` (its 6-bit output head
has no top-k kernel); with the draft head, as the launchers run it, it works. Qwen3.6-27B's artifact
has no DFlash2 bundle.

### Basalt-learnings options, measured relative to off (RTX 3090, 2026-11-11)

One Vast RTX 3090 session (Linux, driver 580.178.04, 285 W stock power), the `tools/bench/basalt_gpu_verify.sh`
checklist from #383/the "Basalt learnings" PR: each option A/B against the same option off, ABBA,
n = 12 reps, paired median. These are **per-option deltas against off, not absolute tok/s and not a
stacked combined number** -- no single run measured every winning option on at once with a clean
option set (see the PR's own Verification section for why `combined_choice()`'s own attempt at that
is unreliable). Full detail, including identity/quality verdicts, is in `docs/serving.md`'s per-option
table.

| Option | Workload | B/A median | Positive | Verdict |
|---|---|---:|---:|---|
| `--prefill-cpu-share 0.4` | Flash-Next, 2K prefill | **+15.47%** | 12/12 | win, in the tuned profile |
| `--moe-gate-up-registers` | Flash-Next, decode+MTP | **+2.49%** | 9/12 | win, in the tuned profile |
| `--relaxed-drafting 0.5`, DFlash2 | 27B, sampled chat | **+2.32%** | 12/12 | win (changes output distribution; opt-in) |
| `--relaxed-drafting 0.5`, MTP | 27B, sampled chat | **+3.78%** | 12/12 | win (changes output distribution; opt-in) |
| `--gdn-head-map` | Flash-Next, decode+MTP | +0.83% | 9/12 | mild gain, in the tuned profile |
| `--gdn-async-commit` | Flash-Next, decode+MTP | +0.63% | 8/12 | wash, in the tuned launcher configuration (added with `--spec mtp`) |
| `--shared-expert-stream` | Flash-Next, decode+MTP | +0.37% | 7/12 | wash, in the tuned profile |
| `--hot-embedding-rows 8192` | Flash-Next, decode+MTP | +0.46% | 7/12 | wash; VRAM/RAM tradeoff, not in the profile |
| `--moe-precast-input` | Flash-Next, decode+MTP | +0.15% | 7/12 | wash, in the tuned profile (`--moe-gate-up-registers`'s prerequisite) |
| `--ngram-flag-wait` | Flash-Next, decode+MTP | +1.53% | 7/12 | wash |
| `--partial-ram-residency` | Flash-Next, decode+MTP | +1.44% | 6/12 | wash (one outlier rep to +35.86%) |
| `--draft-context-rows 512` | 27B, greedy chat, 1 lane | +0.40% | 12/12 | small win, output unchanged; refused above 1 lane (a real bug found and fixed) |
| `--moe-fused-route` | Flash-Next, decode+MTP | -0.38% | 6/12 | wash/slight negative, not in the profile |
| `--hc-fused-read` | Flash-Next, decode+MTP | -1.00% | 3/12 | wash, not in the profile |
| `--ngram-prefetch` | Flash-Next, decode+MTP | **-16.57%** | 0/12 | regression, avoid |
| `--cpu-verify-misses` (default 6 workers) | Flash-Next, decode+MTP | **-16.70%** | 0/12 | regression, avoid |
| `--ggml-decode-mma` | Flash-Next, decode+MTP | -5.46% | 1/12 | regression; also changes output (quality-kind), unverified without a KLD base |
| `--hc-int8` | Flash-Next, decode+MTP | **-26.42%** | 0/12 | regression; also changes output (quality-kind), unverified without a KLD base |
| `--hc-int8 --hc-fused-read` | Qwen4-35B-A3B UD-IQ4_XS, every expert in VRAM (2026-12-06, A B B A, two passes, five-prompt means) | **+10.3%** plain, **+10.6%** MTP2, **+5.2%** DFlash2 + MTP | 2/2 each | win; on by default on sm_80+ where the expert cache keeps 95% of the experts beside the copies; changes output (weight-level relative RMS 2.2e-3) |
| `--hc-int8 --hc-fused-read` | Qwen4-35B-A3B UD-Q4_K_XL, about 73% of the experts in VRAM (same method) | +2.3% plain, +0.5% MTP2, -4.0% DFlash2 + MTP | mixed | wash: the copies cost 165 expert frames; the default leaves them off here |

The tuned settings (`--profile tuned`, which the launchers use) enables every confirmed win and wash above except
`--hot-embedding-rows` (a deliberate VRAM/RAM sizing tradeoff, not a speed call) and
`--moe-fused-route` (slight negative, excluded conservatively).

Basalt itself is only a design reference here, not a same-hardware comparison: its own published
numbers for `--relaxed-drafting` (docs/serving.md, [Relaxed drafting](../serving.md#relaxed-drafting))
are from its own engine and model on an **RTX 5090**, a different, faster card -- +3 to +20% decode
speed depending on threshold and temperature. This session's RTX 3090 numbers above are in that
same rough direction and range, but the two were never run side by side on the same GPU.

### A Linux AIO bug found and fixed this session, and the tuned profile's absolute numbers (RTX 3090, 2026-11-11)

A second Vast RTX 3090 session (Linux, driver 595.84, 420 W power limit, 64 vCPU, 125 GiB RAM) added
Flash-Next support to `run.sh` (the Linux launcher had none before) and, while getting real numbers
for it, found that `src/core/read_only_file_posix.cpp`'s n-gram volume reads created a fresh Linux
AIO context (`io_setup`) and tore it down (`io_destroy`) on every single read batch. On this box,
`io_destroy` alone averaged ~479 ms a call (most likely TLB-shootdown IPI latency under whatever this
box's virtualization does to vCPU scheduling) and summed to 19.6 s of a 21.07 s decode window for one
150-token request -- `io_setup`/`io_submit`/`io_getevents` together cost about 2.7 s across the same
window. `fio --ioengine=libaio` against the same file never showed this, because it sets up one
context for its whole run and never tears it down mid-benchmark.

The fix (`ThreadAioContext` in `read_only_file_posix.cpp`): one Linux AIO context per thread, created
once and kept for that thread's life, instead of a fresh one per call. Decode on this exact box, same
model, same profile, went from 4.3-5.3 tok/s (n-gram reads alone costing 16.4-18.6 s of each ~19-21 s
decode) to the numbers below (n-gram reads down to 0.05-0.09 s). This is Linux-only code -- Windows's
overlapped I/O has no `io_setup`/`io_destroy` equivalent, so the numbers measured on Windows elsewhere
in this file were never affected by it.

**`qwen38-flash-next tuned` (the launcher default: every Basalt-learnings win above, MTP speculation,
INT8 KV), via `run.sh`, HTTP route, warm (model and `.ngram` volume read once, expert cache warmed by
prior requests), median of 3 reps, 150 generated tokens for decode:**

| Prompt tokens | Prefill tok/s | Decode tok/s |
|---:|---:|---:|
| 845 (~1K) | 1,224 | 91.5 |
| 3,177 (~4K) | 1,477 | -- |
| 7,075 (~8K) | 1,940 | 91.6 |
| 33,444 (~32K) | 1,883 | 102.3 |
| 140,208 (~128K) | 2,069 | -- |

Solo plain (no MTP) decode on the same box, same profile minus speculation, for comparison: ~86-88
tok/s warm. MTP's own solo benefit here is therefore about 1.2x, in the same direction as (if smaller
than) the 1.34x-1.42x this fork measured on Windows (see PR 13 in `docs/maintainer/flash-next-plan.md`).

**Two-lane concurrency (`NINFER_CONCURRENCY=2`), same box, same profile, two concurrent equal-length
requests, 4 reps:** aggregate decode 103-125 tok/s (median ~115) against the solo-MTP baseline above,
about **1.1x** -- short of the project's own 1.15x gate for this mode (`docs/maintainer/flash-next-plan.md`,
PR 16), and for a documented reason, not a mystery: `program.cpp`'s `decode()` runs MTP's speculative
path only when exactly one row is in the round (`sequences.size() > 1` always takes the plain,
multi-row path; see "MTP and lanes" below). Two synchronized, equal-length requests stay
batched together for nearly the whole run, so MTP gets almost no single-row window to run in. Isolating
the two effects on this box: GPU sharing between two *plain* lanes scales to about 1.38x (aggregate
~120 tok/s against solo-plain's ~87), so the weak 1.1x headline is MTP's ~1.2x solo bonus being lost,
not the GPU failing to share decode work across lanes.

**MTP and lanes.** This is a known, documented design choice (`flash-next-plan.md` PR 16: "one
decoding lane runs today's single-row round with MTP"), confirmed in `program.cpp`'s `decode()`:
a round with more than one active row always takes the plain, non-speculative path --
`try_speculate` is never called. A proper fix needs a genuinely batched draft-and-verify across
rows (not just removing that fallback: a naive sequential per-row MTP round would cost roughly
2 x ~20 ms for ~4.6 tokens against today's ~13.5 ms for 2 tokens -- worse, not better, by this
session's own profiled per-round costs). That work was tracked separately, not in this branch --
see the next entry for what that follow-up found.

### Batched multi-row MTP verification: implemented, but gated off by default (RTX 3090, 2026-11-11)

Branch `feat/mtp-multi-row-lanes` (`docs/maintainer/mtp-multi-row-lanes-design.md`) built the
genuinely batched draft-and-verify across lanes the entry above called for, and fixed six real bugs
getting a correct, bitwise-exact version working. A seventh, still open, makes the 2-lane case
*slower* than the plain fallback it was meant to replace, so it ships **behind a new flag,
`--mtp-rows-verify` (needs `--mtp-joint-acceptance`), default off, not enabled in any profile** --
today's measured numbers (above, and the `tuned` profile in general) are unaffected by this branch.
See the design doc's "Finished, built, and tested -- but shipped off by default" section for the
full bug list and the open one's symptoms.

Measured on a fresh Vast RTX 3090 (Linux, same box as the Linux-AIO-fix session above),
`qwen38-flash-next tuned`, HTTP route, warm, four ~3.6-4.1k-token prompts (this repo's own
`docs/performance.md`, resampled per rep so the prefix cache cannot answer), 150-token completions,
median of 4 reps:

| Mode | Decode tok/s |
|---|---:|
| Solo (1 lane) | 96.6 (unchanged from the 91.5-102.3 baseline above -- this branch does not touch the single-row path) |
| 2-lane, `--mtp-rows-verify` off (today's shipped behavior: plain fallback) | ~120.2 aggregate (matches the existing 103-125 tok/s baseline above) |
| 2-lane, `--mtp-rows-verify` on (for measurement only, not shipped on) | ~61.3 aggregate -- one row verifies normally (55-66% acceptance, matching solo), the other's acceptance collapses to near zero every round (bug 7); the slow row drags the pair below even the plain fallback |

The flag-on row is correct (the exactness test still passes bitwise-identical with it forced on),
just slow for the affected row specifically -- not a regression in the shipped default, since it
never runs unless explicitly asked for.

### v0.16.0 release binaries, all three models (2026-10-14)

Measured on the **published v0.16.0 Windows zip** (`ninfer-serve.exe` and `ninfer_bench.exe` from the
release asset, checksum verified), RTX 3090 (`sm_86`), CUDA 12.8, driver 13.4, Windows 11, models from
`models\`. The desktop was attached (1.1-1.9 GiB of VRAM in use) and each block held the GPU lock for
its whole run. 64 GiB of RAM, about 50 GiB free.

Two routes, which answer different questions and must not be read against each other:

- **HTTP route** (`ninfer-serve`, streaming, greedy, thinking off, 512 new tokens, launcher flags, four
  requests per prompt size, medians). Prompts are this repository's markdown, each request with a unique
  first line so the prefix cache cannot answer. "Prefill" is prompt tokens over time to first token, so
  it includes HTTP and scheduling. This is what a user sees.
- **`ninfer_bench`** (Engine route). Decode starts from a **one-token seed on the bundled token corpus**,
  not from a chat prompt, so speculative acceptance is far lower than on real text. These rows
  compare builds and settings, and are not a statement of decode speed in use.

**HTTP route, launcher settings**

| Model and flags | Prompt tokens | Prefill tok/s | First word | Decode tok/s |
|---|---:|---:|---:|---:|
| **Qwen3.8-27B**, DFlash2 K=7 + n-gram copies, rk4v4 KV, cuBLAS prefill (chunk 4096) | 1,268 | 2,101 | 0.55 s | 126.3 |
| | 8,751 | 2,798 | 3.14 s | 125.6 |
| | 29,454 | 2,581 | 11.44 s | 110.2 |
| **Qwen3.8-27B**, MTP3 + draft head, rk4v4 KV | 1,268 | 2,149 | 0.55 s | 115.9 |
| | 8,751 | 2,871 | 3.05 s | 119.4 |
| | 29,454 | 2,628 | 11.23 s | 114.2 |
| **Qwen3.6-35B-A3B**, MTP3 + draft head + Q4 MTP experts, rk4v4 KV, cuBLAS prefill | 1,268 | 5,351 | 0.21 s | 286.2 |
| | 8,751 | 7,481 | 1.17 s | 271.6 |
| | 29,454 | 6,708 | 4.42 s | 281.9 |
| **Qwen3.8-Flash-Next** (preview), MTP 3 drafts, INT8 KV, 32K context | 1,268 | 1,281 | 0.90 s | 112.0 |
| | 8,751 | 2,057 | 4.27 s | 113.2 |
| | 29,454 | 2,328 | 12.69 s | 103.7 |
| **Qwen3.8-Flash-Next**, no speculation | 1,268 | 1,334 | 0.86 s | 83.6 |
| | 8,751 | 2,098 | 4.18 s | 82.1 |
| | 29,454 | 2,355 | 12.53 s | 82.6 |

- The 27B ran with a 131,072-token context and the 35B with 65,536, because these runs were not meant
  to find the largest context that fits.
- **Flash-Next with MTP is 1.34x to 1.38x plain decode** at 1.3K and 8.8K tokens and 1.26x at 29K, with the same
  prefill speed as plain (the drafter costs no measurable prefill here). MTP decode ranges over the four
  requests of a size by about +-10%: 98.9-119.6 at 1.3K, 97.6-122.2 at 8.8K.
- **An exact repeat of the 29K prompt answers its first word in 0.05-0.14 s** on all three models
  (cache hit of 29,445 of 29,454 tokens).
- **A first Flash-Next MTP run measured 584 / 740 / 776 tok/s prefill and 93 / 94 / 87 tok/s decode.
  Do not quote it.** It was the first server started after the machine's RAM had been cleared, so the
  model and n-gram volume files were read from disk; a repeat on a warm file cache gave the rows above.
  The warm-up requests inside the run did not hide it. Measure Flash-Next only after the model and
  `.ngram` volume have been read once.
- Flash-Next prefill climbs with prompt length (1,281 to 2,328 tok/s) because short prompts are
  dominated by loading experts into the cache, which a long prompt amortises.

**Forking a conversation and continuing both branches (prefix reuse), HTTP route, one run.** Sections of
9,000 characters of this repository's markdown (2,400-3,300 tokens each) form a conversation as user
messages with a fixed assistant reply ("Noted.") between them, so branches share an exact token prefix.
Steps run in this order against one fresh server, with `cached` read from the response's
`prompt_tokens_details.cached_tokens` and 24 output tokens per request. Flash-Next ran with MTP and
INT8 KV at 32K context, the 27B with DFlash2 + n-gram copies and rk4v4 at 64K. Both models tokenize
the prompts identically, so the token counts are the same.

| Step (sections sent) | Prompt tokens | Cached | New tokens | First word, 27B | First word, Flash-Next |
|---|---:|---:|---:|---:|---:|
| 1+2 (new conversation) | 5,161 | 0 | 5,161 | 2.05 s | 2.41 s |
| 1+2+3 (continue) | 7,599 | 5,164 | 2,435 | 0.94 s | 1.32 s |
| 1+2+4 (fork from 1+2) | 8,144 | 5,152 | 2,992 | 1.23 s | 1.53 s |
| 1+2+3+5 (continue branch A) | 10,881 | 7,602 | 3,279 | 1.27 s | 1.61 s |
| 1+2+4+6 (continue branch B) | 11,094 | 8,147 | 2,947 | 1.16 s | 1.48 s |
| 1+2+3+5+7 (branch A again) | 14,051 | 10,884 | 3,167 | 1.30 s | 1.56 s |
| 1+2+4+6+8 (branch B again) | 14,284 | 11,097 | 3,187 | 1.32 s | 1.56 s |
| 1+2+3+5 (exact repeat) | 10,881 | 10,872 | 9 | 0.11 s | 0.11 s |
| 1+2+3+9 (late fork from 1+2+3) | 10,746 | 7,590 | 3,156 | 1.32 s | 1.51 s |
| control: the 14,052-token 1+2+3+5+7, different first line | 14,052 | 0 | 14,052 | 5.69 s | 6.47 s |
| control: the 14,285-token 1+2+4+6+8, different first line | 14,285 | 0 | 14,285 | 5.76 s | 6.56 s |

- **Every step reused its parent's prefix.** The cached count equals the parent's prompt (a few tokens
  more or fewer at the reply boundary), and the new tokens are the new section plus a handful. Both
  branches stayed cached side by side: branch A continued after branch B had been created, and a late
  fork from 1+2+3 still found 7,590 tokens after the 1+2+4 branches existed.
- **Cost of a branch step against a cold prompt of the same length:** about 1.3 s against 5.7 s on the
  27B and 1.6 s against 6.5 s on Flash-Next, at 14K tokens, so 4.4x and 4.1x faster to the first word.
- The "cached" percentage rises with depth (68% to 78%) only because the shared prefix grows while each
  step adds one section of similar size.
- **Limits:** one run, one request per step, no thinking, 24 output tokens, one server per model so
  the cache never had to evict, 32K and 64K contexts, and a generated reply that is the same each turn.
  A real agent's changing tool output, edits to earlier turns, and many concurrent conversations are not
  covered here; the agent-rotation and hosted-workload benchmarks in `tools/bench` measure those.

**KV format for the 27B with MTP3.** The launcher's `tuned` profile uses rk4v4 and the C8 profile INT8.
An interleaved INT8 / rk4v4 / rk4v4 / INT8 run (identical flags otherwise) shows:

| Route | INT8 | rk4v4 |
|---|---:|---:|
| HTTP, 1,268-token prompt, decode tok/s | 120.5, 119.5 | 113.1, 112.9 |
| HTTP, 8,751-token prompt, decode tok/s | 118.5, 118.1 | 121.2, 121.1 |
| `ninfer_bench` tg128 (one-token seed), decode tok/s | 107.1, 105.6 (acceptance 55.6%) | 71.5, 71.3 (acceptance 27.5%) |
| `ninfer_bench` tg512, decode tok/s | 128.3, 127.0 (acceptance 74.2%) | 82.4, 82.2 (acceptance 36.4%) |

On real text over HTTP the two formats decode within a few percent of each other (rk4v4 6% slower at
1.3K tokens, 2% faster at 8.8K, with three requests per cell, so this is not a ranking); rk4v4's gain is
memory, which is what lets the launcher offer a larger context. On the `ninfer_bench` corpus rk4v4
is about 33% slower with MTP3, because acceptance halves: the rk4v4 numerics send that synthetic
greedy stream somewhere the draft model predicts worse. Rounds cost the same. We did not look for the
cause. Treat `ninfer_bench` MTP rows as comparable only between runs that use the same KV format.

**Per-layer KV mixes** (`--kv-dtype rk4v4x12,int8x4`, opt-in) sit between these two: on the 27B the
last four full-attention layers carry half of `rk4v4`'s perplexity penalty, so `rk4v4x12,int8x4`
halves it for 22% more KV, and `rk4v4x4,int8x12` matches `int8` in 12% less. Measured on the V100 only
so far (decode 3% faster than `rk4v4` at 40K and 162K; see [tesla-v100.md](../tesla-v100.md)); not yet
on this card, where the `tuned` profile's `rk4v4` would be the one to compare.

**`ninfer_bench`, Engine route** (mean of 5 repetitions after one warm-up; model flags as noted)

| Model | Test | Setting | Result |
|---|---|---|---|
| Qwen3.8-27B | prefill 512 / 4,096 / 16,384 | rk4v4, cuBLAS prefill, chunk 4096 | 2,057 / 3,143 / 2,893 tok/s |
| Qwen3.8-27B | decode 128 / 512 from a one-token seed | DFlash2 K=7 + draft head, rk4v4 | 52.9 / 61.3 tok/s (acceptance 7% / 11%) |
| Qwen3.8-27B | decode 128, no speculation | rk4v4 | 49.0 tok/s |
| Qwen3.8-27B | decode 128 / 512 | MTP3 + draft head, INT8 KV | 107.1 / 128.3 tok/s (the ABBA rows above) |
| Qwen3.8-27B | decode 128, C1 / C8 aggregate | MTP3 + draft head, INT8 KV | 105.7 / 280.0 tok/s |
| Qwen3.8-27B | prefill 4,096; decode 128 / 512 | MTP3 + draft head, rk4v4 | 3,190 tok/s; 73.1 / 84.2 tok/s |
| Qwen3.6-35B-A3B | prefill 512 / 4,096 / 16,384 | rk8v4, cuBLAS prefill, chunk 4096 | 5,479 / 8,468 / 7,749 tok/s |
| Qwen3.6-35B-A3B | decode 128 / 512 | MTP3 + draft head, rk8v4 | 266.3 / 312.7 tok/s |
| Qwen3.6-35B-A3B | decode 512, no speculation | rk8v4 | 204.5 tok/s |
| Qwen3.6-35B-A3B | decode 128, C2 / C4 / C6 aggregate | MTP3 + draft head, INT8, 4K context | 362.4 / 436.1 / 464.3 tok/s |

- `ninfer_bench` has no `--mtp-experts-q4` or `--gdn-state-fp16`, so the 35B rows above run without
  those two launcher flags; the HTTP table runs with them. Both flags are in the HTTP row.
- 27B prefill at 4,096 tokens (3,143 tok/s) sits between the 3,044 of the v0.15.1 comparison
  (master, 2026-10-13) and the 3,222 of the README headline table (2026-10-24). Prefill at 16,384 (2,893) is 2.8%
  above the 2,815 recorded for master on 2026-10-13.
- 35B prefill at 4K is 8,468 tok/s here against 8,848 in the README headline table (4.3% lower); the
  README's 35B section said no 3090 prefill figure had been measured.
- `ninfer_bench` on **Flash-Next is not a good measure**: the expert cache is cold at the start, and
  decode rose from 49 to 75 tok/s over three consecutive 128-token requests in a probe. The HTTP
  table above, with warm-up requests, is the Flash-Next measurement.

**Not measured:** Qwen3.8-27B or 35B at C2-C8 over HTTP, any model with thinking enabled, Flash-Next at
128K context, and a comparison against Strata on the same GGUF (its tools are not on this machine; the
Strata figures in the README are from the earlier campaign).

**Test suite on the same commit** (`master` `50a337e1`, built with `NINFER_CUDA_RDC=OFF`, run with
`tools/run-tests.ps1`, the 27B artifact as `NINFER_TEST_ARTIFACT` and the Flash-Next artifact as
`NINFER_TEST_QWEN4EXP_ARTIFACT`): 207 tests, **197 passed, 6 failed, 4 skipped**, in 57 minutes.

- Skipped: `s3_object_store` (needs a MinIO server), `artifact_ggml_real`, `qwen3_5_loading_real` and
  `qwen4_exp_forward_real` (each needs its own artifact or an explicit argument).
- `qwen3_5_dflash_real` failed first for the wrong artifact ("missing component dflash": it needs the
  35B, which has DFlash v1). With the 35B it failed on "did not reuse its cache snapshot: reused=0"
  because its fixture is a 17-token conversation, too short for the cost-priced cache to restore; with
  a ~200-token prompt the whole test passes, and forked-conversation reuse with `--spec dflash` works
  over HTTP exactly as with MTP. Fixed in #313.
- `qwen3_5_dflash_prefill_real` ("linear_topk: unsupported head profile") needs a 27B whose output head
  is Q8 or FP8; this fork's 27B conversion has a 6-bit head. With upstream's artifact
  (`neroued/Qwen3.8-27B-NInfer` at `1cbd84e7`) it passes, and `ninfer-serve --spec dflash2` without
  `--lm-head-draft` runs on the fork's 27B, so serving is not affected. Documented in #313.
- `artifact_writer_interop` failed on a stale constant: the writer fixture gained a 13th GGML object
  (the MTP drafter's record format, #262) and the C++ test still required 12. It is a test bug, not a
  product one, and is fixed in #312.
- `offloaded_moe_wide` crashed on the real Flash-Next artifact (exit `0xc0000409`) while checking the
  last bank, weight 48, the MTP drafter's `q2_0+q2_0`. That format is narrow-route only by contract
  (`offloaded_sparse_moe.h`), the wide route correctly throws `std::invalid_argument`, and the test
  had no handler, so the throw ended the process without a message. The test sent a bank to a route
  that does not support it; the engine is not at fault, and the drafter runs on the narrow route.
  Fixed in #312 (the wide test now skips that bank, asserts the refusal, and reports exceptions).
- `qwen3_5_moe_real` is environmental: its last stage reserves a 262,144-token context and the test
  harness turns a device-memory shortfall into a skip, which is why ctest listed it as passed and
  skipped. With `NINFER_REAL_TEST_MAX_CONTEXT=32768` and the 35B artifact it runs to `ok`; 65,536 still
  lacks 94 MB beside the desktop.

**DFlash2 measured on this fork (RTX 3090, Qwen3.8-27B groupwise-int, `--kv-dtype int8`,
`--draft-tokens 7`, greedy, 96 new tokens).** Text: 20.0% acceptance, 2.38 tok/round.
Vision (`--vision`, the committed `image_chart` fixture): 85.7% acceptance, 7.00 tok/round,
and byte-identical output to the non-speculative vision run. These are single-prompt smoke
numbers, not a campaign; the [Vision residency](qwen3.8-27b.md#vision-residency-on-rtx-3090-groupwise-int-sm_86)
and per-model pages remain the measured corpus results.

**Speculative decoding is not bit-identical to non-speculative decoding here, it is not required
to be, and every configuration is nonetheless deterministic in itself.** Measured 2026-09-09 by
hashing the generated text of 23 configurations x 3 repetitions
(`scripts/sweeps/dflash2-draft-tokens-realtext.ps1`, `content_sha256`):

- **every configuration reproduced its own output exactly**, 23 of 23, three runs each;
- the width-1 greedy path produced a hash matched by no speculative configuration;
- **DFlash2 and MTP do not match each other**, and DFlash2's output varies with the draft count —
  eight distinct outputs across k = 1..12.

Verification evaluates k+1 columns in one pass while plain decode evaluates one, so the reductions
run in a different order and a near-tie argmax can flip; a different draft count is a different
width and so a different order again. That is why bit-identity to greedy is not a target here: it
would require computing the accepted column with the width-1 kernel on every round, which is the
work speculation exists to avoid. It costs nothing in quality — swapping an MMA tile for a
different reduction order leaves perplexity bit-identical to twelve significant figures — so what
is guaranteed is per-configuration determinism, not cross-configuration equality.

*An earlier version of this section claimed DFlash2 and MTP "produce the same output as each other".
That was inferred from one prompt and is wrong; the hashes above are the measurement.*

<a id="prefill-splits-and-greedy-output"></a>
**Prefill splits are part of the configuration too.** Where a prompt is cut into prefill calls decides
how wide each call is, and calls of different widths can use different kernels and sum in a different
order. A setting that moves a cut can therefore flip a near-tie in greedy output, even on a cold prompt.
`--prefill-chunk` moves the cuts, and so can `--progress-anchor-tokens`, with or without
`--progress-anchors-shared`. With the cuBLAS prefill route on (the default on `sm_70`, `--prefill-cublas`
elsewhere), a step is shortened so that the piece after it is not too narrow for the route (65 tokens on
`sm_70`, 129 elsewhere). An anchor is a fixed stop, so it overrides that. From the code, an 8,232-token
prompt at chunk 2048 on `sm_70` has its fourth cut at about 8,150 without anchors and at exactly 8,192
with them. To compare greedy text between two runs, keep these flags the same in both.
([#843](https://github.com/ashalliants/ninfer-3090/issues/843) is a report of changed wording on a Volta
fork; that these cuts are its cause has not been confirmed on a card.)

**Acceptance on realistic text, which the committed corpus cannot measure.** 27B DFlash2, INT8 KV,
greedy, 256 generated tokens of the model's own prose, medians of three. `bench/fixtures/bench_corpus.ids`
reports a flat 100% at every draft count because it is a curated bank tiled to length; these are the
numbers to quote instead:

| `--draft-tokens` | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 10 | 12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| acceptance | 80.9% | 67.6% | 51.7% | 49.1% | 42.1% | 33.1% | 28.2% | 31.0% | 23.2% | 19.5% |
| tok/round | 1.81 | 2.35 | 2.55 | 2.95 | 3.07 | 2.97 | 2.93 | 3.45 | 3.27 | 3.27 |
| decode tok/s | 47.3 | 55.2 | **58.6** | 58.3 | 57.2 | 51.0 | 50.5 | 47.5 | 39.7 | 39.3 |

Acceptance falls steadily as the window widens, from 80.9% at k=1 to 19.5% at k=12, with one
uptick against the trend at k=7 -> 8 (28.2% -> 31.0%); tokens-per-round plateaus near 3.0 from
k=4 — which is the real reason to recommend four rather than more. MTP3 reaches 58.3 tok/s at 56.0%
acceptance, and MTP3 with `--lm-head-draft` is the fastest configuration measured at 62.9 tok/s.

**Route boundaries are measured here, not inherited.** Two maintainer benches time every
schedule of an Op at the same column count, cold, so a boundary can be chosen from data rather
than from whichever table happened to be live:
`bench/ops/q4_q5_attn_input_schedule_bench.cu` and
`bench/ops/q4_linear_swiglu_schedule_bench.cu`. Both take an explicit per-schedule domain,
because a kernel handed more columns than it supports either corrupts memory (q4_q5
parent_split_fixed past 12) or silently does one column's work at a constant cost and appears to
win everywhere (q4 swiglu gemv_pair, registered for a single column). Cold is the production
regime for these: the Q4/Q5 attention projection alone streams ~35 MB of weights per call
against the 3090's 6 MB of L2.

The Q4/Q5 attention-input table had been dead code since the catch-up -- `resolve_plan` was a
hardcoded chain of upstream's sm_120 boundaries -- and routing through the measured table
exposed a `switch` fallthrough that ran a second kernel over the first. Public-Op cost at T=16
fell 502.8 -> 226.3 us and at T=32 500.7 -> 217.1 us. Q4 SwiGLU's SmallTTiled bound returned to
24, where the tiled kernel and the 40-wide pair tile actually cross (6% at T=25, 14% at T=32).

Concurrent decode extents are what the sm_86 kernel routes are selected for. A decode round covers
`concurrency x (draft window + 1)` token columns, and above the single-token point the cost of a
route is set by its padded tile width rather than by the live column count. Selecting the narrowest
tile that still covers each extent is worth 40% at C4 and C8; C1, whose four columns already sit on
the exact-T routes, is unchanged.

**The upstream DFlash2 corpus numbers are still not reproduced here.** The upstream catch-up
brought the DFlash2 speculative backend (`--spec dflash2 --draft-tokens 7`, Qwen3.8-27B only), and
upstream publishes DFlash2 corpus numbers for their own hardware. Those are deliberately not
added to the findings in this section: only single-prompt smoke numbers exist on a 3090 so
far, and pasting another architecture's corpus results beside them would read as agreement that
has not been measured. DFlash2 rows will be added here once measured on a 3090.

### Handing prefill GEMMs to cuBLAS (`--prefill-cublas`, opt-in)

**Result.** Prompt processing is 43-83% faster again, for +0.156% perplexity. The weights are
materialised as int8 with one scale per row and the GEMM is handed to cuBLAS, which runs this card's
shapes about twice as fast as this fork's own integer mainloop can. Measured on one RTX 3090,
Qwen3.8-27B groupwise-int, `--kv-dtype int8`, both arms on the same build and card in one session:

| prefill tok/s | 1k | 4k | 16k | 51k |
|---|---:|---:|---:|---:|
| shipped integer-activation routes | 1,666.6 | 1,634.4 | 1,503.9 | 1,240.8 |
| **`--prefill-cublas --prefill-chunk 4096`** | **2,379.8** | **2,988.7** | **2,609.0** | **1,904.1** |
| change | +42.8% | +82.9% | +73.5% | +53.5% |

Decode is untouched (45.1 against 45.7 tok/s, the route is gated to calls of at least 129 tokens,
above the widest 128-column verify round), and the workspace grows from 155.6 MiB to 661.2 MiB.

**It is off by default because it is a quality trade, not a free win.** cuBLAS reduces over the
whole of K, so it cannot see a scale per 64 columns: the weight carries one scale per row and the
activations one per token. Perplexity on `ninfer-ppl-1m-v1` (quick preset, kv int8) against 4.343155
for the integer route:

| | perplexity | change |
|---|---:|---:|
| MLP and out_proj on the route | 4.346284 | +0.072% |
| plus the attention and GDN input projections | 4.349944 | +0.156% |

The second step is `--no-prefill-cublas-projections` to decline. For scale, this fork has accepted a
trade at +0.082% and rejected one at +0.69%.

**Two things had to be true for the quality to land there.** The weight side is cheap because int8
buys four more bits per code while only losing per-group scale granularity: measured on the real
artifact it costs 9.7e-3 to 1.1e-2 relative L2 (the median per projection kind; the worst single
tensor is 1.5e-2), against the 9e-3 to 2.0e-2 this fork already accepts from per-group activation
quantisation (`tools/w4_row_scale_error.cpp`, using the route's own row scale with channel
equalisation off). An earlier figure of 8e-3 to 1.0e-2 came from a clipping search the route cannot
perform, and was the best case rather than the route. The activation side was
*not* cheap until the channels were equalised -- activation outliers concentrate in a few input
channels, so a token's absmax is set by those and everything else is quantised against far too
large a step. Folding a per-channel scale out of the activations and into the weights is exact
(`X[j,t]/s[j]` with `W[i,j]*s[j]` leaves the product unchanged) and took the cost from +0.474% to
+0.072%.

**Chunk size is the knob.** The dequantise pass is weight-sized and the GEMM token-sized, so the
route wants a large `--prefill-chunk` and the two settings belong together. The trade-off table,
including what each chunk costs a concurrent decode lane, is in
`src/ops/linear_swiglu/q4cublas/w4_cublas_prefill.h`.

### Integer activations for every registered prefill projection

**Result.** Prompt processing is 22-29% faster than the previous state at every context length:
the attention and GDN projections now reach the s8 tensor cores that only the MLP pair used, and
the schedule they share stopped re-streaming the weight matrix once per 128 tokens. Measured on one RTX 3090 at 315 W, Qwen3.8-27B groupwise-int, `--kv-dtype int8`,
`ninfer_bench -r 3 --warmup 1`, all three arms on the same build and card:

| prefill tok/s | 1k | 4k | 16k | 51k |
|---|---:|---:|---:|---:|
| `--no-prefill-a8` (every projection A16) | 1,008.5 | 995.4 | 946.9 | 836.4 |
| previous state (integer MLP only, 128-token tile) | 1,303.2 | 1,277.5 | 1,195.1 | 1,022.9 |
| every registered projection, 128-token tile | 1,529.8 | 1,493.3 | 1,382.3 | 1,153.3 |
| **every registered projection, widened tile** | **1,684.9** | **1,648.5** | **1,521.8** | **1,242.7** |
| change against the previous state | +29.3% | +29.0% | +27.3% | +21.5% |

Three routes were added, in the order their Nsight share justified — a 4,096-token prefill spends
749 ms of 3,280 ms in the GDN input projection, 346 ms in the two output projections and 209 ms in
the attention input projection:

| route | shape | per-Op, T=1024 | end to end, pp4096 |
|---|---|---|---|
| attention o_proj and GDN out_proj | Q5 [5120,6144] LinearAdd | 1,097.7 → 827.4 us | +3.0% |
| GDN input projection | Q4 [4096,5120] + Q5 [12288,5120] | — | +10.1% |
| attention input projection | Q4 + Q5 [7168,5120] | — | +1.6% |

They share one schedule (`src/ops/common/rowsplit_a8_mma.cuh`): the 128x128 tile the MLP routes
measured, with the codec and the output mapping as template parameters. Both input projections are
two parents over one activation, so each quantises its input once for all its launches — O(K*T)
against the GEMMs' O(N*K*T).

**Quality.** Quick corpus, same build: 4.342982 with `--no-prefill-a8` against **4.343155** with
every integer route on, **+0.004%** — inside run-to-run noise, and inside the +0.05% this fork
requires before a lossy route is default-on. Relative L2 against the FP64 oracle is 0.010-0.020
across every destination range, against the 0.04 allowance A8 activation compute is held to.
Decode is untouched (45.8 against 45.6 tok/s at tg128): the routes admit only full 128-column
prefill tiles, so decode and partial chunks stay on A16.

**The token tile, and why it was hiding.** Ablating the probe at the gate_up shape, T=512, gives
the decomposition that explains the whole schedule -- each row removes one cost and keeps the MMA
count identical:

| | us | |
|---|---:|---|
| complete kernel | 2,068 | |
| minus the activation and weight scale reads | 1,918 | the rescale's loads are ~7% |
| minus the per-group rescale entirely | 1,856 | the rescale is ~10% |
| minus the A-fragment shared reads | 1,423 | **assembling A is ~21%** |
| minus the B-fragment reads as well | 1,424 | B is free: one 128-bit load per n-tile |
| minus the MMAs, keeping every load | 1,377 | |
| minus the MMAs *and* every shared read | 1,378 | **streaming alone is 67% of the kernel** |

So these kernels were never compute-bound, and what generates the traffic is the token tile: a
block covering BN tokens re-streams the entire weight matrix once per column block, eight times
over at the production chunk of 1,024. Widening it is worth more than everything else attempted:

| tile (rows x tokens) | us at T=1024 | TOP/s |
|---|---:|---:|
| 128 x 128 | 4,265 | 85.6 |
| 128 x 256 | 3,702 | 98.6 |
| **64 x 512** | **3,060** | **119.3** |

A grid swizzle to let L2 serve the repeated passes measured within 0.5% of nothing: the passes have
to be removed, not cached. gate_up is the exception that proves the rule -- its gate/up pairing
fixes the row tile at 128 and so caps it at 256 tokens, where the tile it gains does not pay for
the operand assembly it would lose, so it keeps its own kernel.

**What is still missing, measured against a tuned kernel rather than against a microbenchmark.**
`tools/int8_gemm_reference_probe.cu` runs cuBLAS's own int8 GEMM (IMMA, TN, s32 accumulate) over
these shapes on this card. It solves a strictly easier problem -- 8-bit weights, no unpack, no
per-group scale, no fused epilogue -- and it reads *twice* the weight bytes our int4 codes do, so
it is an upper bound rather than a like-for-like rival. At T=1024:

| shape | cuBLAS int8 | this fork's W4A8 | ratio |
|---|---:|---:|---:|
| gate_up 34816x5120 | 237.5 TOP/s | 95.5 | 2.5x |
| down 5120x17408 | 176.1 TOP/s | 100.1 | 1.8x |
| out_proj 5120x6144 | 176.7 TOP/s | 93.3 | 1.9x |

That reading also corrects the ablation above: cuBLAS finishes the entire gate_up GEMM in 1,537 us,
less than the 1,711 us our schedule spends on streaming *alone* at the same shape and tile. The
streaming is not a hardware floor, it is our streaming -- a 2-stage pipeline over 16 warps with the
A fragments assembled from per-lane 2-byte loads. Everything cheap has now been tried against it:
pipeline depth 2 -> 4 is worth 3.9%, interleaving the B loads with the MMAs -1.9%, occupancy 6%,
grid swizzle 0.5%, operand layout ~17% (and that one needs a repack this engine does not allow).
What is left is not a knob but a mainloop: register-level double buffering, `ldmatrix`, and a
swizzled shared layout, which is what CUTLASS-class kernels -- and the Marlin kernel the vLLM
stacks use -- are built out of.

**What did not pay, so nobody re-walks it.** `TODO.md`'s long-standing explanation for these
kernels running at ~30% of the INT8 ceiling — 124 registers holding the SM to 16 of 48 warps — is
not what costs the time. `tools/w4a8_rowsplit_probe.cu` measures the alternatives at the gate_up
shape, T=512:

- **Doubling occupancy buys 6%.** A 64x128 tile compiles to 55 registers and genuinely runs 2
  blocks per SM (32 of 48 warps, confirmed with `cudaOccupancyMaxActiveBlocksPerMultiprocessor`):
  1,890 → 1,785 us, against the 40% `ncu` estimated.
- **Smaller tiles past that lose badly**: 128x64 at 63 registers measures 2,844 us, 1.5x worse.
- **Layout is worth nothing without a repack.** Streaming the weights with `cp.async` in their
  RowSplit order, packed nibbles in shared and the scales as an async ring — everything the
  fragment-order probe won except permuting the weights — measures 1,726 us against production's
  1,701. `tools/w4a8_real_weight_probe.cu` puts the fully repacked layout at 1,566 us with
  per-group scales, so the whole layout lever is ~8%, and a permuted copy of the 27B's two MLP
  matrices is ~9.7 GB on a 24 GB card. The 1,415 us headline needs per-token activation scales,
  whose relative L2 reaches 12.9% on outlier-heavy inputs against 0.9-2.0% per group.

### Small-T tensor-core kernels for verify and cohort decode

**Result.** Qwen3.8-27B MTP3 decode is 1.5x faster at C1 and 1.7x at C8 than v0.9.1, with
perplexity bit-identical. Measured before/after on one rented RTX 3090 in one session: Linux,
CUDA 12.8, 350 W, INT8 KV, MTP3 with the optimized draft head, CUDA Graphs, greedy unless noted.

| workload | v0.9.1 | small-T kernels |
|---|---:|---:|
| thinking-off chat, C1 (their 8 prompts, C × 1000 / mean TPOT) | 74.6 tok/s | **113.2 tok/s** |
| thinking-off chat, C1, temperature 0.7 | 72.6 tok/s | **112.8 tok/s** |
| thinking-off chat, C8 | 268.6 tok/s | **460.4 tok/s** |
| reasoning cohort C1 / C2 / C4 / C8 decode | 63 / 89 / 137 / 221 | **93 / 168 / 271 / 376** |
| `ninfer_bench` plain / MTP3 | 39.98 / 53.96 | **47.15 / 85.29** |
| perplexity, quick corpus | 4.342425 | 4.342425 |

The thinking-off prompts are
[syv-ai/qwen38-27b-rtx3090](https://github.com/syv-ai/qwen38-27b-rtx3090)'s
`bench/prompts_real.jsonl`. That project serves the same model on the same card through patched
vLLM, and reports 111-124 tok/s at C1 and 407.3 at C8 with the same metric. Their card is capped
at 250 W and they report 5-8% run-to-run spread, so C1 is parity and C8 a lead, measured on
different machines.

**Why the round cost too much.** An MTP3 verify is four token columns and a C8 cohort round is 32.
The profile attributing an MTP3 round against a plain decode step
(`scripts/sweeps/decode-step-profile.sh 27b-decode 27b-decode-mtp3`) had the round at 38.2 ms
against a 24.8 ms step, about 1.5x. vLLM/Marlin pays 1.14x for the same round on this card. The
extra time sat in four families: Q4 gate_up, the Q5 residual projections, and the GDN and
attention input projections. At four columns they ran either SIMT split kernels, whose cost grows
with every column, or a Q4 small-T MMA that was instruction-bound. The round is now 25.7 ms
against a 22.3 ms step, 1.15x.

**What changed**, cold single-kernel medians in us, from the schedule benches
(`bench/ops/*_schedule_bench.cu`):

| Op (27B shape) | T | v0.9.1 route | now |
|---|---:|---:|---:|
| Q4 gate_up, 34816 × 5120 | 4 | 200.7 | **120.8** |
| | 32 | 444.4 (c40 tile) | **~205** |
| Q5 down, 5120 × 17408 | 4 | 99.3 (split2) | **82.9** |
| | 32 | 289.8 (best MMA tile) | **144.4** |
| Q5 out, 5120 × 6144 | 4 | 38.9 (split2) | **34.8** |
| | 32 | 105.5 (best MMA tile) | **55.3** |
| GDN input, Q4 4096 + Q5 12288 rows | 4 | 100.4 (independent) | **78.8** |
| | 32 | 263.2 (grouped c32) | **153.6** |
| attention input, Q4 7168 + Q5 7168 rows | 4 | 90.1 (parent split) | **68.6** |
| | 32 | 191.5 (r32/c32) | **135.2** |

- **Bank conflicts.** The Q4 small-T MMA staged its code rows 256 B apart, an 8-way shared-memory
  bank conflict on every A load. Padding the rows was worth 9.6% at C1 on its own.
- **Permuted k order.** The MMA's k slots may be any permutation of a group, provided A and B agree.
  Giving each lane sixteen contiguous k makes its A operand one 64-bit code load, decoded to bf16
  by a magic-bias `byte_perm` with no int-to-float, and its B operand two 128-bit loads with no
  `ldmatrix`.
- **A Q5 counterpart** (`q5_small_t_mma.cuh`) folds the high-bit plane into the same decode. It
  replaces split2 from T=3 and the MMA tiles to 32 columns, for the residual projections, GDN
  value/z and attention gate/value.
- **Wide extents share activation slabs** (`ops/common/small_t_layout.cuh`). At 32 columns and one
  16-row tile per CTA, gate_up re-read ~713 MB of staged activations per call against 89 MB of
  weights. Two to four row tiles per CTA now share each staged slab, and at 24 columns each warp
  feeds one B fragment to two tiles.
- **The fused GDN conv projection is gone.** Batch-1 widths 1-3 and 5-6 of the GDN conv
  forms ran a fused SIMT projection that lost at every width: 95.2 against 80.9 us at T=1, and
  162.8 against 85.0 at T=5. At T=5 that was 4.8 ms of a four-draft-token round. Removing it made
  plain decode 5% faster, and four or five draft tokens stopped costing more than they return.

**Measured and rejected**, so nobody re-runs them:

| idea | result |
|---|---|
| split-K across CTAs for the 5120-row Q5 shapes | 0-2.5% at narrow T; not worth a workspace |
| magic-bias decode alone, before the k permutation | neutral in situ |
| 2- and 3-stage cp.async rings for the narrow Q4 tile | slower; occupancy is the latency hiding |
| deeper rings through dynamic shared memory (to 4 stages, 99 KB) | slower at every shape: occupancy loss outweighs the hidden latency |
| two tiles per warp at 16 and 32 columns | slower (kept only at 24, where it wins 14%) |
| `cp.async ... L2::256B` prefetch hint on weight loads | neutral |
| a 40-65K-row prefix of the frequency-sorted draft head | acceptance 62.7% -> 56.5% at 40,960 rows; net 4% slower |
| drafting with the full output head | +2% acceptance for 4 ms more per round |
| programmatic dependent launch to hide kernel ramp | needs sm_90; compiled out on `sm_86` |

The 40,960-row row shows how much acceptance the rarer rows carry, and the full-head row bounds what
the rows past 131,072 can add at this prompt mix (+2%). `--draft-context-rows` (opt-in,
[serving](../serving.md#draft-head-context-rows)) adds only the ones a request actually holds: up to
2048 rows of the full head chosen by id, aimed at names and identifiers that a prompt introduces and
the output repeats. Each draft call reads those rows from the full head (Q8: about 5 KB a row at the
27B's hidden size, so about 10 MB for 2048 rows, against the full head's 1.27 GB). With a full set
each row is read once per call, whatever the draft width; with fewer rows the kernel splits the
draft columns across block rows to fill the card and re-reads each row once per block row, so a
call reads at most about 2048 + `C` rows' worth for `C` rows (never more than twice the full-set
read). Not measured on the RTX 3090 yet; `ninfer_qwen3_5_context_rows_real_test`
reports both acceptance rates.

What is left at C1 is mostly ramp-up and drain at the ~500 kernel boundaries of a round (the
Q5 residual kernels reach 68-82% of their streaming floor, gate_up 89%).

**What is left at C8 is not tensor-core rate, though this page said so for a cycle.** The claim was
that gate_up at T=32 runs at about 68% of the card's measured bf16 MMA peak -- 205 us against a
139 us tensor floor -- which reads as a kernel most of the way to saturating its tensor cores.
Counters disagree. `ncu` on the T=32 gate_up kernel, Windows RTX 3090 at 315 W:

| | BF16 small-T | int8 small-T |
|---|---:|---:|
| tensor pipe active | **38.3%** | 21.0% |
| L1/TEX throughput | 36.4% | 73.5% |
| DRAM throughput | 39.4% | 42.7% |
| warp occupancy | 30.9% | 45.4% |

Nothing is near saturation in the BF16 column: tensor, L1 and DRAM all sit within three points of
each other around 38%, at 31% occupancy, which is the signature of a latency-bound kernel rather
than one limited by any unit. The 68% figure compares against a computed floor, not against a
measured pipe, and the two do not agree.

That distinction decided a real experiment. An int8 tensor-core route for this Op was built on the
strength of the old reading, since s8 MMA is about 4.7x the bf16 rate on this hardware. It
delivered 4-6%, not 4.7x, and the right column above says why: it did exactly what a denser MMA
should, halving tensor-pipe pressure from 38.3% to 21.0%, but that pipe was never the constraint,
and the cost of getting there landed on L1 at 73.5%. See
[the quality-trade notes](../maintainer/quality-trade-experiments.md) and
`src/ops/linear/q4/q4_small_t_mma_i8.cuh`. Work aimed at C8 should target operand movement and
occupancy; a wider tile that puts more work in flight is the lever the counters actually point at.

**Reproduce.** Build both trees with `-DNINFER_BUILD_APPS=ON -DNINFER_BUILD_BENCHMARKS=ON` and run
each harness against both `ninfer-serve` binaries on one card, interleaved in one sitting:
`tools/bench/run_qwen38_replayssm_cohort_sweep.py` for the cohort, and for the thinking-off numbers

```bash
python tools/bench/run_chat_decode.py --model models/qwen3_8_27b.ninfer \
  --prompts prompts_real.jsonl --concurrency 1 --reps 2 --out chat-decode \
  --arm base=/path/to/old/ninfer-serve --arm new=./build/apps/ninfer-serve
```

with the eight prompts of syv-ai/qwen38-27b-rtx3090's `bench/prompts_real.jsonl` (that file is
theirs and is not vendored here). `--concurrency 8` gives the C8 row. Both report decode as
C × 1000 / mean TPOT from the server's own request log.

### Integer-activation MLP at decode (`--mlp-a8-decode`, opt-in)

Qwen3.8-27B on `sm_86`, off by default. The MLP gate_up projection already runs its full prefill
tiles through the s8 tensor cores; this flag extends that to the widths a cohort round decodes at,
quantising activations to s8 with one scale per (token, 64-k group) and feeding
`mma.m16n8k32.s8.s8.s32`. It buys a little speed and costs a little fidelity.

**The Op, paired against the BF16 small-T kernel inside one sitting** (the card drifts several
percent between sittings, so only the pairing is meaningful), cold, median of 15:

| columns | 8 | 12 | 16 | 20 | 24 | 28 | 32 |
|---|---|---|---|---|---|---|---|
| run 1 | +10.7% | -5.8% | -3.4% | -4.8% | -4.8% | -5.0% | -4.5% |
| run 2 | +7.5% | +4.3% | -0.7% | -5.9% | -6.1% | -4.0% | -6.4% |

It wins from sixteen columns up and loses at eight, so the route is admitted for 16..32 columns
only and every narrower width stays on the BF16 kernel. A cohort round reaches those widths through
concurrency: eight lanes verifying four MTP columns each is thirty-two.

**End to end it is worth about a percent.** Eight concurrent thinking-off chat requests, MTP3,
INT8 KV, greedy, four interleaved repetitions: 431.5 tok/s by default against **437.0 tok/s**
(+1.28%) with the flag. That is the expected size: gate_up is roughly a quarter of a C8 round, so
four to six percent off it arrives as one percent overall. The flag won three of the four paired
repetitions and tied the fourth, against a spread of about 1.7% within the unflagged arm alone.

**What it costs.** Output changes -- this is a lossy trade, not a free one. Against an FP64 oracle
the Op measures 0.0080 to 0.0371 relative L2 across 2..32 columns, inside the 0.04 allowance the
integer-activation path is held to everywhere else in the tree. Corpus perplexity cannot see this
trade at all: the route is admitted only in the verify phase, and `--corpus`/`--text` scoring runs the
prefill phase, so `ninfer-perplexity` reports the same score with and without the flag. Its
`--kld-base` gate decodes through the verify forward and can reach the route at a wide enough
`--decode-window` ([`docs/perplexity.md`](../perplexity.md)). Judge it on the oracle bound
and on your own outputs. It does nothing for single-stream use, where one request decodes one
column per step, far below the sixteen the route needs.

### Earlier baselines (v0.9.1, a different RTX 3090 host)

Measured before the small-T kernels and before the cuBLAS prefill route, on a different host from
the sections above; compare within a table, not across sections. Qwen3.8-27B, INT8 KV, ReplaySSM,
MTP3, CUDA Graphs.

**Long-output cohort.** Every request generated 1,024 tokens from a 29-34-token prompt with an
8,192-token per-request context, so each sequence reached roughly 1,053-1,058 tokens. This is a
long-output/decode benchmark, not an 8K-prompt test. C1 used an 8,192-token shared KV pool; C2-C8
used 16,384 tokens so every requested output could be admitted simultaneously.

| Cohort | Total output | End-to-end throughput | Decode throughput | MTP acceptance | Mean TTFT | Peak VRAM |
|---:|---:|---:|---:|---:|---:|---:|
| C1 | 1,024 tokens | **77.84 tok/s** | **78.71 tok/s** | 71.27% | 133 ms | 19,475 MiB |
| C2 | 2,048 tokens | **94.75 tok/s** | **96.04 tok/s** | 62.17% | 225 ms | 19,919 MiB |
| C4 | 4,096 tokens | **136.43 tok/s** | **139.91 tok/s** | 66.15% | 420 ms | 20,247 MiB |
| C8 | 8,192 tokens | **240.34 tok/s** | **250.26 tok/s** | 69.74% | 866 ms | 20,903 MiB |

**Prompt processing.** 4,362 fresh input tokens per request, 512-token prefill chunks, prefix reuse
disabled, 16 generated tokens so the run measures prefill rather than decode.

| Cohort | Total fresh input | Aggregate prefill | Active-prefill speed | Mean TTFT | Peak VRAM |
|---:|---:|---:|---:|---:|---:|
| C1 | 4,362 tokens | **861.51 tok/s** | 893.98 tok/s | 4,893 ms | 19,114 MiB |
| C2 | 8,724 tokens | **853.86 tok/s** | 883.95 tok/s | 7,478 ms | 19,697 MiB |
| C4 | 17,448 tokens | **847.26 tok/s** | 874.49 tok/s | 12,692 ms | 20,894 MiB |
| C8 | 34,896 tokens | **844.10 tok/s** | 870.94 tok/s | 23,028 ms | 23,207 MiB |

`Aggregate prefill` is total fresh input divided by the complete request-wave time, the user-facing
number. NInfer processes one long prefill at a time: cohort batching accelerates decode but does not
multiply prompt ingestion, so C1-C8 stay near 844-862 input tok/s while queued requests raise mean
TTFT. `Active-prefill speed` excludes queue waiting.

### Recommended configurations (RTX 3090, Qwen3.8-27B)

Every flag below is measured elsewhere in this file or in
[quality-trade-experiments.md](../maintainer/quality-trade-experiments.md). Nothing here is a guess.

**Fastest at one stream, when context beyond ~130K is not needed:**

```
--spec dflash2 --draft-tokens 7 --lm-head-draft --prefill-cublas --prefill-chunk 4096 --kv-dtype rk8v4 --embedding-q4 --gdn-state-fp16
```

Prefill about 1.7x and decode about 1.39x against the previous defaults. Costs +0.156% perplexity
from the cuBLAS route, +0.083% from rk8v4, and nothing measurable from the other two.

**Longest context, still fast:**

```
--spec mtp --draft-tokens 3 --lm-head-draft --prefill-cublas --prefill-chunk 2048 --kv-dtype rk8v4 --embedding-q4 --lm-head-q6 --gdn-state-fp16
```

**200,000 tokens of context, verified by loading it.** MTP rather than DFlash2 because DFlash2's
draft weights and its refusal of `--lm-head-q6` cost about 65K tokens between them -- the same
configuration on DFlash2 loads at 130K and fails at 150K (needing 4.79 GB against 4.46 free) and at
200K (6.09 GB against 4.45). Chunk 2048 rather than 4096 because the larger chunk costs ~300 MiB of
workspace for its last 4% of prefill, and at this context that is the binding constraint.

**Why these flags and not others:**

| flag | what it buys | what it costs |
|---|---|---|
| `--kv-dtype rk8v4` | 23% less KV than int8 — 26,112 B/token against 33,792 | +0.083% perplexity, ~1% decode |
| `--embedding-q4` | +24.3K tokens of context | nothing measurable (−0.062%, inside noise) |
| `--lm-head-q6` | +12.9K tokens of context | +0.012%; **incompatible with DFlash/DFlash2** |
| `--gdn-state-fp16` | halves the host state image, modest C8 gain | nothing measurable |
| `--prefill-cublas` | prefill 1.63x–1.83x | +0.156% perplexity, ~500 MiB workspace |
| `--lm-head-q4` | +24.3K tokens | **+0.69%** — larger than every KV format; not recommended |
| `--kv-dtype nvfp4` | 45% less KV than int8 | +0.36% perplexity, 12% slower decode |

**With vision**, add `--vision --vision-residency overlay`: the overlay residency keeps the tower in
host memory and borrows device memory per image, which is what preserves the context budget above.
Note that `--lm-head-q4` was silently skipped under overlay vision before 2026-09-14; `--lm-head-q6`
and `--embedding-q4` transcode in the materializer and are captured from the final bytes, so they
compose with it correctly.

### Choosing a speculative backend by concurrency (RTX 3090, Qwen3.8-27B)

**Superseded from three lanes:** on mixed work with the tuned settings MTP3 is faster at three and four lanes and
has been the default there since [2026-12-24](#qwen38-27b-mtp-by-default-from-three-lanes-2026-12-24).

**DFlash2 at K=7 is faster than MTP3 wherever it fits, and it stops fitting at C8.** Aggregate
decode tok/s through the serving route, thinking off, greedy, decode time taken from the server's
request log rather than a wall clock:

| C | MTP3 | DFlash2 K=7 | change | tokens/round, MTP3 / DFlash2 |
|---:|---:|---:|---:|---|
| 1 | 135.0 | **187.1** | +38.6% | 3.51 / 5.57 |
| 2 | 238.2 | **313.5** | +31.6% | 3.51 / 5.82 |
| 4 | 387.4 | **406.2** | +4.9% | 3.54 / 5.63 |
| 8 | **522.8** | does not fit | — | 3.53 / — |

The lead shrinks with concurrency because speculation pays by making a multi-column round cost about
one sweep of the weights, and batching already amortises that sweep across lanes, so the baseline
catches up. Acceptance itself does not degrade: tokens per round holds flat at every level.

What stops it at C8 is memory. The DFlash2 artifact carries the draft model — 18.3 GiB of weights
against 16.7 — and the runtime reservation then needs 4.64 GB where 3.78 GB remains. A 4096-token KV
still needs 4.24 GB; only 2048 fits, which is too little for eight streams to do useful work.

**K is workload-dependent.** Swept on realistic generation, mean of a reasoning, a code and a
summarisation prompt: K = 3/4/5/6/7/8/9/10/12 gives 128.0/146.0/159.0/169.6/**172.3**/163.7/163.3/
160.2/159.2 tok/s. The peak is 7, matching the published shape `E = (1 - a^(K+1))/(1 - a)` and the
5–8 band reported for EAGLE-class drafters. But the mean hides real spread — the reasoning prompt
keeps improving to K=12 (204.5) while summarisation collapses there (119.6) — so a deployment
serving one kind of work should sweep its own K. A synthetic corpus is no guide: `bench_corpus.ids`
picks K=15, which loses on real generation.

**DFlash2 also forfeits `--lm-head-q4/q6`**, which DFlash's candidate top-k cannot read
(`src/models/qwen3_5/load/storage_trades.cpp`). Between the extra weights and the lost head trade it
costs about 65K tokens of context on this card -- 130K against 200K, both verified by loading -- so
the choice between it and MTP3 is a speed/context trade, not a free upgrade.

### Choosing the draft count (RTX 3090, Qwen3.8-27B)

The MTP draft count is a trade on what the output looks like. Each round verifies K+1 columns and
runs K draft-head steps whether or not the drafts survive, so a larger K pays only where the head
keeps guessing right. Measured on the RTX 3090, Qwen3.8-27B, `rk4v4` KV, `--lm-head-draft
--lm-head-q6 --embedding-q4 --gdn-state-fp16`, greedy, 512 generated tokens, one stream (decode
tok/s; tokens emitted per round in parentheses):

| `--draft-tokens` | edit code (copies the prompt) | write new code | explain a concept | short story |
|---:|---:|---:|---:|---:|
| (none) | 47.3 | 47.5 | 47.5 | 47.6 |
| **3** | 141.9 (3.9) | 118.2 (3.3) | 102.1 (2.8) | 77.1 (2.1) |
| 5 | 177.7 (5.7) | 124.8 (4.0) | 95.6 (3.1) | 75.1 (2.4) |
| 7 | 226.0 (7.4) | 130.6 (4.3) | 103.9 (3.4) | 67.7 (2.2) |
| 9 | 226.4 (8.8) | 129.9 (5.0) | 91.3 (3.5) | 56.3 (2.2) |
| 11 | 244.4 (10.4) | | | |
| 15 | 262.6 (12.5) | 114.7 (5.4) | 75.1 (3.5) | 47.6 (2.2) |

Three stays the default: it is best or within 2% on prose, and larger counts lose up to 38% there.
When the output mostly reproduces the input -- refactoring, renaming, applying an edit and
returning the whole file -- the draft head predicts it almost perfectly and every extra position is
nearly free, so 11 to 15 is up to 1.85x faster than three. For a coding assistant that mostly
writes new code, seven is about 10% faster than three. The former MTP-only context lookup added
nothing on top of MTP there: the head already copies (K=15 with and without `--lookup-ngram 8`:
262.4 and 262.6 tok/s, the same tokens per round). It verified at the same width as the head, so
it could never widen a round; it has been removed in favour of
[n-gram copy drafting](#n-gram-copy-drafting-rtx-3090-qwen38-27b), which verifies a copy wider than
the neural window. For comparison, DFlash2 at its default seven is still faster at one
stream on the same runs (268.5 tok/s editing code, 115.7 explaining); MTP is the backend that fits
the full context and a second lane. Draft counts of eight and above add a second CUDA Graph
topology class on the 27B (its wide verify moves between the prompt and chunked attention routes),
which reserves about 64 MiB more per lane.

DFlash2 accepts every draft count from 1 through 15. Seven is the checkpoint recommendation and the
best mean on this card; the sweep behind it is in
[Choosing a speculative backend by concurrency](#choosing-a-speculative-backend-by-concurrency-rtx-3090-qwen38-27b).
DFlash2's `--lm-head-draft` is within noise of unset at every count and can be left off.

### Per-round draft count at concurrency 4: measured, not built (RTX 3090, Qwen3.8-27B)

The question was whether a controller that picks each round's draft count from measured draft
survival (upstream's `--adaptive-mtp`) would beat a fixed count under mixed traffic. At C4 it would
not, by much. RTX 3090, greedy, 512 tokens, two prompts of each type, decode tok/s from the request
log (C x 1000 / mean TPOT), one run per cell, so differences under about 5% are noise.

Four lanes of four different content types at once (two rounds of the set), 8,192 context:

| backend | K=2 | K=3 | K=4 | K=5 | K=7 | K=10 |
|---|---:|---:|---:|---:|---:|---:|
| MTP | 294 | **341** | 268 | 276 | 256 | |
| DFlash2 | | 308 | | 285 | 286 | 157 |

Four lanes of one type each (so each cell is that type's own best case):

| content | MTP K=3 | MTP K=7 | DFlash2 K=3 | DFlash2 K=7 | DFlash2 K=15 |
|---|---:|---:|---:|---:|---:|
| edit code (copies the prompt) | 410 | 469 | 395 | **502** | 408 |
| write new code | **367** | 317 | 342 | 355 | 188 |
| explain a concept | **302** | 212 | 281 | 222 | 104 |
| short story | **229** | 150 | 201 | 157 | 65 |

The same shape holds with an 8.4k-token shared source-file prefix and every prompt primed into the
prefix cache (100% checkpoint hits, so the four lanes start together), MTP only: mixed K=2/3/5/7 =
286/**335**/294/296; edit code 401/424/445 at K=3/5/7, and K=3 best for new code (356 against 303 at
K=7), explanation (282 against 208) and story (256 against 161).

What this says:

- **K=3 is right for everything but code edits, at any context length tried.** Wider K stops paying
  at C4 even for copy-heavy output, where one stream preferred K=15 (381 against 272 at K=7, DFlash2).
- **A round verifies one width for every lane**, and a 16-column round costs 2.4x a neural one at
  three or four lanes (table below), so one lane's wide round is paid for by all of them. A
  controller can only widen when every lane wants it. That is worth about +14% (MTP K=7, 469 against 410) to +27%
  (DFlash2 K=7, 502 against 395) on four copy-heavy lanes and about 1-3% on the mixed load above, where K=3 is
  already the best fixed count.
- **MTP K=3 beats DFlash2 K=3 by 11% on the mixed load** (341 against 308), and DFlash2 did not
  start for the 8.4k shared-prefix run on this card, which is why that run is MTP only (a 5.5 GiB runtime reservation that does not
  shrink with context). At 23k tokens of context even MTP keeps only two of four lanes running on
  24 GB (`paused 2` in the log).
- Not measured: the live two-GPU box (a larger fixed cost per round may favour a wider K there),
  and K changing inside one request.

Not built for these reasons. The n-gram copy rounds below are the content-triggered version of the
same idea. The DFlash2 results below cover one and two lanes. On the Qwen3.5 program,
[copy rounds with MTP](../cli.md#n-gram-copy-drafting) require one lane. On a 68-SM CMP 100-210
with Ternary Bonsai 2.5 27B and MTP3, a 3,000-token file edit rose from 96.9 to 120.9 decode
tok/s while chat fell from 75.8 to 73.6. Those figures only describe that card and workload.
On an RTX 3090 (2026-12-24, Windows, 315 W, `--profile tuned --spec mtp`, one request, greedy, thinking off), Qwen3.8-27B
returning a Python file unchanged (2.4K-token prompt, 1,200 tokens) rose from 150-152 to **406 tok/s** with
`--ngram-draft-tokens 15`. Code, chat, maths, story and a 10K-token summary, which copy little, were 0.3-0.5% slower, and
prefill 0.7%. All six texts were the same with and without copies (A B B A, no thermal throttling in the quoted runs).

### N-gram copy drafting (RTX 3090, Qwen3.8-27B)

`--ngram-draft-tokens 15` beside DFlash2 K=7 (draft head, `rk4v4`). A copy round verifies 16
columns; at one lane it skips the drafter, at two lanes the drafter still proposes for the lane
that does not copy. It pays only while a 16-column round costs well under twice an 8-column DFlash2
round. Measured with the round bench (`ninfer_qwen3_5_dflash_round_bench --copy-width 16`): every
timed copy round accepts all of its drafts; GPU ms per round, median (copy) or mean (neural) of 30,
corpus prompt:

| context | lanes | DFlash2 round, 8 columns | copy round, 16 columns | ratio |
|---|---:|---:|---:|---:|
| 2,048 | 1 | 28.8 ms | 34.9 | 1.22 |
| 32,768 | 1 | 31.5 ms | 39.5 | 1.26 |
| 65,536 | 1 | 33.9 ms | 44.6 | 1.32 |
| 131,072 | 1 | 39.2 ms | 55.2 | 1.41 |
| 2,048 | 2, one copying | 38.4 ms | 55.3 | 1.44 |
| 32,768 | 2, one copying | 43.3 ms | 63.7 | 1.47 |
| 65,536 | 2, one copying | 48.4 ms | 72.1 | 1.49 |
| 2,048 | 2, both copying | 38.4 ms | 56.9 | 1.48 |
| 32,768 | 2, both copying | 43.3 ms | 66.4 | 1.53 |
| 2,048 | 3, one copying | 48.9 ms | 118.9 | 2.43 |
| 2,048 | 4, one copying | 58.7 ms | 138.8 | 2.36 |

(The 131,072 row is from the one-lane measurement before two lanes were built; the three- and
four-lane rows are from before copy rounds were limited to two lanes, and the bench now rejects
`--copy-width` above `--batch 2`.) A full copy round
yields 16 tokens for 1.2-1.4 DFlash2 rounds, which yield about 7.4 on copyable text. Beside a lane
that does not copy it costs 1.44-1.49 rounds, so the other lane decodes **about a third slower in
those rounds**; a two-lane round therefore copies only when the longest copy offers at least 12
drafts (12 + 1 + p >= 1.47 (7.4 + p) for a free lane's p = 2-3 tokens per round). From three lanes
the 48-64-column round costs 2.4x and returns less than it costs, so copy rounds run at one and two
lanes only and the copy family captures no larger batch. Wider windows need the verification Ops
extended past 16 columns; a final-prefill-chunk proxy for them (same route resolver, prefill GDN
instead of the record path, so only indicative) costs 1.9-7.1x an 8-token chunk at 32 tokens and
4.9-8.2x at 64, against 1.3-1.5x at 16, because those widths fall to the prompt attention route.
Windows of 31 and 63 are not worth building on this card on that evidence.

**Copy misses.** A request whose copy round commits fewer than 4 of its copied tokens doubles the
match it needs before it copies again (12, then 24, then 36 tokens); each round that copies well
lowers it one step. Reverting a diff is where this matters: the file and both sides of the diff
offer near-identical text, and without the backoff its copies were accepted 46% of the time.

**Agent replay, one lane** (`tools/bench/agent_replay`: 4 sessions, 112-114 turns of Read/Edit/
explain traffic growing to 39-117K tokens, greedy, 131,072-token KV; two runs per arm, alternating,
each arm's runs within 0.2% of each other, and one run of the build before the backoff in the same
session, which reproduced that build's own runs within 0.2%; decode tok/s over committed tokens):

| category | off | on, before the backoff | on | change | share of output copied |
|---|---:|---:|---:|---:|---:|
| rewrite a file | 187.4 | 332.8 | 330.5 | +76% | 87% |
| apply a change | 198.5 | 341.4 | 342.7 | +73% | 90% |
| edit a function | 230.2 | 352.5 | 352.1 | +53% | 85% |
| revert a diff | 212.8 | 204.9 (-3.7%) | 212.5 | **-0.1%** | 9% |
| explore | 163.2 | 193.7 | 199.9 | +22% | 45% |
| explain | 74.9 | 72.2 (-3.6%) | 71.3 | **-4.8%** | 1% |
| all turns | 174.6 | 240.5 | 248.0 | +42% | 72% |

Whole replay wall time drops from 786 s to 677 s. Copies were accepted 95% of the time (117,476 of
124,280 copied tokens). The backoff took reverting a diff from 243 copy rounds per run at 46%
acceptance to 88 at 51% and back to the speed it has without copies; the file-returning categories
moved by -0.7% to +0.4%. Explaining is the one category still slower, and not by its round cost:
its rounds take 32.90 ms against 32.76 ms off (+0.4%, with 5 copy rounds per run), while its answers
differ between the arms (6,179 against 6,837 tokens) and the "on" answers draft worse (2.34 against
2.45 tokens per round). It is not a like-for-like pair.

**Agent replay, two lanes** (the same replay with two sessions in flight, `--max-concurrency 2`,
147,456-token KV; two runs per arm, alternating; which turns share rounds depends on timing, so runs
of an arm differ by up to 20% per category):

| category | off | `--ngram-draft-tokens 15` | change |
|---|---:|---:|---:|
| rewrite a file | 108.9 (109.3 / 108.4) | 179.2 (159.7 / 198.8) | +65% |
| apply a change | 103.3 (107.4 / 99.2) | 164.4 (176.8 / 152.0) | +59% |
| edit a function | 152.1 (157.7 / 146.5) | 177.9 (182.0 / 173.7) | +17% |
| revert a diff | 110.5 (114.8 / 106.1) | 89.3 (88.3 / 90.3) | **-19%** |
| explore | 95.1 (85.8 / 104.3) | 81.9 (82.3 / 81.4) | **-14%** |
| explain | 40.2 (40.0 / 40.5) | 40.1 (40.7 / 39.4) | -0.4% |
| all turns, per request | 99.2 | 124.0 | +25% |
| both lanes together (output tok/s over wall time) | 117.8 / 120.1 | 139.4 / 134.8 | +15% |

Wall time drops from 674-677 s to 593-604 s. The losses are the other lane's: a turn that copies
little shares its rounds with a partner that copies, and those rounds verify 16 columns for both. A
diff revert's rounds take 78 ms against 61-65 off at the same tokens per round (6.95 against 6.97),
an exploring turn's 76-85 ms against 52-60. Explaining turns, which mostly overlapped each other, are
unchanged. Two lanes traded the latency of the lane that does not copy for throughput: the batch
gained 15%, a copying request up to 65%, and a request beside it lost up to a fifth.

**Partner balance (2026-10-12).** A two-lane round now copies only when every row without a copy
can afford the widening. Each request keeps a balance in thousandths of a two-lane neural round:

- +30 for every two-lane round it decodes in;
- -470 (r - 1, r = 1.47 from the table above) for a copy round in which it had no copy;
- for a copy round in which it copied, the rounds that copy saved it,
  committed / (K + 1) - r. K + 1 = 8 is the most a neural round commits, so the credit never
  overstates the saving.

A request that never copies is widened at most about once in 16 of its rounds, about 3% of its
decode-round time. One whose own copies have saved it rounds can absorb its partner's. Only
committed rounds move a balance, never timing. The constants are measured at DFlash2 K = 7 only, so
two lanes copy at K = 7 and no other `NINFER_DRAFT_TOKENS`: at any other window a two-lane batch
runs the neural round (batch one still copies) and the copy family is captured at batch one only.
Infernix has no partner rule for its Qwen3.5 lookup
drafting: any copy widens the whole batch.

Same replay, `--max-concurrency 2`, 147,456-token KV. Three runs off, three with the balance and two of
the build without it, interleaved in one session.

Two measures:

- **Engine rate:** committed tokens over the request's own decode-round time, the request log's
  `engine_timing.decode` device wait plus host time. It leaves out the partner's prefill chunks and
  queueing, which dominate short turns and made the wall-clock rate swing by up to 20% between runs
  above.
- **Wall rate:** output over first-to-last-token time, as in the table above.

| category | off | with the balance | change, engine (run range); wall | without the balance (2 runs), engine; wall |
|---|---:|---:|---:|---:|
| rewrite a file | 150.4 | 224.0 | +49% (+46..+52); +53% | +60%; +50% |
| apply a change | 145.6 | 214.2 | +47% (+42..+53); +20% | +60%; +52% |
| edit a function | 179.9 | 231.3 | +29% (+21..+36); +26% | +38%; +37% |
| revert a diff | 157.3 | 155.7 | **-1.0%** (-5..+4); +16% | **-14.7%** (-21..-8); -0.7% |
| explore | 118.1 | 128.5 | +8.8% (-1..+19); -0.5% | +2.0%; -11% |
| explain | 57.8 | 57.7 | **-0.1%** (-5..+4); -1.0% | **-4.9%** (-10..-0); -6.6% |
| all turns | 135.3 | 170.7 | +26% (+22..+28); +22% | +27%; +23% |
| both lanes together (output / wall) | 125.9 (123.0-127.9) | 144.6 (142.6-146.5) | **+14.9%** | 144.1 (+14.5%) |

Engine rates in tok/s, means of the runs; a run range compares each run with each run of the other
arm. Wall time drops from 641-664 s to 562-574 s (568 s twice without the balance).

- **Throughput.** The balance keeps the batch gain: +14.9%, against +14.5% without it in the
  same session.
- **Partners.** It removes the partner losses: turns that copy little are within 1% of off where
  they were 5-15% slower.
- **Cost to the copying side.** It copies 15% fewer rounds (3,465 against 4,100 per run) and 60% of
  the output against 71%. Writing back a file gains 49% instead of 60%.
- **Determinism.** Greedy outputs are not comparable across two-lane replay runs. Even two runs of
  the off arm differ in 47 of 112 turns, because which rows share a round changes the batch
  arithmetic. Output identity is checked by the copy-beside-free-lane real test instead.

The bench corpus, which never copies, decodes the same with and without the flag at two lanes:
86.81 against 86.74 batch tok/s (+0.08%, 8 interleaved runs each, ranges 86.60-87.47 and
86.41-87.67). The build without the balance gave 86.75 against 86.56 in the same session.

**Without copies.** The bench corpus (`ninfer_bench -n 512`, two alternating rounds) never copies.
At one lane DFlash2 decodes 63.40 and 63.29 tok/s with the flag on against 63.96 and 63.66 off
(-0.7%); the one-lane build before two lanes measured 63.30 and 63.18 in the same rounds. At two
lanes the bench corpus decodes 87.55 and 87.57 tok/s per batch with the flag on against 85.98 and
86.42 off (+1.6%, identical rounds and acceptance).

*Where that cost comes from: not the n-gram work; leading hypothesis, buffer placement.* The
evidence below argues against the lookup, the copy graphs and any extra GPU work, and points at where
the persistent buffers land within the arena. Placement is not isolated: no single buffer has been
shown to carry the cost. The cost also comes and goes between sessions. The evidence (2026-10-12, same bench, `ninfer_bench -n 512 -r 3`,
decode tok/s):

- **Same work.** In a node-level Nsight Systems trace each round runs the same 791 or 786
  kernels with the same grid, block and shared-memory configuration, the same one or two copies
  (1,312 or 1,316 bytes) and two memsets, and nothing is launched between rounds that the off run
  does not launch. Kernel time per round is +171 µs (+0.6%) and the gaps +11 µs. It sits in the
  weight-streaming linears and is not uniform: the MLP gate/up Q4 linear +1.1% (+85 µs per round),
  the 320-CTA Q5 linears +1.2% (+56 µs), the GDN q/k projection +2.1%, while the 12288x5120 Q5 linear
  is 0.7% faster.
- **Not the lookup.** Two diagnostic builds, both slower than off by the same amount as on (one
  session, ABBA order):
  - flag on with the per-round lookup skipped: 60.14 / 59.85;
  - flag off with the copy family configured anyway: 59.95 / 59.93;
  - against off at 60.65 / 60.28 and on at 60.43 / 60.13.
- **Placement inside the persistent arena.** In a 4x4 Latin square (each arm once per position).
  The first three of its 16 runs were taken right after another job and ran at 51.8-59.2. The
  figures below leave those three out and cover the other 13; the all-16 means are not given
  because the three samples' individual values and arms are not recorded here:
  - off 60.27;
  - on -0.8%;
  - copy family without the flag -0.9%;
  - **flag off with the persistent buffers moved by 18 MiB of padding, the copy family's
    growth, -1.0%.**
  - Moving whole allocations instead (64 or 170 MiB allocated before the model, or 64 MiB before
    every arena) leaves off at its speed and on still about 1% slower. That points to the
    buffers' offsets within the arena rather than their absolute addresses. The copy family's ReplaySSM records, pending features
    and verify logits are allocated ahead of the target's hidden states, so they move them.
  - These are ~1% differences over a handful of runs per arm. The padding run shows that moving
    the offsets can cost ~1%, not that the flag's cost is that move. Confirming it needs the padding bisected buffer by buffer in a
    session where the on/off gap is present, with the cost following one buffer's offset and
    vanishing when only that buffer is put back.
- **It comes and goes.** Later the same day, in two interleaved 4x4 squares (8 runs per arm), the
  unchanged build decoded 60.31 on against 60.28 off (+0.05%; ranges 60.18-60.55 and 60.13-60.65).
  The two-lane +1.6% did not recur either. Two interleaved squares (8 runs per arm) gave 86.75
  batch tok/s on against 86.56 off (+0.2%; ranges 86.52-87.10 and 85.81-87.10).

Rejected: allocating every buffer sized by the round width after the fixed-size ones, with the
target's hidden states first, so a copy family leaves the neural round's buffers where they are.
In the session where the unchanged build showed no difference it measured on +0.05% and off -0.08%
against the unchanged off (one 58.9 warm-up outlier dropped; the figures exclude it, and the arm it
belongs to is not recorded here, so they cannot be recomputed with it). Nothing could show it removed a cost that was absent there, and it moves
the off configuration's buffers too, so it is not merged. The one-lane launchers keep the flag on.
The effect is within the noise of a few runs. The padding result suggests it is not specific to copy
rounds and that any change to the persistent layout may move it; that is not shown beyond the one
padding and allocation experiments above.

Rounds now catch the draft context up at their own width: at two
lanes a configuration that never copies cost 43.68 ms per round at 32K against 43.50 off (three
alternating pairs) when the catch-up ran at the copy width, and costs 43.50 now.

**Memory.** At the Windows DFlash2 launcher profile (188,416 tokens, one lane) the planner reserves
170 MiB more with the flag on (5,616,887,552 against 5,438,487,040 bytes, the same as the one-lane
build), and it starts with 991 MiB of device memory free. At two lanes (65,536 tokens) it reserves
340 MiB more, of which about 100 MiB is actually used after startup (2.61 against 2.71 GiB free). The two-lane launcher start on the Windows desktop (0.9 GiB in use by the desktop) fits a 137,216-token shared KV with the flag against 156,672 without it (-12%).
The `tuned` launchers pass the flag with DFlash2 at one and two lanes, and keep it off at three or
more unless `NINFER_NGRAM=on` (see [launcher profiles](../maintainer/launcher-profiles.md)).

### Choosing a KV format (RTX 3090, Qwen3.8-27B)

All seven SM86 KV formats, measured on Qwen3.8-27B (this fork's 3090 conversion), 2026-10-24, in
one session on an RTX 3090 at its stock 350 W under Linux.

| KV profile | Bytes/token | KV at 2,048 tokens | Perplexity | vs `bf16` | Decode at 32K depth |
|---|---:|---:|---:|---:|---:|
| `bf16` | 65,536 | 128.00 MiB | 4.302517 | — | 44.03 tok/s |
| `int8` | 33,792 | 66.00 MiB | **4.302505** | −0.0003% | 45.91 tok/s |
| `fp8` | 33,024 | 64.50 MiB | 4.302770 | +0.0059% | 39.92 tok/s |
| `rk8v4` | 26,112 | 51.00 MiB | 4.308870 | +0.148% | **46.29 tok/s** |
| `k8v4` | 25,728 | 50.25 MiB | 4.307089 | +0.106% | 36.22 tok/s |
| `nvfp4` | 18,432 | 36.00 MiB | 4.312298 | +0.227% | 39.33 tok/s |
| `rk4v4` | **17,920** | **35.00 MiB** | 4.311406 | +0.207% | 45.64 tok/s |

Perplexity is `ninfer-perplexity` on the fixed `ninfer-ppl-1m-v1` corpus, `--quick`, context/stride
4096/2048, 261,167 scored tokens. Decode is `ninfer_bench -pg 32768,128` (the arguments of
`scripts/sweeps/kv-decode-vs-depth.ps1`): 128 timed steps on top of a 32,768-token prefill, no
speculation, mean of three repetitions after a warm-up; attention re-reads the whole cache each
step, so a format's cost only shows at depth. The 4K and 16K points and the same sweep for the
35B-A3B, Bonsai and Qwen3.6-27B are in the
[fit calculator](https://ashalliants.github.io/ninfer-3090/config-calculator.html).
See [the README](../kv-formats.md#choosing-a-kv-format) for the fuller writeup and recommendations.

**Not built: `rk2v4-e8` (2-bit E8 root keys).** The sibling RTX 4090 forks ship an `rk2v4-e8` mode:
keys as one E8 root index, a 4-bit log radius and a 4-bit axis correction per 8 dimensions, about
216 B per head and token here against `rk4v4`'s 280. Simulated on this build by passing `int8`'s
rotated keys through that fork's encoder and decoder (`absmax/7` G64 scale) and storing the decoded
keys as INT8, with values left at INT8, the same quick protocol measured **4.476942 against
4.343155 (+3.08%)**, with every domain between +2.2% and +3.9% (2026-09-29). That is the keys
alone, about fourteen times `rk4v4`'s whole +0.214%, and it agrees with the rule `rk4v4` found that
any 3-bit key coding costs +0.7% or more. `rk4v4` already reaches the model's native 262,144-token
context on the 27B, so the extra headroom does not pay for the quality.

### Context store read and write speed (RTX 3090 host, Windows 11, C: NVMe)

The [context store](../serving.md#context-store) reads a stored conversation back into the Host tier
(hydration) when that is cheaper than prefilling it, priced with a read rate the server learns. The
drive and the store's own path were measured on 2026-10-13, on the shared box with other work idle
on the disk:

| What | Write | Read |
|---|---:|---:|
| Drive, unbuffered sequential, 32 MiB requests, 8 GiB file (two runs) | 1.84 / 0.92 GB/s | 5.56 / 5.47 GB/s |
| Store, 2 GiB image, one thread per image (before) | 0.98 GB/s | cold 0.45-0.48, warm 0.58-0.70 GB/s |
| Store, 2 GiB image, chunks read and verified on up to 8 threads (now) | 0.98-0.99 GB/s | cold 1.27-1.44, warm 1.67-2.27 GB/s |
| Server, read plus import into the Host tier, as learned by the cost model | | 0.53-1.15 GB/s |

The drive figures come from a small Win32 probe (`FILE_FLAG_NO_BUFFERING`, `WRITE_THROUGH`); the
second write run is slower, most likely the drive's write cache filling. The store figures are
`ninfer_context_store_bench put|load` (`bench/context_cost/context_store_bench.cpp`, a benchmarks
build): "cold" is a copy of the store made with unbuffered I/O (`xcopy /J`), so none of it is in the
file cache; "warm" reads the same directory again. A single reader was bound by hashing and page
faults at about a tenth of the drive's rate; reading the 32 MiB chunks in parallel tripled it. The
learned rate (`ninfer_context_store_read_bytes_per_second`) adds the import into pinned Host memory
and the server's other work, so it sits below the store's own.

With the read priced, a short conversation is read back when that is cheaper than prefilling it
instead of only when the store holds at least 4,096 more tokens than the cache. Restart probe on
the 27B (`tuned` DFlash2 profile at four lanes, 1 GiB Host tier, six one-turn conversations stored,
the server restarted on a fresh unbuffered copy of the store, then each conversation continued;
ABBA, two runs each):

| Conversation | Before (first token) | Now (first token) |
|---:|---:|---:|
| 4,097 tokens | 1.55 / 1.56 s, prefilled | 0.42 / 0.45 s, read back |
| 6,188 tokens | 1.25 / 1.40 s, read back | 0.94 / 0.94 s, read back |
| 16,076 tokens | 1.71 / 1.71 s, read back | 1.06 / 1.07 s, read back |

The other three (1.5K, 2.6K and 10K tokens) were restored at start-up in every run and are equal.

### Context store as a cache tier: write-on-evict and shared prefixes (RTX 3090, Qwen3.8-27B)

Hosted rotation, 2026-10-13: 24 tenants on three shared system prompts of about 2.5K tokens, each
visit appending a 1-3K-token tool result (conversations restart at 30K tokens), one client per
lane, 120 requests, greedy, thinking off, 64 output tokens, store on the C: NVMe, every arm from an
empty store. Same build with and without write-on-evict (ABCCBA with the shared-prefix build as C;
two runs each):

| C4, `tuned` DFlash2 flags, 2 GiB Host tier | hit rate | re-prefilled tokens | TTFT p50 / p95 / p99 | wall time |
|---|---:|---:|---|---:|
| store with idle writes only | 0.320 / 0.318 | 869K / 873K | 6.89 / 34.5 / 42.5 s ; 7.29 / 32.0 / 41.5 s | 479 / 463 s |
| + write-on-evict | 0.737 / 0.711 | 336K / 370K | 4.70 / 9.4 / 10.1 s ; 4.21 / 13.6 / 18.0 s | 235 / 248 s |
| + shared prefixes | 0.737 / 0.737 | 336K / 336K | 4.92 / 9.0 / 10.9 s ; 4.57 / 8.9 / 10.8 s | 242 / 237 s |

Write-on-evict is not free: copying each evicted conversation out (about 330 MB here) is a step of
the Engine worker, 37-38 s per C4 run of about 240 s, and the store wrote 530-560 GB per hour.
Hydrations (91-92 per run, none failed) waited about 1.1 s each for the read. Per-request prefill
and decode medians were unchanged (2,470-2,500 and 106-112 tok/s).

Warm start after a crash (each arm seeds its own store with 48 requests, is killed, restarts and
serves 24 new tenants on the same system prompts; ABBA): stored shared prefixes raised the hit
rate from 0.418 / 0.418 to 0.478 / 0.478 and lowered mean TTFT from 2.87 / 2.73 s to 2.09 / 2.39 s
(p95 6.26 / 6.26 s to 4.80 / 4.83 s). Writing them while busy cost nothing measurable (seed-phase
mean TTFT 3.16 / 3.16 s against 3.15 / 3.36 s).

#### Other Host sizes and eight lanes

Same workload and method, after the two write-on-evict fixes (write only when the release takes the
resume point; do not re-export a shared prefix the store holds). ABBA, two runs per build, `master`
(base) against this series; C8 uses the `mtp` launcher profile (the DFlash2 profile does not start at
eight lanes on this card). Each cell is base / series, first run then second run of each build:

| Configuration | hit rate | TTFT p50 (s) | TTFT p95 (s) | mean TTFT (s) | wall time (s) |
|---|---|---|---|---|---|
| C4, 2 GiB Host | 0.286 / 0.308 vs 0.724 / 0.705 | 6.73 / 7.20 vs 4.63 / 4.39 | 33.6 / 29.6 vs 10.1 / 12.4 | 11.8 / 10.6 vs 5.2 / 5.2 | 500 / 485 vs 248 / 251 |
| C4, 8 GiB Host | 0.710 / 0.701 vs 0.735 / 0.724 | 2.91 / 3.15 vs 3.42 / 3.29 | 8.9 / 10.0 vs 8.3 / 9.7 | 3.8 / 4.2 vs 4.0 / 4.2 | 197 / 208 vs 205 / 211 |
| C8, 2 GiB Host, MTP | 0.591 / 0.634 vs 0.733 / 0.733 | 6.10 / 5.11 vs 5.08 / 5.24 | 23.2 / 19.3 vs 13.4 / 14.0 | 8.4 / 7.3 vs 5.9 / 6.2 | 259 / 240 vs 224 / 217 |
| C8, 8 GiB Host, MTP | 0.737 vs 0.737 (all 4 runs) | 4.08 / 3.88 vs 4.26 / 4.49 | 22.7 / 23.4 vs 15.9 / 20.5 | 9.2 / 7.0 vs 6.3 / 7.1 | 272 / 209 vs 199 / 221 |

What this shows:

- The store tier pays when the Host tier is smaller than the working set (2 GiB at both lane counts):
  the hit rate rises by 0.14 to 0.42 and tail latency falls by half or more.
- When the Host tier already holds the working set (8 GiB), the hit rate is equal or 0.02 to 0.03
  higher, and TTFT and wall time are within run-to-run noise (the same base build ranged from 209 to
  272 s wall at C8). Write-on-evict is neutral there, not a gain, and the store still writes
  340-460 GB per hour.
- Per-request prefill and decode medians are unchanged in every configuration (C4 2,400-2,490 and
  98-107 tok/s; C8 2,220-2,385 and 63-74 tok/s).

Shared-prefix filter, C8 / 8 GiB / MTP, ABCCBA (A base, B series before the filter, C the final series;
the 8 GiB runs of the first two rows above are B). Before the filter the Engine wrote 77-83 "shared"
images per run, nearly all of them entries the cache publishes inside one conversation's history.
Only shared entries with repeat demand are now written:

| Build | shared writes | store writes | GB/h written | hit rate | mean TTFT (s) | wall time (s) |
|---|---:|---:|---:|---|---|---|
| A: base | 0 / 0 | 0 / 0 | 0 / 0 | 0.737 / 0.737 | 9.21 / 6.97 | 272 / 209 |
| B: before the filter | 77 / 77 | 115 / 112 | 382 / 333 | 0.737 / 0.737 | 6.30 / 7.12 | 199 / 221 |
| C: with the filter | 3 / 3 | 41 / 36 | 245 / 198 | 0.737 / 0.737 | 6.36 / 7.24 | 196 / 219 |

The filter removes about 40% of the bytes written without changing the hit rate or latency.

### Reclaim cost once the Host tier is full (RTX 3090, Qwen3.8-27B)

On a busy server the Host tier fills and stays full, so nearly every request asks the cache to
reclaim room: pick a checkpoint to demote to the Host tier or release, pricing each option.
A reclaim step runs on the Engine thread, so every lane waits through it.

Measured with a many-user churn load: 4 lanes, `--host-context-mib 8192`, rk4v4 KV, MTP. Six
clients send short unique prompts on a shared 2K-token prefix, and four keep multi-turn sessions
that grow by 300-1,500 tokens a turn. That holds 120-190 cached entries. Timings come from
temporary Engine-thread timers (not shipped), same build with and without the change, ABBA, 6
minutes per run:

| Build | reclaim steps | reclaim time | mean step | steps > 10 ms | of which release plans | cached share |
|---|---:|---:|---:|---:|---:|---:|
| A: one release plan per demotion | 1,186 / 1,380 | 11.6 / 13.4 s | 9.8 / 9.7 ms | 415 / 515 | 3.9 / 4.7 s | 0.834 / 0.831 |
| B: one release plan per step | 1,244 / 1,341 | 9.7 / 11.2 s | 7.8 / 8.3 ms | 194 / 271 | 1.2 / 1.4 s | 0.831 / 0.832 |

- Reclaim takes about 3% of wall time at this tier size, and the share grows with the number of
  cached entries.
- Sharing one release plan per step cuts reclaim time by about 20% and halves the steps over
  10 ms, with the same cache decisions.
- Client TTFT (p50 4.6-5.0 s) and the cached share were the same within run-to-run noise.

### MiniCPM5 D128 KV cache

Measured on the [combined MiniCPM5 series](https://github.com/jajmangold/ninfer-3090/tree/9f07d2217b483fa5154c104245275163bc22a2bc)
with the mixed Q4/Q5/Q6/Q8 15B-A2.5B conversion, one 80-SM V100 at 150 W, CUDA 12.8,
one lane, greedy decoding, graphs, 8,192 context, 256-token chunks and no prefix reuse.
Medians of five requests after one warmup exclude model load. Concurrent model loads
affected some initial runs. [Full results and ranges](https://github.com/ashalliants/ninfer-3090/pull/830).

On a 6,144-token corpus prefix with 128 output tokens, BF16 decoded at 103.7 tok/s.
K8I4 decoded at 166.5 and 167.0 tok/s in the initial and repeated runs. With K8I4 and
`NINFER_SM70_FLASH_D128=1`, prefill rose from 1,009 (repeat) to 1,580 tok/s and total
time fell from 7.80 to 5.47 seconds. BF16 took 9.18 seconds. At 512 and 2,048 tokens
the initial K8I4 runs lost 36% and 35% against BF16 while repeats gained 15% and 8%.
Different cache modes changed greedy continuations. These timings do not measure quality.
They predate K8I4's rotated values, which add a rotation to the append and to the merge; the rotated
format has not been timed on a V100 yet.

## Published coverage

Published measurements use one NVIDIA GeForce RTX 5090 through NInfer's public HTTP serving route.
Choose a model below for its detailed results, run conditions, output limitations, and reproduction
commands. These are recorded measurements; a model/backend being supported does not
mean every workload or concurrency has a published measurement.

Read the [measurement and publication rules](methodology.md) for workload definitions,
metric formulas, statistics, comparison requirements, and the standard result-page format.

Each cell links to the relevant result section. "Not published" describes measurement coverage,
not product support. C is configured request concurrency; K is the number of draft tokens.

| Model / weights | MTP0 context profile | Single-request speculative decode | Corpus makespan | MTP3 decode saturation |
|---|---|---|---|---|
| Qwen3.6-27B / `groupwise-int` | [8K–256K](qwen3.6-27b.md#no-speculation-context-profile) | [MTP3](qwen3.6-27b.md#single-request-speculative-decode) | Not published | [C=1, 2, 4, 8](qwen3.6-27b.md#decode-saturation) |
| Qwen3.6-27B / `nvfp4` | [8K–256K](qwen3.6-27b.md#no-speculation-context-profile) | [MTP3](qwen3.6-27b.md#single-request-speculative-decode) | Not published | [C=1, 2, 4, 8](qwen3.6-27b.md#decode-saturation) |
| Qwen3.6-35B-A3B / `groupwise-int` | [8K–256K](qwen3.6-35b-a3b.md#no-speculation-context-profile) | [MTP3; DFlash K=7 stochastic/greedy](qwen3.6-35b-a3b.md#single-request-speculative-decode) | [MTP3 C=1, 2, 4, 8; DFlash C=1](qwen3.6-35b-a3b.md#corpus-makespan) | [C=1, 2, 4, 8](qwen3.6-35b-a3b.md#decode-saturation) |
| Qwen3.8-27B / `groupwise-int` | [8K–256K](qwen3.8-27b.md#no-speculation-context-profile) | [MTP3; DFlash2 K=7](qwen3.8-27b.md#single-request-speculative-decode) | [MTP3 C=1, 2, 4, 8; DFlash2 C=1](qwen3.8-27b.md#corpus-makespan) | [C=1, 2, 4, 8](qwen3.8-27b.md#decode-saturation) |
| Qwen3.8-27B / `nvfp4` | [8K–256K](qwen3.8-27b.md#no-speculation-context-profile) | [MTP3; DFlash2 K=7](qwen3.8-27b.md#single-request-speculative-decode) | [MTP3 C=1, 2, 4, 8; DFlash2 C=1](qwen3.8-27b.md#corpus-makespan) | [C=1, 2, 4, 8](qwen3.8-27b.md#decode-saturation) |

Qwen3.8 and Qwen3.6-35B-A3B C=1 corpus points also supply their single-request phase tables.
The Qwen3.6-27B NVFP4 MTP3 phase table comes from a corpus C=1 point whose full makespan is
not published here. Qwen3.8 measurements use FP8 E4M3 row-256 KV; the Qwen3.6 measurements
use INT8 group-64 KV. Each model page records its build and run conditions.

### MiniCPM5 standalone lookup

Measured on the [combined MiniCPM5 series](https://github.com/jajmangold/ninfer-3090/tree/9f07d2217b483fa5154c104245275163bc22a2bc)
with the mixed Q4/Q5/Q6/Q8 15B-A2.5B conversion, one 80-SM V100 at 150 W, CUDA 12.8,
one lane, greedy decoding, graphs, 8,192 context, 256-token chunks and no prefix reuse.
Medians of five requests after one warmup exclude model load. Concurrent model loads
affected some initial runs. [Full results and ranges](https://github.com/ashalliants/ninfer-3090/pull/831).

With K8I4 and a 741-token seeded file copy generating 192 tokens, seven drafts raised
decode from 215.4 to 301.7 tok/s. All 161 proposals were accepted over 23 rounds.
Total time fell from 2,189 to 2,026 ms. No copy triggered on chat (215.2 to 212.6 tok/s)
or a 512-token synthetic input (222.1 to 216.9 tok/s). The latter took 1,743 ms with
lookup versus 1,578 ms without. Three drafts on the copy task yielded 200.9 tok/s
initially and 287.3 on repeat. Use lookup for repetitive inputs. These runs predate K8I4's
rotated values and have not been repeated with them.

## Reading the results

| Question | Metric to use |
|---|---|
| How fast is prompt processing or an individual decode phase? | Prefill phase, Server TTFT, Decode phase |
| How long does the full fixed request set take? | Corpus makespan, Corpus decode, Requests/s |
| What aggregate decode rate is sustained at a full batch? | Steady decode |

These rates use different time boundaries. Server TTFT is an internal phase sum; external
streaming TTFT has its [own benchmark contract](../../tools/bench/ttft/README.md). Stochastic runs
can generate different token totals even with the same prompts and seeds. Output-limit and
repetition samples remain labeled in the measured corpus; throughput alone does not establish
successful task completion. See the [35B termination and anomalies](qwen3.6-35b-a3b.md#termination-and-anomalies)
and [Qwen3.8 completion outcomes](qwen3.8-27b.md#completion-outcomes).

## Related references

- [Serving benchmark runners](../../tools/bench/README.md#serving-corpus-benchmark): usage and local report files.
- [Engine and Op benchmarks](../../bench/README.md): their separate measurement scopes and commands.
- [Capability evaluation](../../eval/README.md): evaluation workflow; published scores live in the
  [model cards](../README.md#model-artifacts).
- [Perplexity](../perplexity.md): offline causal-scoring measurement and comparison rules.

Model pages are the detailed result authority. README and model-card performance tables are
excerpts linked to those pages; update them together when replacing an applicable measurement.

## Figures moved from the README (2026-12-24)

These sections were the README's benchmark write-ups until v0.28.0. They are kept for their conditions and history.
Their claims about other engines are out of date: see the [current comparison](../performance.md#against-other-engines).

**On one RTX 3090, against other published Qwen3.8-27B figures (2026-11-26):**
194.6 tok/s on code against open-jet's 140 (1.39x), 133.2 on chat against syv-ai HyperQwen's 131.2,
47.7 without speculation against 42.9, 421 tok/s at eight requests against 407, and 1.2x the prefill
speed. The loss: at 98K tokens of context we decode 94.0 tok/s against open-jet's 95.9. Their figures
are their own, from other machines; sources and conditions:
[RTX 3090 comparison](#qwen38-27b-against-other-published-rtx-3090-figures-2026-11-26).

[![Qwen3.8-27B on one RTX 3090: ashalliants/ninfer-3090 against other published figures, per workload](../assets/rtx3090-qwen38-27b.svg)](#qwen38-27b-against-other-published-rtx-3090-figures-2026-11-26)

**Qwen4-35B-A3B on the same card, against the figures charted on 2026-12-07.** On
Unsloth's UD-IQ4_XS, the quant most other reports use, it averages 269.3 tok/s with DFlash2 beside MTP, 248.6
with MTP2 and 171.4 without drafts (five prompts, 315 W): above these MTP and llama.cpp figures for one
3090 (1.24x FreeToken's 198 on code, 1.57-1.68x llama.cpp's MTP figures), inference.rs's 141 without drafts and
Strata's DFlash2 259 (1.07x over six prompts), and below inference.rs's DFlash2 265 on code (244.8 with
DFlash2, 246.1 with MTP2: 0.92-0.93x). Our published UD-Q4_K_XL build averages 223.6 (v0.24.0). These 3090 figures use the original MTP weights: Qwen's
2026-12-07 update (+12-16% for MTP3 alone on the V100; in our published files since 2026-12-07) is NOT RE-MEASURED on the 3090. Their
figures are their own; sources and conditions:
[RTX 3090 comparison](#qwen4-35b-a3b-against-other-engines-reported-rtx-3090-figures-2026-12-06),
[chart](../assets/rtx3090-qwen4-35b-a3b.svg).

**Also first class on a 32 GB Tesla V100**, where it is faster than the next-best engine we could run
or find on the same card for every model it serves: 1.34x llama.cpp's decode on Qwen3.6-35B-A3B,
1.21x Lapilli's on Qwen3.8-27B (1.38x prefill), 1.02x Lapilli's on Flash-Next, and 1.83x the
fastest reported Inkling-2-Mini decode (Strata's). On Qwen4-35B-A3B it decodes 1.19x the fastest
reported single-card figure (llama.cpp's 103.8 tok/s), with 163 tok/s on code; two V100s running
another engine are still faster ([its chart](../assets/v100-qwen4-35b-a3b.svg)). Per-model charts, the losses and every source:
[Tesla V100 comparison](../tesla-v100.md#comparison-charts).

[![Tesla V100 32 GB: ashalliants/ninfer-3090's speed-up over the next-best engine on the same card, per model, for decode and prefill](../assets/v100-headline.svg)](../tesla-v100.md#comparison-charts)

**Run a 27B model at about 140 tokens per second on one gaming GPU.** NInfer-3090 is a local LLM
server with a drop-in OpenAI and Anthropic API, so Claude Code, Codex, Cursor, Cline and other
tools can point at your own RTX 3090 instead of a paid service. On the same card it decodes up to
2.1x faster than llama.cpp ([how that was measured](../../model-cards/Qwen3.8-27B-NInfer-3090/README.md)).

Under the hood it is a specialized C++20/CUDA inference engine for **Qwen3.8-27B**, Qwen3.6 and, as a
Windows preview, the 512-expert **Qwen3.8-Flash-Next** on one
24 GB NVIDIA GeForce RTX 3090, or split as a pipeline across several GPUs on Linux. The native SM86
runtime loads the official groupwise `.ninfer` artifacts, serves OpenAI- and Anthropic-compatible
APIs, and supports paged KV, compatible-prefix reuse, structured JSON output, CUDA Graphs, MTP and
DFlash2 speculative decoding, vision, reasoning-effort control, ReplaySSM state transactions, and
concurrent cohorts through **C8**. A 32 GB **Tesla V100** (`sm_70`, built from source on Linux) runs
Qwen3.8-27B and Qwen3.8-Flash-Next too, and is the first home of **Inkling-2-Mini**: [V100 guide](../tesla-v100.md).
Inkling-2-Mini runs on the RTX 3090 as well, on Windows and Linux, with 137,216 tokens of context (all 262,144 on the opt-in low-bit KV).

> **Two cards, both first class: the RTX 3090 (24 GB, `sm_86`) and the Tesla V100 32 GB (`sm_70`).**
> This project is built for, and tuned on, exactly these two GPUs. Every kernel route, schedule and
> launcher default, and every NInfer figure published here for a single card, is measured on a
> physical 3090 or V100, never carried over from another card. The exceptions are stated where they
> appear: the third-party llama.cpp baseline in the animation above; the 27B's 262,144-token context
> under the default profile, which is extrapolated; the pipeline-parallel figures, measured on rented
> 2x RTX 3090 and 2x RTX A4000 boxes ([pipeline stages](../multi-gpu.md#several-gpus-pipeline-stages---devices-ab)); and
> `sm_80`, an added compatibility target with no measured figures. Other NVIDIA GPUs may build and
> run, but they are not targets: no tuning, no published numbers, no guarantees.

> **New: Inkling-2-Mini** (Thinking Machines, 2026-11-20), a 26B-total looped MoE (5.4B active per token) with
> 128 experts, now runs on one Tesla V100 with images, its full 262,144-token context and its own DSpark
> speculative drafter (up to 120.7 tok/s), served to up to 8 requests at once over the same OpenAI and
> Anthropic APIs. It runs on one RTX 3090 too: 104 tok/s and 137,216 tokens of context, or the full 262,144 with images and DSpark
> on the opt-in low-bit KV. See [Inkling-2-Mini](../models.md#inkling-2-mini-new-v100-and-rtx-3090).

> **Inkling-2-Mini: exact, and the fastest V100 figures we know of.**
> - **Nothing re-quantized on our side.** The artifact is Unsloth's UD-Q8_K_XL (their KLD reference quant) converted
>   losslessly: unpacking the expert records reproduces every source tensor byte for byte.
> - **Speculation that never changes the answer.** With DSpark on, greedy output equals plain greedy decode, and a
>   sampled request draws the same tokens plain sampling draws under the same seed, on every DSpark request
>   measured ([model card](../../model-cards/Inkling-2-Mini-NInfer-V100/README.md)). Unsloth's DSpark notes for llama.cpp
>   say its greedy output with the drafter "is not guaranteed to be bit identical to a run without it".
> - **Faster on the same card.** On one Tesla V100 32 GB at 200 W, NInfer decodes **112.5 tok/s** with DSpark and
>   **79.8** plain (12-chat averages at the full 262,144-token context with images and INT8 KV; **120.7** on maths at
>   250 W), and prefills **2,727 tok/s** at 8K with `--prefill-chunk 8192` (131,072 context), 2,170 at the default
>   chunk (2,125 with DSpark and images at the full 262,144). The other published V100 port, Csavoldi's Inkling port onto Lapilli
>   ([report](https://github.com/chris83-dev/lapilli-v100/blob/f9b7dd093a9ff018bc68f177f81a1d27d3ffec91/docs/community/inkling2-mini.md),
>   official NVFP4 experts), reports 69 tok/s writing without a drafter (its DSpark kernels need sm_120a) and 850
>   tok/s reading a short prompt. Those figures are theirs, from a different machine and prompts, so read the
>   ratios as indicative.
> - **Opt in to more speed.** `--speed fast` trades a little accuracy for speed (structured output 163.5 tok/s
>   against 133.1 exact, 12 chats +8.5% on a V100); the default stays exact. See the
>   [spec](../maintainer/inkling2-model.md#speed-fast).

#### Performance by model and card

Every figure below was measured on the card in its row: one GPU, one model, defaults unless noted.
Decode is one stream unless the column says otherwise.

| Model | Card | Max context | Prefill | Decode, one stream | Decode, all lanes |
|---|---|---:|---:|---:|---:|
| **Qwen3.8-27B** (dense) | RTX 3090 | **262,144** | **3,222 tok/s** at 4K | **194.6 tok/s** on code, 133 on chat, 94.0 at 98K context (DFlash2 + n-gram copies, 315 W); 140 on chat in an earlier session | **477 tok/s** at C8 (MTP3; 421 at 315 W) |
| Qwen3.6-35B-A3B (MoE) | RTX 3090 | 262,144, shared by 3 lanes | 8,848 tok/s at 4K | 313 tok/s (MTP3 + draft head) | 453 tok/s at C6 (MTP3) |
| Ternary Bonsai 2 27B | RTX 3090 | **262,144** (with DFlash2, 9.6 GiB free) | 2.8-2.9K tok/s | 88-90 plain; **238** mean over 12 chats, 372 maths (DFlash2, 7 drafts, Windows; 235 and 364 under WSL); 74 after a 245K-token document | **573 tok/s** at C8 (MTP3; 572.5 under WSL) |
| Qwen3.8-Flash-Next (preview, Windows) | RTX 3090 | 32K default | 2,345-2,422 tok/s at 4K-128K | 108-113 tok/s (MTP), 78-81 plain | ~115 tok/s at C2 (MTP; 103-125, Linux) |
| **Qwen3.8-27B** | Tesla V100 32 GB | 262,144 | ~1,020 tok/s at 4.4K | **147 tok/s** on code (DFlash2 K7 + n-gram 15, 200 W, master `d309f3d8`); 116.5 thinking and 190 on structured JSON (DFlash2); 72-79 story, Chinese and French (MTP3); **69.5 at 43K and 56.7 at 172K context** (MTP3; 53.0 and 26.4 before) | **122 tok/s** at C2 (MTP3, 200 W); 95 with DFlash2 K7 (90 before) |
| **Qwen3.8-27B, NVIDIA NVFP4 QAD** (new: higher accuracy) | Tesla V100 32 GB | **262,144**, two lanes, with vision | **1,145 tok/s** at 8K, 934 at 30K, 767 at 72.8K (served, MTP3, `--prefill-chunk 2048`, 200 W; 1,077 / 887 / 736 before the volta-revival-35B port); 746 at 3.8K and 204 at 22 tokens on 2026-11-26 (one request, `ninfer`) | **99 tok/s** on code, 64 story (MTP3, served, 200 W); 40.6 plain (one request, `ninfer`) | |
| Ternary Bonsai 2.5 27B | Tesla V100 PCIe, 80 SMs, 150 W | 32,768 | — | [84.4–88.3 tok/s at 2K, 73.2–75.4 at 16K, 82.4–87.0 aggregate for two 2K streams](../tesla-v100.md#ternary-verification-on-an-80-sm-v100) (MTP3, INT8 KV, sorting tutorial) | |
| Ternary Bonsai 2.5 27B | Tesla V100 32 GB | 262,144 (prompts to 72.8K tested) | **1,095 tok/s** at 1K, 979 at 16K (`ninfer_bench`, FP16 cuBLAS prefill; 325 before, 200 W); served: 1,094 at 8K, 907 at 30K, 748 at 72.8K (MTP3, `--prefill-chunk 2048`, 200 W; 1,033 / 863 / 718 before the volta-revival-35B port) | **112.8 tok/s** (MTP3, 78% accepted); 67.6 plain (34.0 before; native `dp4a` decode) | |
| Ternary Bonsai 2.5 27B | Tesla V100 PCIe, 80 SMs, 150 W | 65,536 | — | [82.5–83.0 tok/s at 2K, 70.8–71.4 at 17K, 59.2 at 45K](../tesla-v100.md#int8-attention-split-caps-on-an-80-sm-v100) (INT8 attention split caps, MTP3, sorting tutorial) | |
| Qwen3.8-Flash-Next | Tesla V100 32 GB | 262,144 | ~990 tok/s at 3.8K (250 W) | **129.6 tok/s** (MTP7 + draft vocabulary, code); 103-106 thinking, 82-83 story, 81 Chinese, 77 French (200 W); flat from 10K to 221K context; the UD-IQ3_XXS build with MTP3 + n-gram copies: 76-77 tok/s on an edited Python file and 122 on a shell script, against 71 and 87 without copies (2026-12-16) | |
| Qwen3.6-35B-A3B (MoE) | Tesla V100 32 GB | 65,536 tested | **3,984 tok/s** at 4.2K, 3,118 at 40.2K (200 W) | **253.7 tok/s** on code, 265 thinking, 303 structured JSON, 172.6-192.7 story, Chinese, French and conversation (MTP3 + draft head, 200 W); **319 structured JSON** with DFlash K7; 155 plain | **435-437 tok/s** at C8 (MTP drafts by batch width; 337-348 with MTP3 at every width), 320-337 at C2; a burst of 8 chats starts 29% sooner (707 → **502 ms** mean time to first token) with `--prefill-batch-tokens` (opt-in) |
| **Qwen4-35B-A3B** (new, Q8_0) | Tesla V100 32 GB | **1,048,576** | **1.62k tok/s** at 99K real text, 1.55k at 24.7K; 1,269-1,342 at 285K (200 W; 842 at 840K before the tensor-core expert kernels, not re-measured); the router's Q5_K/Q6_K-expert requant (`requant_experts.py`, every expert in VRAM): **4,821 tok/s** at 37.6K, 4,738 at 72.8K (router flags, `--prefill-chunk 4096`, 200 W; 2,846 and 2,700 before the volta-revival-35B port; Q8_0 not re-measured) | **163.2 tok/s** on code, **163.1** thinking (DFlash2 + MTP, temperature 0.6), **253.6** greedy maths, **345.6** greedy returning an edited file (+ n-gram copies, against 293.2 without); 95.8-108.5 story, Chinese and French (139.7 code and 103.9-112.0 prose with MTP2 alone); with Qwen's 2026-12-07 MTP weights (in the published files since 2026-12-07; re-download to update an older copy) MTP3 alone gives **148.4** tok/s greedy over six prompts against 132.6 for MTP2 before (+12%); CPU miss service, 200 W; [conditions](../tesla-v100.md#qwen4-35b-a3b) | one request at a time by default, up to eight with `NINFER_CONCURRENCY=N` (two lanes: 118.5 tok/s total with `--mtp-rows-verify`, 93 without, against 120 queued) |
| **Qwen4-35B-A3B, UD-Q4_K_XL** (new) | RTX 3090 | 32,768 tested | not measured | v0.24.0, the published build (newer builds measured 1-2% faster on this file with MTP2; [UD-IQ4_XS](#qwen4-35b-a3b-against-other-engines-reported-rtx-3090-figures-2026-12-06) is faster again): **220.3 tok/s** on code, 236.6 thinking, 199.7 story, 203.0 Chinese, 194.5 French (MTP2, 600 tokens, one request, WSL, 315 W; throttle sampled only at the end of each run, not yet validated as thermal-clean); 129 plain (one story run, measured before the in-place expert decode); **with RadixArk's DFlash2 drafter beside MTP, 223.6 tok/s against 206.2 with MTP2 alone** on a newer prompt set (greedy mean of five prompts, same sitting): 312.9 on a word problem (+34%), 271.7 on maths (+21%), 231.2 French (+10%), but 4-5% slower on code and story, output identical (315 W, throttle sampled through the run, power cap only); [conditions](../../model-cards/Qwen4-35B-A3B-UD-Q4_K_XL-NInfer-3090/README.md#measurements), [DFlash2](../../model-cards/Qwen4-35B-A3B-UD-Q4_K_XL-NInfer-3090/README.md#dflash2-drafter-beside-mtp) | |
| **Qwen4-35B-A3B, UD-Q4_K_XL** (new) | Tesla V100 32 GB | 262,144 tested | **4,840 tok/s** at 7.9K, 4,839 at 28.9K (`--prefill-chunk 4096 --prefill-batch-tokens 4096`, MTP2, 200 W; 3,165 and 2,989 before the volta-revival-35B port) | **305.6 tok/s** greedy returning an edited file (DFlash2 + MTP + n-gram copies, against 263.4 without), 193.2 code, 104.6 story (262,144 context, 200 W); the batch preset (MTP2 + n-gram copies, no drafter, one request) **509 tok/s** on an edited Python file and 513 on a shell script, against 195 and 194 without copies (2026-12-16); [conditions](../tesla-v100.md#qwen4-35b-a3b) | batch labelling: **7.79-8.21 requests/s** with 8 in flight (`--prefill-batch-tokens 4096 --prefill-chunk 4096 --ngram-ram-mib auto`, MTP2, 200 W), against 4.82-4.85 without batching and 6.67 for Qwen3.6-35B-A3B on the same job; 5.37-5.38 one at a time; [conditions](../tesla-v100.md#qwen4-35b-a3b) |
| **Inkling-2-Mini** (new) | RTX 3090 | **137,216** plain, 89,088 with DSpark and vision; **262,144** with both on `--kv-dtype rk4v4` (lossy, opt-in) | **2,421 tok/s** at 8.4K, 65,536 context with vision (Windows; 2,410 under WSL); 2,416 at 1.2K | **104 tok/s** plain (12 chats, WSL; 101.8 on Windows); 115.5 best with DSpark (code) | **282 tok/s** at C8 (plain, WSL; 277 on Windows) |
| **Muse Glimmer 1.5** (new, dense 30B, INT4 QAT) | RTX 3090 | **1,048,576** plain, **772,096** with DFlash2 (`k8i4` KV, native Windows, `--fit-context 32768`, `--prefill-chunk 4096`, `--vram-headroom-mib 1024`) | **2.90k tok/s** at 4.5K and 3.02k at 16K (3.09k at 4.1K, 2.98k at 15K and 2.43k at 79K with DFlash2; `k8i4` KV), cuBLAS int8 with rotated weights and activations | **162.5 tok/s** on chat (8 prompts, 1,024 tokens), **253.1** on code (DFlash2 15/7 adaptive + n-gram copies + tree verification, greedy, BF16 KV, 315 W, WSL); 49.2 plain | **486 tok/s** at C8 (DFlash2, 7 drafts), 446 at C4, 361 at C2; 292 plain at C8 (sampled, 315 W, WSL) |
| **Inkling-2-Mini** (new) | Tesla V100 32 GB | **262,144** with DSpark and vision | **2,727 tok/s** at 8K, 131,072 context, `--prefill-chunk 8192` (200 W); 2,170 at the default chunk (1,962 at 1K, 1,339 at 100K); 2,125 at 8K at the full 262,144 with DSpark and vision | **120.7 tok/s** (DSpark, maths, 250 W); 112.5 average over 12 chats, 79.8 plain (262,144 with vision, INT8 KV, 200 W) | **198 tok/s** at C8 (plain) |

RTX 3090 rows use the Linux launcher defaults (`rk4v4` KV) unless marked Windows. The 27B's code,
chat, 98K-context and 315 W C8 figures were measured on 2026-11-26 under Windows at a 315 W limit
(master `178d3b5e`; the 98K figure with the small-T P-tile fix, [conditions](#qwen38-27b-against-other-published-rtx-3090-figures-2026-11-26));
its 477 at C8 on 2026-10-02 at the stock 350 W. The V100 was
measured over a 3.3 GB/s eGPU link (PCIe Gen3 x4) on a 59 GiB host: Qwen rows on 2026-11-18 (the
two-lane figure 2026-11-20; the 27B's single-stream decode re-measured 2026-11-25 at 200 W on master `d309f3d8` (the comparison-chart run) and its plain and two-lane figures 2026-11-24, with `--verify-a8` and the int8-activation DFlash2 drafter, both the default in a V100 build, [conditions](../tesla-v100.md#qwen38-27b); Flash-Next decode re-measured 2026-11-25 at 200 W with the router's flags, with the MTP draft vocabulary now derived from the tokenizer; [conditions](../tesla-v100.md#qwen38-flash-next); Qwen3.6-35B-A3B on 2026-11-25 at 200 W and its concurrent decode 2026-11-29 (N different greedy chats of 256 tokens at once), [conditions](../tesla-v100.md#qwen36-35b-a3b)), Inkling-2-Mini on 2026-11-22 (master `dad1623b`, 250 W limit; the 12-chat decode figures re-measured 2026-11-23 at 200 W; prefill re-measured 2026-11-24 at 200 W with `--prefill-cublas`, the layers 20-23 experts on the tensor-core kernels). Inkling-2-Mini on the RTX 3090:
2026-11-23 under WSL and natively on Windows (master `311ad169a`), 315 W limit, its layers 20-23 experts held as their exact MXFP8 re-encoding (the default there).
Ternary Bonsai 2 27B's context and C8 figures: 2026-11-23, WSL and Windows, 315 W limit
([method](bonsai2-27b-rtx3090.md#several-requests-and-context)). Flash-Next's two-lane figure is the median of four runs on a rented Linux RTX 3090 (420 W limit, 2026-11-11;
[method](#a-linux-aio-bug-found-and-fixed-this-session-and-the-tuned-profiles-absolute-numbers-rtx-3090-2026-11-11)).
The V100 Qwen4-35B-A3B UD-Q4_K_XL and Q5_K/Q6_K prefill figures and the served prefill of the 27B NVFP4 QAD and Ternary Bonsai 2.5 were measured on 2026-12-15/16 at 200 W (peak 70 C, no thermal throttling) with the `sm_70` prompt kernels ported from [volta-revival-35B](../../README.md#credits), needle-recall prose, prompt tokens over time to first token, A B B A against master ([conditions](../tesla-v100.md#qwen4-35b-a3b)).
A blank cell has not been measured.
Full methods: [RTX 3090 benchmarks](../performance.md), [V100 guide](../tesla-v100.md),
[Inkling-2-Mini spec](../maintainer/inkling2-model.md).

**Two Qwen3.8-27B builds, so you can pick.** `qwen38-27b` (the default) is this fork's own Q4/Q5
conversion and the fastest. `qwen38-27b-qad` is [NVIDIA's quantization-aware-distilled NVFP4
checkpoint](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD), which NVIDIA trained to match the
BF16 model (within half a point on GPQA Diamond, IFBench and MMMU Pro by NVIDIA's own evaluation),
and it reads closer to full precision than the default here too (lower perplexity on every domain
measured). It is slower: served on a Tesla V100 with MTP3 it decodes 99 tok/s on code and 64 on
prose against the default's 110 and 77 with MTP3, and its DFlash2 (124 on code) trails the default's
139. Measured on the V100 only so
far. [Model card](../../model-cards/Qwen3.8-27B-NVFP4-QAD-NInfer-V100/README.md) ·
[V100 numbers](../tesla-v100.md#qwen38-27b-nvidias-nvfp4-qad-checkpoint)

**Qwen3.8-Flash-Next (preview, Windows)** runs on the same card too: a 512-expert MoE at 2 bits per
weight with its experts pinned in host RAM, at **1.15-1.18x Strata's plain decode** and
**109-113 tok/s with MTP**. A second, 3-bit build (Unsloth's UD-IQ3_XXS) reads about 7% better by perplexity at
roughly half the speed, so you can pick. [Details](../launchers.md#qwen38-flash-next-preview) · [every re-measurement](../performance.md)

![Qwen3.8-27B on one RTX 3090: llama.cpp against NInfer-3090 (llama.cpp figures from a third party's published run)](../assets/llamacpp-vs-ninfer-27b.svg)

![Qwen3.8-27B: upstream artifact vs this fork's 3090 conversion](../assets/qwen38-artifact-gains.svg)

The default 27B is this fork's own conversion ([model card](../../model-cards/Qwen3.8-27B-NInfer-3090/README.md)):
an importance-weighted encoder with signed scales and fewer bytes per decoded token, for a smaller
file, output closer to full precision, and faster decode on the same card.

The goal is the most rippin' Qwen inference stack for the 3000 series. It is a community project
maintained on a best-effort basis: issues and PRs are very welcome, but support and feature
### Performance on an RTX 3090

Headline numbers; the full measurements, methods, rejected experiments and earlier baselines are in
[performance](#rtx-3090-sm_86-findings--this-fork). Upstream's per-model pages
under `docs/performance/` were measured on an RTX 5090 and are not a statement about this fork.

#### Latest benchmarks

**Qwen3.8-Flash-Next (preview, Windows), same card.** A 512-expert MoE at 2 bits per weight, with all
33 GiB of experts pinned in host RAM: **1.15-1.18x Strata's plain decode** (81 / 80 / 78 tok/s after
a 1K / 8K / 32K prompt against 71 / 70 / 66), **109-113 tok/s with MTP** (the launcher default, same
tokens as plain decoding; 102.6 after a 128K prompt, in a separate run with the context raised above this release's 32K default) and **2,345 tok/s prefill** at 4K, 1.23x Strata's,
when the n-gram volume sits on NVMe. One request at a time by default (up to eight opt-in with `NINFER_CONCURRENCY=N`), 32K context in this release. Details
[below](../launchers.md#qwen38-flash-next-preview).

Re-measured on the v0.16.0 release binaries through `ninfer-serve` (2026-10-14, launcher flags, real
text, medians of four requests): **112 / 113 / 104 tok/s decode with MTP** after a 1.3K / 8.8K /
29K-token prompt against 84 / 82 / 83 without (1.34x to 1.38x at the shorter two, 1.26x at 29K), at
1,281 to 2,328 tok/s prefill, and a repeated 29K prompt answers its first word in 0.14 s. Measure
only after the model and `.ngram` volume have been read from disk once: a first run after clearing
RAM read 93 tok/s decode and a third of the prefill speed. Prefix reuse also works across forked
conversations on both Flash-Next and the 27B: after a 1+2 conversation was continued as 1+2+3 and
forked as 1+2+4, each branch could be continued again and reused its whole shared prefix, so a
14K-token branch step reached its first word in about 1.3-1.6 s against 5.7-6.5 s cold.
[Details](#v0160-release-binaries-all-three-models-2026-10-14).

A batch of opt-in options from #383 ("Basalt learnings") were measured on an RTX 3090 (2026-11-11,
each against the same option off, ABBA, 12 reps): **+15.47% prefill** with `--prefill-cpu-share 0.4`
(the clear win, every repetition faster), **+2.49% decode** with `--moe-gate-up-registers` (the best
decode-side gain). The tuned settings (`--profile tuned`, which the launchers use) turns on every option that
measured as a win or a wash; two options measured as clear regressions and stayed off
(`--ngram-prefetch`, `--cpu-verify-misses`). [Details](#basalt-learnings-options-measured-relative-to-off-rtx-3090-2026-11-11).

![Qwen3.8-Flash-Next on one RTX 3090: NInfer-3090 against Strata 0.1.38 on the same GGUF](../assets/flash-next-speed.svg)

The 27B speed rows were re-measured on 2026-10-02 for the 3090 conversion `download-model` now
fetches, in one sitting with upstream's artifact on the same binaries. Decode is
`tools/bench/run_chat_decode.py` on syv-ai's eight thinking-off prompts (1,024 tokens, INT8 KV,
greedy), where upstream's artifact gives 127 tok/s at C1 and 482 at C8. The 27B prefill is
`ninfer_bench` pp4096 on the cuBLAS route the launcher enables, chunk 4096, `rk4v4` KV, re-measured
2026-10-24 on an RTX 3090 at its stock 350 W under Linux (+0.156% perplexity for the route). The earlier 187 and
523 came from runs whose workload was not recorded and that this harness does not reproduce on
either artifact. The 35B prefill was measured on 2026-10-02 with its launcher settings (cuBLAS
route, chunk 4096, `rk4v4`; 5,470 tok/s on the previous default-route chunk 512). Its one-stream
decode is `ninfer_bench` tg512 with MTP3 and the draft head, `rk8v4` KV, on the v0.16.0 release
binaries (2026-10-14); its all-lanes figure is `ninfer_bench` with six concurrent requests of 128
tokens each, MTP3, INT8 KV and a 4,096-token context (2026-10-24, stock 350 W, Linux).
The 27B's 262,144 was measured with MTP3 and the draft head; the default DFlash2 profile reaches it
on a headless card by extrapolation, and the server fits the context to the free memory where it
does not. Sources and conditions are in the sections below.

##### Faster than v0.15.1

![Qwen3.8-27B on one RTX 3090: v0.15.1 against this release](../assets/perf-uplift.svg)

Measured 2026-10-13 on one RTX 3090, with the launcher's settings, as interleaved runs in one
sitting (so the pairs compare; the headline table above is an earlier session's absolute figures):

- **Long prompts are read faster.** A 16K prompt prefills 6% faster, 32K 12% and 64K 19%
  (1,823 to 2,172 tok/s). Prompts of 4K and below gain 1-2%.
- **Agent turns that write a file back decode faster.** Text copied from the prompt decodes at
  454 tok/s against 243 at 2K context (+87%) and 403 against 254 at 32K (+59%). That is the best
  case; a replay of whole agent sessions (four sessions of Read, Edit and explain turns, up to
  117K tokens) gained 42% decode at one lane, with turns that explain rather than copy unchanged
  to 5% slower. Method and tables: [performance](#n-gram-copy-drafting-rtx-3090-qwen38-27b).
- **Unchanged:** decode of text that is not a copy (-0.2% to -0.4%, same cost per round), and
  memory, apart from 18 MiB more reserved for copying.

Full table, method and what was not measured:
[performance/qwen3.8-27b](qwen3.8-27b.md#v0151-against-master-on-rtx-3090-2026-10-13).

#### Qwen3.8-27B

**Decode by speculative backend and concurrency.** Aggregate decode tok/s through the serving
route, thinking off, greedy; measured 2026-09-19 on upstream's artifact with a workload that was not
recorded (the headline table above is the reproducible re-measurement):

| C | MTP3 | DFlash2 K=7 | change |
|---:|---:|---:|---:|
| 1 | 135.0 | **187.1** | +38.6% |
| 2 | 238.2 | **313.5** | +31.6% |
| 4 | 387.4 | **406.2** | +4.9% |
| 8 | **522.8** | does not fit | — |

On mixed work with the tuned settings MTP3 is ahead from three lanes, and has been the default there since
2026-12-24: [248.9 tok/s against 200.6 at four](#qwen38-27b-mtp-by-default-from-three-lanes-2026-12-24).

**Prefill** reaches 2,989 tok/s at 4K with `--prefill-cublas --prefill-chunk 4096` (+0.156%
perplexity) and 1,649 tok/s on the default route. NInfer processes one long prefill at a time, so
cohort batching speeds up decode but not prompt ingestion.

**Re-measured on the v0.16.0 release binaries (2026-10-14, the launcher's `tuned` settings, rk4v4
KV).** Prefill is 3,143 tok/s at 4K and 2,893 at 16K in `ninfer_bench`. Through `ninfer-serve` on real
text, DFlash2 K=7 with n-gram copies decodes **126 tok/s** after a 1.3K-token prompt, 126 after 8.8K
and 110 after 29K; MTP3 gives 116, 119 and 114. `ninfer_bench` decodes from a one-token seed, so its
speculative rows (for example DFlash2 at 61 tok/s) are far below chat speed and only compare builds.
Method, the KV-format comparison and the tests run:
[performance](#v0160-release-binaries-all-three-models-2026-10-14).

**Against other published figures (2026-11-26).** On one RTX 3090 at 315 W, with the
launcher's settings, NInfer decodes 194.6 tok/s on code (open-jet reports 140), 133.2 on syv-ai's
eight chat prompts (HyperQwen reports 131.2 greedy), 47.7 without speculation (open-jet 42.9,
llama.cpp 41.5) and 421 tok/s at eight requests (HyperQwen 407), and prefills 2,367 tok/s at 1.2K
tokens (HyperQwen 1,940 at 1K). At 98K tokens of context it decodes 94.0 tok/s against open-jet's
95.9, the one workload where another engine reports more. The other figures are their authors' own;
chart, method and sources: [RTX 3090 comparison](#qwen38-27b-against-other-published-rtx-3090-figures-2026-11-26).

**Against vLLM on the same card (2026-10-02).** On the eight thinking-off prompts of
[syv-ai/qwen38-27b-rtx3090](https://github.com/syv-ai/qwen38-27b-rtx3090) with MTP3 and INT8 KV,
NInfer decodes 118.9 tok/s at C1 and 477 at C8 with the default 27B artifact (2026-10-02;
upstream's artifact on the same binaries: 112.7 and 482), against the 111-124 and 407.3 that
project reports for patched vLLM. Their card is capped at 250 W against this one's 350 W and they report 5-8%
run-to-run spread, so C1 is parity and C8 a lead, measured on different machines. That comparison
predates DFlash2 and the cuBLAS prefill route.

An opt-in integer-activation MLP route for cohort decode (`--mlp-a8-decode`) adds about 1.3% at C8
for a small, oracle-bounded change in output;
[details](#integer-activation-mlp-at-decode---mlp-a8-decode-opt-in).

#### Qwen3.6-35B-A3B

Aggregate decode with several requests at once, measured 2026-10-24 on an RTX 3090 at its stock
350 W: `ninfer_bench --concurrency N`, 128 output tokens per request from a one-token prompt, MTP3,
INT8 KV, a 4,096-token context, greedy, mean of three repetitions after a warm-up:

| Concurrent requests | Aggregate decode | MTP acceptance |
|---:|---:|---:|
| 1 | 231.1 tok/s | 51.3% |
| 2 | 323.0 tok/s | 56.3% |
| 4 | 411.3 tok/s | 56.1% |
| 6 | **452.8 tok/s** | 55.3% |

Single-stream decode with the launcher's speculation (MTP3 and the draft head) measures
**311.0 tok/s** in `ninfer_bench` tg512 with `rk8v4` KV on the same card and day, against 199.4
without speculation.
Re-measured on the v0.16.0 release binaries (2026-10-14): prefill **8,468 tok/s at 4K** and 7,749 at
16K (`ninfer_bench`, `rk8v4`, cuBLAS route); through `ninfer-serve` with the launcher's settings, 5,351
to 7,481 tok/s prefill and **272-286 tok/s decode** at 1.3K to 29K-token prompts, and 312.7 tok/s in
`ninfer_bench` tg512 with MTP3 against 204.5 without
([method and caveats](#v0160-release-binaries-all-three-models-2026-10-14)).

A longer 512-token-per-request check reached **286.8 tok/s at C1** and **399.1 aggregate tok/s at
C2**. Compatible-prefix reuse was validated end to end: a repeated 26-token prompt reused 24 tokens,
reducing measured prefill from 371 ms to 10 ms.

#### Vision

- **Qwen3.8-27B**: a 1,920×1,080 image expanded to 2,074 prompt tokens and was read correctly, with
  MTP3, INT8 KV and a 32K context: 3.29 s TTFT, 98.1 tok/s decode, 96.7% MTP acceptance.
- **Qwen3.6-35B-A3B**: three 1,920×1,080 images, 2,081 prompt tokens each, were read correctly with
  3.76–4.07 s TTFT and about 159 tok/s decode. That v0.6 test ran without speculation at 32K,
  because vision was then resident on the device; the overlay residency the launchers now use is
  what lets vision run beside MTP3 at the full context.

The artifacts also declare multi-image and video support; these tests validated still images.
