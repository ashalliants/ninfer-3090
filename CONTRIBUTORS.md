# Contributors

NInfer-3090 is maintained by [Don-Chad](https://github.com/Don-Chad) and is
derived from [Neroued/ninfer](https://github.com/Neroued/ninfer). This file
keeps durable, human-visible credit for merged contributions.

| Contributor | Contribution | Pull request |
| --- | --- | --- |
| [airtonix](https://github.com/airtonix) | Linux and Docker build and release support | [#1](https://github.com/Don-Chad/ninfer-3090/pull/1) |
| [justinlime](https://github.com/justinlime) | NixOS build support | [#5](https://github.com/Don-Chad/ninfer-3090/pull/5) |
| [sry9681](https://github.com/sry9681) | Device-wide GPU-memory startup fix | [#6](https://github.com/Don-Chad/ninfer-3090/pull/6) |
| [ColeWheatley](https://github.com/ColeWheatley) | SM86 runtime/GDN fixes, ECC diagnostics, and GeForce-safe Docker support | [#7](https://github.com/Don-Chad/ninfer-3090/pull/7) |
| [iamwavecut](https://github.com/iamwavecut) | swscale destination-alignment JPEG safety fix | [#11](https://github.com/Don-Chad/ninfer-3090/pull/11) |
| [nasedkinpv](https://github.com/nasedkinpv) | Tool-call parser crash fix | [#12](https://github.com/Don-Chad/ninfer-3090/pull/12) |
| [wmehanna](https://github.com/wmehanna) | In-place system-turn rendering for Claude Code prefix reuse | [#13](https://github.com/Don-Chad/ninfer-3090/pull/13) |
| [mgscreativa](https://github.com/mgscreativa) | Thinking-budget boundary fix (no more `thinking_budget_capacity_insufficient` near the end of the output window); premature KV-loan race diagnosis and gate fix behind a vision `std::bad_alloc` | [#156](https://github.com/ashalliants/ninfer-3090/pull/156), [#138](https://github.com/ashalliants/ninfer-3090/pull/138) (kept in [#145](https://github.com/ashalliants/ninfer-3090/pull/145)) |
| [kyhoavuong](https://github.com/kyhoavuong) | Long-session 27B Host-cache diagnosis and measurements, and the state-image demotion fix (a state demotion with no free image run frees a whole image, not scattered KV bytes) | [#409](https://github.com/ashalliants/ninfer-3090/pull/409) |
| [jajmangold](https://github.com/jajmangold) | Tesla V100 (`sm_70`) ternary speedups for Ternary Bonsai: prefill through the FP16 cuBLAS route instead of emulated int8 `mma` (3.4x), and small-T decode on native `dp4a` (2.0x); Nanbeige4.3-3B support: the Metaspace tokenizer, converter, looped forward, engine wiring, n-gram speculation and load-time Q8_0 weights | [#659](https://github.com/ashalliants/ninfer-3090/pull/659), [#660](https://github.com/ashalliants/ninfer-3090/pull/660) (kept in [#683](https://github.com/ashalliants/ninfer-3090/pull/683)), [#797](https://github.com/ashalliants/ninfer-3090/pull/797), [#798](https://github.com/ashalliants/ninfer-3090/pull/798), [#800](https://github.com/ashalliants/ninfer-3090/pull/800) |
| [dongioia](https://github.com/dongioia) | Qwen4-35B-A3B BF16 n-gram volume: the Q8_0-vs-BF16 quality measurements, the design, and the engine, op and re-encoding tool | [#773](https://github.com/ashalliants/ninfer-3090/pull/773) (from [#771](https://github.com/ashalliants/ninfer-3090/issues/771)) |
| [ddominet](https://github.com/ddominet) | Qwen4-35B-A3B prompt processing on the Tesla V100 (`sm_70`), from [volta-revival-35B](https://github.com/ddominet/volta-revival-35B): tensor-core expert, attention, dense, gated-delta-net and hyper-connection kernels, and 16K-token prompt calls | [#794](https://github.com/ashalliants/ninfer-3090/pull/794) |
| [dnllln](https://github.com/dnllln) | Muse Glimmer 1.5 speedups from [#886](https://github.com/ashalliants/ninfer-3090/pull/886): faster Q4_K prompt processing (weight unpacking, vectorised result stores, and the idea of applying SwiGLU while storing), an INT8 prompt attention kernel for the `k8i4` cache, tuned vision-tower kernels, and the idea of keeping only the recent tokens of the sliding-window layers | [#886](https://github.com/ashalliants/ninfer-3090/pull/886) (kept in [#891](https://github.com/ashalliants/ninfer-3090/pull/891), [#892](https://github.com/ashalliants/ninfer-3090/pull/892), [#893](https://github.com/ashalliants/ninfer-3090/pull/893), [#894](https://github.com/ashalliants/ninfer-3090/pull/894)) |

## Adapted code

The Qwen3.8-Flash-Next work adapts code from [Infernix](https://github.com/wallawalla47/infernix)
by [wallawalla47](https://github.com/wallawalla47) (Apache-2.0), itself a fork of NInfer: so far the n-gram volume format, the
model's config keys and n-gram hash derivation, the offloaded sparse-MoE Op (its contract,
routing, dispatch, staging, CPU worker team and miss service, and its canonical-arithmetic method),
the model's forward pass, and its Program pieces: the VRAM expert cache (LFRU frames, warm-start
state), the RAM and VRAM ledgers, the elastic VMM KV pool, the VRAM monitor, the Engine instance,
and the image path's RoPE positions and encode window.
Each adapted file says so in its header.

The Tesla V100 (`sm_70`) prompt-processing work for Qwen4-35B-A3B comes from
[volta-revival-35B](https://github.com/ddominet/volta-revival-35B) by [ddominet](https://github.com/ddominet)
(Apache-2.0), a fork of NInfer-3090: the tensor-core expert kernels (Q5_K, Q6_K and Q8_0), the four-query attention
and its index scoring, the FP16 dense and router-projection routes, the chunked gated delta net, the hyper-connection
kernels, and Qwen4's 16K-token prompt calls with expert frames lent to them.
