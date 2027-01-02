# Learned KV transform: experiment, not for merging

Question: does a transform fitted to each KV head let the cache hold the same quality in less memory, or better
quality in the same memory? Measured 2027-01-02 on the RTX 3090. Not built: it missed the bar set beforehand.

Bar: 30% less damage at rk4v4's size, or int8's quality in 25% less memory.

Qwen3.8-27B, KLD against a BF16 cache, 16,376 held-out positions (95% range of the ratio from a block bootstrap):

| Cache | Bytes/token | KLD | Against |
|---|--:|--:|---|
| int8 | 33,792 | 0.00061 | |
| rk8v4 | 26,112 | 0.00146 | |
| rk4v4 | 17,920 | 0.00307 | |
| new 8/6/4-bit blocks (C368) | 23,552 | 0.00085 | int8: 1.40 (1.28-1.46) |
| new 8/4-bit blocks (B368) | 23,552 | 0.00107 | int8: 1.76 (1.61-1.88) |
| transform + rk8v4 (simulated) | 26,112 | 0.00138 | rk8v4: 0.94 (0.87-1.00) |
| transform + rk4v4 (real kernels) | 17,920 | 0.00234 | rk4v4: 0.76 (0.67-0.84) |

Perplexity against the BF16 cache does not improve: +0.28% with the transform, +0.12% for rk4v4 today.
Muse Glimmer, simulated, 8,188 positions: k8i4 0.00512; with the transform 0.00426 (0.83, 0.79-0.89); with
Lloyd-Max value levels too 0.00401 (0.78, 0.73-0.83). 4-bit keys: 0.00745.

Cost around the unchanged rk4v4 kernels, 27B, one user, three pairs: plain decode -0.9% (-1.2, -0.8, -0.6),
pp8192 -0.3%, MTP round time 27.0/27.1 to 27.1/27.1 ms (two pairs). Do not compare the MTP tokens/s: the two arms write
different text. Not measured: several lanes, long contexts, other cards, needle-style recall.

The transform that worked is half-whitening in front of an existing format: `z = H diag(l^-1/4) V^T S (x - mean)`,
`S` the square root of the vector's effect on the output, `l, V` the eigenvectors of `S C S`. See `half.py`.

- `NINFER_KV_DUMP=DIR` saves raw vectors, `NINFER_KV_SIM=FILE` simulates a format, `NINFER_KV_BASIS=FILE` runs the real
  transform. Use `--kv-value-means off`; `--kv-dtype bf16` for the first two and `rk4v4` for the last.
- The scripts expect to run from `tmp/kvx`, with this machine's paths.

## Round 3: 32K windows and coding sessions

Keys are rotated by position, and the first calibration only saw positions below 4K. `stats3.py` reads 32K windows of
the held-out corpus and `arms.py` averages the key and query moments over positions up to 131K. Scored on four 32K
agent sessions, counting only assistant tokens: a chat-tuned model cannot predict user and tool text (reference
perplexity in the thousands), so those rows say nothing.

| Against today's default | KLD ratio (95% range) |
|---|--:|
| 27B rk4v4, first calibration | 0.92 (0.88-0.97) |
| 27B rk4v4, 32K windows and averaged positions | 0.81 (0.76-0.86) |
| the same, with agent sessions in the calibration | 0.83 (0.78-0.88) |
| Glimmer k8i4, simulated | 0.89 (0.84-0.93) |
| Glimmer k8i4 size with Lloyd-Max values, simulated | 0.86 (0.82-0.91) |
