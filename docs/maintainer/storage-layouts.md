# NInfer Persistent Storage Layouts

This reference records the persistent tensor layouts and resource encoding used by current
`.ninfer` artifacts, including alignment, byte order, padding, encoded-size rules, and logical
decode. Numeric semantics come from [`tensor-formats.md`](tensor-formats.md); framing and object
ranges come from [`artifact-container.md`](artifact-container.md).

## 1. Registered identities

The storage registry contains exactly these identities:

| Identity | Kind | Compatible numeric formats | Logical shape | Object alignment |
|---|---|---|---|---:|
| `contiguous_le_v1` | tensor layout | `bf16`, `fp32`, `int32` | rank `0..16` | 256 bytes |
| `row_split_k128_v1` | tensor layout | `q4_g64_fp16`, `q5_g64_fp16`, `q6_g64_fp16`, `q8_g32_fp16`, `t2_g128_fp16` | rank 2 `[N,K]` | 256 bytes |
| `block_scale_k16_m128x4_v1` | tensor layout | `nvfp4` | rank 2 `[N,K]`, `N % 128 == 0`, `K % 64 == 0` | 256 bytes |
| `row_scale_v1` | tensor layout | `fp8_e4m3fn_row_bf16` | rank 2 `[N,K]` | 256 bytes |
| `ggml_blocks_v1` | tensor layout | the thirteen `ggml_*` block formats | rank `1..16`, `K % values_per_block == 0` | 256 bytes |
| `ggml_expert_record_v1` | tensor layout | the `ggml_rec_*` expert record formats (Section 7) | rank 3 `[E,H,I]`, `H` and `I` whole blocks of their parts | 256 bytes |
| `mxfp4_up_down_record_v1` | tensor layout | `mxfp4` (Section 8) | rank 3 `[E,H,I]`, `H % 32 == 0`, `I % 32 == 0` | 256 bytes |
| `raw_bytes_v1` | resource encoding | not applicable | nonempty byte string | 1 byte |

These format/layout pairs define the current codec support. Native consumer requirements are
covered separately in Section 11.

Object alignment applies to the object's payload-relative `offset` in the `.ninfer` JSON. Internal
plane offsets and padding belong to the selected layout. Inter-object padding belongs to the
container and is not included in an object's `bytes`.

The helper used below is:

```text
align_up(x, a) = ceil_div(x, a) * a
```

All formula inputs and intermediate results are nonnegative integers. The container implementation
must reject a shape or calculation that cannot be represented by its file-offset and size types.

## 2. `contiguous_le_v1`

### 2.1 Logical traversal

`contiguous_le_v1` stores direct logical words in C order: the last logical dimension varies
fastest. For shape `[D0, D1, ..., D(r-1)]`, coordinate `[i0, i1, ..., i(r-1)]` has linear index:

```text
index = (((i0 * D1 + i1) * D2 + i2) ... ) * D(r-1) + i(r-1)
```

A rank-zero shape `[]` contains one scalar word. For every other legal shape:

```text
elements = product(shape)
```

The layout performs no reshape, transpose, type conversion, or numerical canonicalization. Those
operations, when required, occur before layout encoding under the model-specific conversion recipe.

### 2.2 Word bytes

Words are serialized least-significant byte first:

| Format | Bytes per element | Stored word |
|---|---:|---|
| `bf16` | 2 | the exact 16-bit bfloat16 logical word, little-endian |
| `fp32` | 4 | the exact 32-bit IEEE-754 binary32 logical word, little-endian |
| `int32` | 4 | the exact 32-bit two's-complement logical word, little-endian |

Signed zero, subnormal, infinity, NaN payload, and integer-word behavior are determined by the
numeric-format contract. The layout only preserves the word bits.

### 2.3 Encoded size

There is no internal prefix, stride table, per-row padding, or trailing padding:

```text
payload_bytes = elements * bytes_per_element(format)
```

The tensor object's JSON `bytes` must equal `payload_bytes` exactly.

## 3. `row_split_k128_v1`

### 3.1 Logical and physical geometry

The logical tensor is a positive rank-two matrix `[N,K]`. The format supplies code width `b` and
group size `G`:

| Format | `b` | `G` | Base bytes per group `B` | High bytes per group `H` |
|---|---:|---:|---:|---:|
| `q4_g64_fp16` | 4 | 64 | 32 | 0 |
| `q5_g64_fp16` | 5 | 64 | 32 | 8 |
| `q6_g64_fp16` | 6 | 64 | 32 | 16 |
| `q8_g32_fp16` | 8 | 32 | 32 | 0 |
| `t2_g128_fp16` | 2 | 128 | 32 | 0 |

The layout extends the last axis to a multiple of 128:

```text
K_pad              = align_up(K, 128)
groups_per_row     = K_pad / G
logical_groups     = ceil_div(K, G)
physical_group_cnt = N * groups_per_row
```

`K_pad` is physical geometry and is not added to the JSON `shape`. Because every registered group
size divides 128, `groups_per_row` is integral.

For the final partially logical group, lanes whose column is at least `K` have signed code zero. Its
scale remains the scale of the logical group defined by the numeric-format contract. Any complete
physical group after `logical_groups` has scale word `0x0000` and all codes zero. Physical padding
therefore cannot change a decoded logical value.

### 3.2 Payload planes

The payload contains three conceptual planes in this order:

```text
base-code plane
zero padding to a 256-byte boundary
optional high-bit plane
zero padding to a 256-byte boundary
binary16 scale plane
```

Q4, Q8 and T2 have no high-bit bytes. They still place the scale plane at the first 256-byte boundary
after the base-code plane. There is no padding after the scale plane inside the object.

Within every plane, traversal order is:

```text
row 0 group 0, row 0 group 1, ..., row 1 group 0, ...
```

Bytes belonging to one group are adjacent.

### 3.3 Base-code plane

For Q4, Q5, and Q6, let `q[i]` be lane `i`'s signed code and let:

```text
u[i] = q[i] modulo 2^b
```

be its unsigned `b`-bit two's-complement word. Each consecutive lane pair occupies one base byte:

```text
base[j] = (u[2*j] & 0x0f) | ((u[2*j + 1] & 0x0f) << 4)
```

Thus the even lane is in the low nibble and the odd lane is in the high nibble. Every G64 group
occupies 32 base bytes.

For Q8, each lane occupies one byte containing its exact 8-bit two's-complement word. Lane `i`
occupies byte `i`, so every G32 group occupies 32 base bytes. The numeric-format restriction that
excludes code `-128` remains in force.

For T2, four consecutive lanes share one byte, lowest lane in the lowest bits:

```text
base[j] = u[4*j] | (u[4*j + 1] << 2) | (u[4*j + 2] << 4) | (u[4*j + 3] << 6)
```

with `u[i] = q[i] modulo 4`, so every G128 group occupies 32 base bytes and T2 has no high-bit
plane.

The complete base plane is the concatenation of these per-group byte sequences in plane traversal
order.

### 3.4 High-bit plane

Only Q5 and Q6 have a high-bit plane. For each lane:

```text
high[i] = (u[i] >> 4) & ((1 << (b - 4)) - 1)
```

The high-bit stream is lane-major. Within one lane, bit 4 is emitted first, followed by bit 5 for
Q6. Stream bit `t` is stored in bit `(t mod 8)` of byte `floor(t / 8)`; bit zero is therefore the
first bit of every byte.

Equivalently:

- Q5 byte 0 contains the high bit of lanes 0 through 7 in byte bits 0 through 7;
- Q6 byte 0 contains lane 0 bits 4 and 5 in byte bits 0 and 1, lane 1 bits 4 and 5 in byte bits 2
  and 3, and so on.

One Q5 G64 group occupies 8 high bytes. One Q6 G64 group occupies 16 high bytes.

### 3.5 Scale plane

Every physical group owns one 16-bit scale word. Scale words follow the same row/group traversal as
the code planes and are stored little-endian:

```text
scale_index(row, group) = row * groups_per_row + group
```

For a logical group, the word is exactly the binary16 multiplier defined by its numeric format. The
padding rule in Section 3.1 defines the scale words for wholly physical groups.

### 3.6 Plane offsets and encoded size

Let:

```text
base_bytes  = N * groups_per_row * B
high_bytes  = N * groups_per_row * H
scale_bytes = N * groups_per_row * 2

base_offset  = 0
high_offset  = align_up(base_bytes, 256)
scale_offset = high_offset + align_up(high_bytes, 256)

payload_bytes = scale_offset + scale_bytes
```

The byte ranges are:

```text
base  = [base_offset,  base_offset  + base_bytes)
high  = [high_offset,  high_offset  + high_bytes)
scale = [scale_offset, scale_offset + scale_bytes)
```

When `H = 0`, `high_bytes = 0` and `scale_offset = high_offset`. Bytes between the end of the base
plane and `high_offset`, and between the end of a nonempty high plane and `scale_offset`, are zero.

The tensor object's JSON `bytes` must equal `payload_bytes`; it does not include the gap needed to
align the following object.

For example, a Q5 tensor with shape `[2,130]` has `K_pad=256`, four groups per row,
`base_bytes=256`, `high_bytes=64`, `scale_bytes=16`, `high_offset=256`, `scale_offset=512`, and
`payload_bytes=528`.

### 3.7 Row views and row slices

Row addressability is an intrinsic property of this layout. Define:

```text
base_row_bytes  = groups_per_row * B
high_row_bytes  = groups_per_row * H
scale_row_bytes = groups_per_row * 2
```

A non-owning logical view of consecutive rows `[row_begin, row_begin + row_count)` uses:

```text
base_view  = base_offset  + row_begin * base_row_bytes
high_view  = high_offset  + row_begin * high_row_bytes   # absent when H = 0
scale_view = scale_offset + row_begin * scale_row_bytes
```

and spans `row_count * base_row_bytes`, `row_count * high_row_bytes`, and
`row_count * scale_row_bytes` in the respective planes. Its logical shape is `[row_count,K]` and it
retains the parent object's `K_pad` and `groups_per_row`. A row view is therefore three plane spans,
not one assumed-contiguous payload range.

If those rows are materialized as a standalone payload, their three row spans are concatenated in
the same plane order, with the plane offsets and zero padding recomputed from Section 3.6 using
`N=row_count`. This produces another valid `row_split_k128_v1` tensor without decoding or repacking
individual codes.

## 4. `block_scale_k16_m128x4_v1`

This layout stores only rank-two `nvfp4` matrices `[N,K]` satisfying:

```text
N > 0
K > 0
N % 128 == 0
K % 64 == 0
```

It adds no logical padding. Let:

```text
code_plane_bytes      = N * K / 2
scale_plane_offset    = align_up(code_plane_bytes, 256)
scale_plane_bytes     = N * K / 16
weight_divisor_offset = scale_plane_offset + scale_plane_bytes
payload_bytes         = weight_divisor_offset + 4
```

The payload is a row-major E2M1 packed-code plane, zero padding to `scale_plane_offset`, a
swizzled E4M3FN scale plane, and the little-endian FP32 weight-divisor word. Within each packed code
byte, the low nibble is the smaller K coordinate and the high nibble is the next coordinate.

For logical row `n`, scale-group coordinate `g=floor(k/16)`, and `K_tiles=K/64`, define:

```text
row_tile   = floor(n / 128)
row_inner  = n % 128
scale_tile = floor(g / 4)
scale_lane = g % 4
```

The scale word's byte offset within the scale plane is:

```text
(row_tile * K_tiles + scale_tile) * 512
+ (row_inner % 32) * 16
+ floor(row_inner / 32) * 4
+ scale_lane
```

Layout decoding must recover the original packed E2M1 words, natural `[N,K/16]` E4M3FN scale-word
matrix, and exact divisor word. It never decodes and re-encodes either floating-point format.

## 5. `row_scale_v1`

`row_scale_v1` stores only rank-two `fp8_e4m3fn_row_bf16` matrices `[N,K]` with positive
dimensions. It adds no logical or physical matrix padding. Let:

```text
code_plane_bytes   = N * K
scale_plane_offset = align_up(code_plane_bytes, 256)
scale_plane_bytes  = N * 2
payload_bytes      = scale_plane_offset + scale_plane_bytes
```

The payload begins with one row-major E4M3FN byte per logical weight. Coordinate `[n,k]` is stored
at code-plane offset `n * K + k`. Zero bytes fill the interval from `code_plane_bytes` to
`scale_plane_offset`.

The scale plane contains one little-endian BF16 word per logical row in increasing `n` order. Scale
word `n` begins at `scale_plane_offset + 2 * n`. The layout neither converts the BF16 multiplier nor
combines it with its E4M3FN row. Code and scale validity and represented-weight reconstruction are
defined by `fp8_e4m3fn_row_bf16` in [`tensor-formats.md`](tensor-formats.md).

A logical row view consists of its `K` consecutive code bytes and its one BF16 scale word; those two
spans are not one assumed-contiguous payload range. A standalone consecutive slice or row gather is
encoded by concatenating the selected code rows, recomputing the scale-plane alignment for the new
row count, and appending the selected scale words in the same row order. It does not decode or
requantize either plane.

## 6. `ggml_blocks_v1`

`ggml_blocks_v1` stores a GGML block format of shape `[..., K]` (rank 1 through 16) with no
padding. Let `B` and `S` be the format's values and bytes per block, and `rows` the product of the
leading dimensions (1 for rank 1):

```text
row_bytes     = (K / B) * S
payload_bytes = rows * row_bytes
```

A row is its `K / B` blocks in increasing K order, each block's bytes unchanged, and rows follow in
C order of the leading coordinates. Logical element `[r, k]` of the `[rows, K]` view lives in block
`k / B` of row `r`, at payload offset `r * row_bytes + (k / B) * S`.

A GGUF tensor with dimensions `(ne0 = K, ne1, ne2, ...)` therefore has the logical shape
`[..., ne2, ne1, K]` and identical bytes. Consecutive complete rows form one contiguous byte range,
so a row slice or a group of parameters packed by concatenating complete rows needs no repacking.

## 7. `ggml_expert_record_v1`

`ggml_expert_record_v1` stores a routed-expert bank of logical shape `[E, H, I]` (experts, hidden
size, intermediate size) in one of the `ggml_rec_*` formats, one record per expert, so an expert
moves as one byte range. The record format names two GGML block formats: `gate_up` with block
`(B1, S1)` and `down` with block `(B2, S2)`, as in Section 6. `H % B1 == 0` and `I % B2 == 0`.

```text
gate_up_row_bytes = (H / B1) * S1          # a gate or up row: K = H
down_row_bytes    = (I / B2) * S2          # a down row: K = I
gate_bytes        = I * gate_up_row_bytes
up_offset         = align_up(gate_bytes, 256)
down_offset       = align_up(up_offset + gate_bytes, 256)
record_bytes      = down_offset + H * down_row_bytes
record_stride     = align_up(record_bytes, 256)
payload_bytes     = E * record_stride
```

Record `e` starts at `e * record_stride`. Inside it, the expert's gate matrix `[I, H]` starts at 0,
its up matrix `[I, H]` at `up_offset` and its down matrix `[H, I]` at `down_offset`; each part is
`ggml_blocks_v1` rows (Section 6), its blocks unchanged. The bytes between parts and after the
last part up to the stride are zero; a decoder rejects other contents. The loader places the
object's bytes unchanged.

For a GGUF expert bank, expert `e`'s gate rows are rows `[e*I, (e+1)*I)` of `ffn_gate_exps`, its up
rows those of `ffn_up_exps`, and its down rows rows `[e*H, (e+1)*H)` of `ffn_down_exps`, so the
inverse of the packing recovers each GGUF tensor's bytes exactly. At Qwen3.8-Flash-Next's
`[512, 2560, 640]` every part of every registered pair is a multiple of 256 bytes, so the records
carry no padding. A layer's bank may use any pair, and the packs mix pairs (and downs) across
layers. `record_stride` in bytes:

| Gate/up | Q2_0 down (180-byte rows) | IQ4_NL down (360-byte rows) |
|---|---:|---:|
| IQ1_M | 1,177,600 | |
| IQ2_XXS | 1,305,600 | 1,766,400 |
| IQ2_XS | 1,408,000 | 1,868,800 |
| IQ2_S | 1,510,400 | 1,971,200 |
| IQ3_XXS | 1,715,200 | 2,176,000 |
| IQ3_S | 1,868,800 | 2,329,600 |
| IQ4_XS | | 2,662,400 |

The MTP drafter's `ggml_rec_q2_0_q2_0` record is 1,382,400 bytes.

The eight pairs of the GSQ-RCO V4.1-Flash IQ2_XXS build have K-quant downs: IQ1_M, IQ2_XXS or
IQ2_XS rows over `I`, so `I` must be a multiple of 256 (the Qwen3.8 shape's 640 is not). At
V4.1-Flash's `[384, 5120, 2304]` a gate or up row is `20` blocks and a down row `9` blocks, every
part is a multiple of 256 bytes and `record_stride` in bytes is:

| Gate/up | IQ1_M down (504-byte rows) | IQ2_XXS down (594-byte rows) | IQ2_XS down (666-byte rows) |
|---|---:|---:|---:|
| IQ1_M | 7,741,440 | 8,202,240 | |
| IQ2_XXS | 8,663,040 | 9,123,840 | 9,492,480 |
| IQ2_XS | 9,400,320 | 9,861,120 | 10,229,760 |

(`ggml_rec_iq1_m_iq1_m` through `ggml_rec_iq2_xs_iq2_xs`; the table lists the eight that are registered, a
blank is not registered.) The expert kernels do not run these downs yet; an artifact can hold them.

`ggml_rec_nvfp4_nvfp4` at Inkling-2-Mini's `[128, 2304, 1152]`: a gate or up row is 36 blocks (1,296 B) and a
down row 18 blocks (648 B), so each part is 1,492,992 B and `record_stride` is 4,478,976 B.

## 8. `mxfp4_up_down_record_v1`

`mxfp4_up_down_record_v1` stores a gateless routed-expert bank of logical shape `[E, H, I]`
(experts, hidden or latent size, intermediate size) in `mxfp4`
([tensor formats](tensor-formats.md) Section 3.7), one record per expert, so an expert moves as one
byte range. Each expert has an up matrix `[I, H]` (K = H) and a down matrix `[H, I]` (K = I) and no
gate matrix (a non-gated activation such as ReLU² sits between them). `H % 32 == 0` and
`I % 32 == 0`. A record holds four parts:

```text
up_code_bytes     = I * (H / 2)            # up codes   [I, H/2]
up_scale_offset   = align_up(up_code_bytes, 256)
up_scale_bytes    = I * (H / 32)           # up scales  [I, H/32]
down_offset       = align_up(up_scale_offset + up_scale_bytes, 256)
down_code_bytes   = H * (I / 2)            # down codes [H, I/2]
down_scale_offset = align_up(down_offset + down_code_bytes, 256)
down_scale_bytes  = H * (I / 32)           # down scales [H, I/32]
record_bytes      = down_scale_offset + down_scale_bytes
record_stride     = align_up(record_bytes, 256)
payload_bytes     = E * record_stride
```

Record `e` starts at `e * record_stride`; inside it the up codes start at 0 and the other parts at
their offsets. Each part is row-major: row `n` of a code part is its `K / 2` bytes, with element `2j`
in the low nibble and `2j+1` in the high nibble of byte `j`, and row `n` of a scale part is its
`K / 32` E8M0 bytes, group `g` covering elements `32g .. 32g+31`. These are the checkpoint's
`weight` and `weight_scale` tensors byte for byte (for a Mistral MXFP4 checkpoint, expert `e`'s
`w1` is the up matrix and `w2` the down matrix), so a converter copies them unchanged and the
inverse recovers them exactly. The bytes between parts and after the last part up to the stride are
zero; a decoder rejects other contents, and a scale byte above 252. The loader places the object's
bytes unchanged.

At NemoChonk-Nano-95B-A7B's `[512, 768, 4096]` every part is a multiple of 256 bytes, so the records
carry no padding: up codes 1,572,864 B, up scales 98,304 B (at 1,572,864), down codes 1,572,864 B
(at 1,671,168), down scales 98,304 B (at 3,244,032), and `record_bytes = record_stride =
3,342,336` B (4.25 bits per weight). A layer's bank is 1,711,276,032 B.

## 9. `raw_bytes_v1`

`raw_bytes_v1` is a resource encoding, not a tensor layout. Its enclosing object payload is
the resource byte string itself:

```text
payload_bytes = resource_length
alignment     = 1
```

It has no embedded length, header, terminator, filename, character encoding, compression, or
trailing padding. The resource object's JSON `bytes` is its exact nonzero length, and a reader
returns the complete span unchanged. A model contract assigns a resource name and interprets those
bytes; the common encoding does not infer that meaning from the name.

## 10. Decode boundary

Layout decoding yields only persistent logical words:

- `contiguous_le_v1` yields the direct BF16, FP32, or I32 words in logical coordinate order;
- `row_split_k128_v1` yields the grouped signed codes and binary16 scales for logical columns
  `0..K-1`, discarding physical columns `K..K_pad-1`;
- `block_scale_k16_m128x4_v1` yields the packed E2M1 words, natural E4M3FN group-scale words, and
  matrix-level FP32 weight divisor;
- `row_scale_v1` yields the natural row-major E4M3FN code words and one BF16 multiplier per logical
  row;
- `ggml_blocks_v1` yields each row's GGML blocks unchanged, and `ggml_expert_record_v1` each
  expert's gate, up and down rows of GGML blocks unchanged;
- `mxfp4_up_down_record_v1` yields each expert's up and down E2M1 code bytes and E8M0 scale bytes
  unchanged;
- `raw_bytes_v1` yields the enclosing resource bytes.

Dequantized values follow the reconstruction rule in `tensor-formats.md`. This document does
not select a quantization encoder, output dtype, accumulation dtype, kernel, runtime device layout,
or model consumer.

## 11. Logical views and native operands

Bindings address C-order logical element ranges of a parent object. The parent retains its full
geometry and backing allocation, so a view can locate code and scale planes using the original
matrix dimensions. Materialization uploads each required parent once and binds non-owning views.

[`weight_view.cpp`](../../src/core/weight_view.cpp) provides plane addressing and the bridge to
native operands. Direct tensors can use a contiguous element range. Grouped integer matrices can
use consecutive complete rows with unchanged K, using independent code, high-bit and scale pointers.

GGML block matrices in `ggml_blocks_v1` use consecutive complete rows the same way, with one code
pointer and no scale plane: each block carries its scales. An `ggml_expert_record_v1` bank has no
native `Weight`; its consumer addresses each expert's parts with `ggml_record_part` (format,
offset, rows, K and row bytes of one part of one record), and a record is one
`record_stride`-byte range for staging and residency. An `mxfp4_up_down_record_v1` bank likewise has
no native `Weight`; `mxfp4_record_part` gives one expert's up or down code and scale offsets, rows,
K and row bytes. Geometry and offsets are 64-bit throughout;
the native `Weight` is 32-bit per axis and refuses a dimension beyond `INT32_MAX` rather than
truncating it.

The current native `Weight` bridge requires a complete parent for FP8 and NVFP4. Their consumers
use the complete matrix geometry for plane addressing; a row slice cannot be passed as though its
payload were a newly packed smaller matrix. Adjacent logical projections can still share one
parent: when the chosen fused implementation consumes their complete union, it receives that
parent as one native weight.

Offline codecs can produce a standalone slice with its own plane offsets. The loader does not
perform that transformation. An execution implementation that accepts additional view forms must
consume the original parent geometry correctly.

## 12. The n-gram volume (outside the artifact)

Qwen3.8-Flash-Next's PLE n-gram table (320,001,536 rows) is read a few rows per token and never
materialized, so it is not a `.ninfer` object: the converter writes it as a separate n-gram
volume file, Infernix's `NINFERNG` format with a row-format field added
([`ngram_volume.py`](../../tools/artifact/ngram_volume.py)). The artifact's text config records
the volume's geometry and 16-byte id in `ngram_table`; the runtime opens the volume by path and
checks both.

```text
offset size field
0      8    magic "NINFERNG"
8      4    version, 2 (Infernix's version 1 holds FP8 rows and has no row format)
12     4    header_bytes, 4096
16     8    rows
24     4    row_bytes
28     4    rows_per_block = floor(4096 / row_bytes)
32     4    block_bytes, 4096
36     8    blocks = ceil(rows / rows_per_block)
44     16   volume id
60     32   row format: a NUL-padded ggml_* block format name, or bf16
```

All integers are little-endian and the rest of the 4096-byte header block is zero. Block `b` is
at `4096 * (1 + b)` and holds rows `b * rows_per_block` onward, each row's GGML blocks unchanged
(a row is `ggml_blocks_v1`, Section 6); the bytes after `rows_per_block * row_bytes`, and the slots
of the missing rows in the last block, are zero. No row crosses a block, so a row is one direct
4 KiB read at:

```text
offset(row r) = 4096 + (r / rows_per_block) * 4096 + (r % rows_per_block) * row_bytes
file_bytes    = 4096 * (1 + blocks)
```

For the 90-byte IQ4_NL rows of the 160-wide table, 45 rows fill 4050 bytes of each block and 46 are
zero: 7,111,146 blocks, 29,127,258,112 bytes with the header (1.1% more than the unpaged rows).

A volume may hold the artifact's table in another row format than `ngram_table` records. Before
loading, the server reads the volume's header; when its row count and volume id are the artifact's
and its row format is one the PLE Op decodes (`ggml_iq4_nl`, `ggml_q8_0` or `bf16`, BF16 rows being
the table's words, two bytes per value), it serves the volume's geometry instead
(`ngram_table_from_header`). This is how a BF16 volume written by `tools/convert/ngram_reencode.py`
serves an artifact converted with Q8_0 rows. For Qwen4-35B-A3B's table (160,003,584 rows of 128
values), 256-byte BF16 rows pack 16 to a block: 10,000,224 blocks, 40,960,921,600 bytes with the
header, against 21.8 GB for the Q8_0 rows.
