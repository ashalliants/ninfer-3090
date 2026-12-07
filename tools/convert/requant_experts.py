"""Requantize a converted qwen4exp artifact's routed experts to other GGML K-quants.

Writes a new artifact; the input is not modified. Every object other than the chosen expert
banks is copied byte for byte (dense projections, embedding, head, MTP matrices, the vision
tower, resources), and the bindings, uses and components are kept, so the n-gram volume the base
was converted with still applies. Each chosen bank's records are decoded to FP32 and encoded
again by llama.cpp's own quantizers (``ggml_quantize_chunk`` in ggml-base), optionally weighted
by a llama.cpp importance matrix, exactly as ``llama-quantize`` would encode the same values.

The point is a build whose whole expert bank fits a card the base does not: Qwen4-35B-A3B's Q8_0
experts are 32.7 GiB, its Q5_K gate/up + Q6_K down records 22.0 GiB, so every expert stays in a
32 GB Tesla V100's VRAM beside Q8_0 dense weights, the drafters and a long context. The source is
already quantized (Q8_0), so the result carries Q8_0's rounding as well; Q8_0's error variance is
about 1.5% of Q5_K's, so this costs next to nothing against quantizing the BF16 weights.

    python -m tools.convert.requant_experts BASE.ninfer OUT.ninfer --gate-up q5_k --down q6_k \\
        --imatrix imatrix_unsloth.gguf --ggml-base /path/to/libggml-base.so

``--sample N`` writes nothing: it requantizes N experts of every bank and prints each bank's
error against the source, to judge a mix before spending the disk on it.
"""

from __future__ import annotations

import argparse
import ctypes
import dataclasses
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np

from tools.artifact.codecs.ggml_blocks import decode_blocks, pack_expert_records, unpack_expert_records
from tools.artifact.formats import GGML_BLOCK_FORMATS, GGML_RECORD_FORMATS, GgmlExpertRecordFormat
from tools.artifact.layouts import ggml_expert_record_geometry
from tools.artifact.reader import Artifact
from tools.artifact.schema import ArtifactError, ResourceObject, ResourceSpec, TensorObject, TensorSpec
from tools.artifact.writer import ArtifactWriter

# The K-quants ggml can encode for a record, by their artifact block-format names.
ENCODABLE = ("ggml_q4_k", "ggml_q5_k", "ggml_q6_k", "ggml_q8_0")
_BANK = re.compile(r"^(text|mtp)/layers/(\d+)/moe/experts$")
# Experts encoded per task: bounds the FP32 working set (12 MiB an expert) per thread.
_GROUP = 4


def record_format(gate_up: str, down: str) -> GgmlExpertRecordFormat:
    """The registered record of a (gate/up, down) pair; the engine has kernels only for these."""
    for spec in GGML_RECORD_FORMATS.values():
        if spec.gate_up.name == gate_up and spec.down.name == down:
            return spec
    raise ArtifactError(f"no expert record holds {gate_up} gate/up with a {down} down")


class Ggml:
    """llama.cpp's quantizers, from its ggml-base shared library (CPU code only; no device is used)."""

    def __init__(self, path: str | Path) -> None:
        self.lib = ctypes.CDLL(str(path))
        self.lib.ggml_quantize_chunk.restype = ctypes.c_size_t
        self.lib.ggml_quantize_chunk.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
        ]
        self.lib.ggml_quantize_init.argtypes = [ctypes.c_int]
        self.lib.ggml_quantize_init.restype = None
        for name in ENCODABLE:
            self.lib.ggml_quantize_init(GGML_BLOCK_FORMATS[name].ggml_type)

    def quantize(self, format: str, values: np.ndarray, importance: np.ndarray | None) -> np.ndarray:
        """Encode FP32 rows ``[rows, k]`` as whole blocks, ``[rows, row_bytes]`` uint8."""
        spec = GGML_BLOCK_FORMATS[format]
        rows, k = values.shape
        values = np.ascontiguousarray(values, dtype=np.float32)
        out = np.empty((rows, k // spec.block_elems * spec.block_bytes), dtype=np.uint8)
        weights = None
        if importance is not None:
            importance = np.ascontiguousarray(importance, dtype=np.float32)
            if importance.shape != (k,):
                raise ValueError(f"importance must have {k} values, got {importance.shape}")
            weights = importance.ctypes.data
        # ctypes releases the GIL for the call, so threads encode in parallel.
        written = self.lib.ggml_quantize_chunk(spec.ggml_type, values.ctypes.data, out.ctypes.data,
                                               0, rows, k, weights)
        if written != out.nbytes:
            raise RuntimeError(f"ggml_quantize_chunk wrote {written} bytes, expected {out.nbytes}")
        return out


def default_ggml_base() -> str | None:
    return os.environ.get("NINFER_GGML_BASE_DLL")


@dataclasses.dataclass
class Importance:
    """A llama.cpp importance matrix: per GGUF weight, the mean squared input of each channel, per expert."""

    vectors: dict[str, np.ndarray]  # "blk.N.ffn_gate_exps.weight" -> [experts, k] (NaN rows: expert never seen)

    @classmethod
    def read(cls, path: str | Path) -> "Importance":
        from tools.convert.sources.gguf import GgufFile

        gguf = GgufFile(path)
        sums, counts = {}, {}

        def read(tensor) -> np.ndarray:
            with open(tensor.path, "rb") as handle:
                handle.seek(tensor.offset)
                data = handle.read(tensor.bytes)
            if tensor.type.name != "F32":
                raise ArtifactError(f"{path}: {tensor.name} is {tensor.type.name}, expected F32")
            return np.frombuffer(data, dtype="<f4").reshape(tuple(reversed(tensor.ne)))

        for name, tensor in gguf.tensors.items():
            if name.endswith(".in_sum2"):
                sums[name[: -len(".in_sum2")]] = read(tensor)
            elif name.endswith(".counts"):
                counts[name[: -len(".counts")]] = read(tensor).reshape(-1)
        vectors = {}
        for name, total in sums.items():
            total = total.reshape(-1, total.shape[-1])
            count = counts.get(name, np.ones(1, dtype=np.float32))
            count = np.broadcast_to(count, (total.shape[0],)).astype(np.float32)
            with np.errstate(divide="ignore", invalid="ignore"):
                vectors[name] = np.where(count[:, None] > 0, total / count[:, None], np.nan).astype(np.float32)
        return cls(vectors)

    def expert(self, block: int, part: str, expert: int, k: int) -> np.ndarray | None:
        """The importance of one expert's gate, up or down input channels, or None (unweighted)."""
        names = [f"blk.{block}.ffn_{part}_exps.weight"]
        if part in ("gate", "up"):
            names.append(f"blk.{block}.ffn_gate_up_exps.weight")  # merged: the same input
        for name in names:
            matrix = self.vectors.get(name)
            if matrix is None:
                continue
            if matrix.shape[-1] != k:
                raise ArtifactError(f"imatrix {name} has {matrix.shape[-1]} channels, expected {k}")
            row = matrix[expert] if matrix.shape[0] > 1 else matrix[0]
            return None if not np.all(np.isfinite(row)) else row
        return None


@dataclasses.dataclass(frozen=True)
class Bank:
    object_id: str
    binding: str
    block: int  # the GGUF block index (the MTP drafter is the block after the last text layer)
    shape: tuple[int, int, int]
    source: GgmlExpertRecordFormat
    target: GgmlExpertRecordFormat


def plan_banks(directory, gate_up: str, down: str, mtp: str) -> list[Bank]:
    """The banks to requantize: every text layer's, and the drafter's unless *mtp* is ``keep``."""
    layers = directory.components["text"]["config"]["num_hidden_layers"]
    objects = {obj.id: obj for obj in directory.objects}
    banks = []
    for binding, target in directory.bindings.items():
        match = _BANK.match(binding)
        if not match or "object" not in target:
            continue
        component, layer = match.group(1), int(match.group(2))
        obj = objects[target["object"]]
        source = GGML_RECORD_FORMATS.get(obj.format)
        if source is None:
            raise ArtifactError(f"{binding} is {obj.format}, not a GGML expert record")
        if component == "text":
            wanted = record_format(gate_up, down)
            block = layer
        else:
            if mtp == "keep":
                continue
            wanted = record_format(mtp, mtp)  # the loader takes only one-type drafter records
            block = layers + layer
        if wanted.name == source.name:
            continue
        for part in (source.gate_up.name, source.down.name):
            if part not in GGML_BLOCK_FORMATS:
                raise ArtifactError(f"{binding}: cannot decode {part}")
        banks.append(Bank(obj.id, binding, block, tuple(obj.shape), source, wanted))
    return sorted(banks, key=lambda bank: (bank.binding.startswith("mtp"), bank.block))


@dataclasses.dataclass
class Error:
    """Accumulated squared error and signal of a bank's requantized weights."""

    err: float = 0.0
    ref: float = 0.0
    weighted_err: float = 0.0
    weighted_ref: float = 0.0

    def add(self, before: np.ndarray, after: np.ndarray, importance: np.ndarray | None) -> None:
        diff = (after - before).astype(np.float64)
        self.err += float(np.sum(diff * diff))
        self.ref += float(np.sum(before.astype(np.float64) ** 2))
        if importance is not None:
            self.weighted_err += float(np.sum(diff * diff * importance))
            self.weighted_ref += float(np.sum(before.astype(np.float64) ** 2 * importance))

    def merge(self, other: "Error") -> None:
        self.err += other.err
        self.ref += other.ref
        self.weighted_err += other.weighted_err
        self.weighted_ref += other.weighted_ref

    def summary(self) -> str:
        text = f"relative RMS error {np.sqrt(self.err / max(self.ref, 1e-30)):.4%}"
        if self.weighted_ref:
            text += f", importance-weighted {np.sqrt(self.weighted_err / self.weighted_ref):.4%}"
        return text


def requantize(ggml: Ggml, bank: Bank, records: np.ndarray, first: int, importance: Importance | None,
               weighted: bool = True) -> tuple[np.ndarray, dict[str, Error]]:
    """Requantize whole records ``[count, stride]`` (experts first.., of *bank*); returns the new records.

    *weighted* False encodes without the importance and uses it only to measure the error.
    """
    count = records.shape[0]
    source_shape = (count, bank.shape[1], bank.shape[2])
    parts = unpack_expert_records(records.reshape(-1), bank.source, source_shape)
    formats = (bank.source.gate_up.name, bank.source.gate_up.name, bank.source.down.name)
    targets = (bank.target.gate_up.name, bank.target.gate_up.name, bank.target.down.name)
    errors = {"gate": Error(), "up": Error(), "down": Error()}
    encoded = []
    for (name, error), part, source, target in zip(errors.items(), parts, formats, targets):
        rows, row_bytes = part.shape[1], part.shape[2]
        values = decode_blocks(source, part.reshape(-1)).reshape(count, rows, -1)
        out = []
        for index in range(count):
            weights = None if importance is None else importance.expert(bank.block, name, first + index,
                                                                         values.shape[2])
            block = ggml.quantize(target, values[index], weights if weighted else None)
            again = decode_blocks(target, block.reshape(-1)).reshape(values.shape[1:])
            error.add(values[index], again, None if weights is None else weights[None, :])
            out.append(block)
        encoded.append(np.stack(out))
    return pack_expert_records(bank.target, source_shape, *encoded), errors


def bank_chunks(artifact: Artifact, ggml: Ggml, bank: Bank, importance: Importance | None,
                pool: ThreadPoolExecutor, threads: int, total: dict[str, Error], limit: int | None = None,
                weighted: bool = True) -> Iterator[bytes]:
    """The bank's new payload, in expert order, encoded *pool*-parallel with a bounded window."""
    experts = bank.shape[0] if limit is None else min(limit, bank.shape[0])
    source = ggml_expert_record_geometry(bank.source, bank.shape)
    obj = artifact.object(bank.object_id)
    window = 2 * threads  # bounded read-ahead: a window of encoded groups, not the whole bank

    def task(first: int):
        count = min(_GROUP, experts - first)
        raw = artifact.read_range(obj.offset + first * source.record_stride, count * source.record_stride)
        records = np.frombuffer(raw, dtype=np.uint8).reshape(count, source.record_stride)
        return requantize(ggml, bank, records, first, importance, weighted)

    pending = []
    starts = iter(range(0, experts, _GROUP))
    for first in starts:
        pending.append(pool.submit(task, first))
        if len(pending) >= window:
            break
    while pending:
        records, errors = pending.pop(0).result()
        for name, error in errors.items():
            total[name].merge(error)
        nxt = next(starts, None)
        if nxt is not None:
            pending.append(pool.submit(task, nxt))
        yield records.tobytes()


def _base_spec(obj, formats: dict[str, str]):
    if isinstance(obj, TensorObject):
        return TensorSpec(obj.id, obj.shape, formats.get(obj.id, obj.format), obj.layout)
    if isinstance(obj, ResourceObject):
        return ResourceSpec(obj.id, obj.bytes, obj.encoding)
    raise TypeError(type(obj).__name__)


def requant_experts(base_path: Path, output: Path | None, *, gate_up: str, down: str, mtp: str,
                    ggml_base: str | Path, imatrix: str | Path | None = None, threads: int | None = None,
                    sample: int | None = None, measure_only: bool = False, progress=print) -> None:
    if sample is not None and sample <= 0:
        raise ValueError(f"--sample must be at least 1, got {sample}")
    ggml = Ggml(ggml_base)
    importance = Importance.read(imatrix) if imatrix else None
    if importance is not None:
        progress(f"imatrix: {len(importance.vectors)} weights from {imatrix}")
    threads = threads or max(1, (os.cpu_count() or 2) - 2)
    with Artifact(base_path) as base, ThreadPoolExecutor(threads) as pool:
        directory = base.directory
        if directory.components.get("text", {}).get("config", {}).get("model_type") != "qwen4_exp_text":
            raise ArtifactError(f"{base_path} is not a qwen4exp artifact")
        banks = plan_banks(directory, gate_up, down, mtp)
        if not banks:
            raise ArtifactError("every bank already has the requested records; nothing to do")
        for bank in banks:
            if importance is not None and importance.expert(bank.block, "down", 0, bank.shape[2]) is None:
                progress(f"note: the imatrix has no {bank.binding} (GGUF block {bank.block}); it is encoded unweighted")
        if sample is not None:
            for bank in banks:
                total = {"gate": Error(), "up": Error(), "down": Error()}
                for _ in bank_chunks(base, ggml, bank, importance, pool, threads, total, limit=sample,
                                     weighted=not measure_only):
                    pass
                parts = ", ".join(f"{name} {error.summary()}" for name, error in total.items())
                progress(f"{bank.binding} {bank.source.name} -> {bank.target.name} ({min(sample, bank.shape[0])} experts): {parts}")
            return
        if output is None:
            raise ValueError("an output path is required unless --sample is given")
        formats = {bank.object_id: bank.target.name for bank in banks}
        by_object = {bank.object_id: bank for bank in banks}
        provenance = dict(directory.provenance)
        provenance["requantized_experts"] = list(provenance.get("requantized_experts", [])) + [{
            "base": Path(base_path).name,
            "banks": {bank.binding: f"{bank.source.name} -> {bank.target.name}" for bank in banks},
            "imatrix": Path(str(imatrix)).name if imatrix else None,
            "encoder": "ggml_quantize_chunk",
        }]
        writer = ArtifactWriter(
            output,
            [_base_spec(obj, formats) for obj in directory.objects],
            components=directory.components,
            bindings=directory.bindings,
            uses=directory.uses,
            metadata=directory.metadata,
            provenance=provenance,
        )
        started = time.monotonic()
        with writer:
            for index, obj in enumerate(directory.objects):
                bank = by_object.get(obj.id)
                if bank is None:
                    writer.write_object(obj.id, base.iter_object(obj.id))
                    continue
                total = {"gate": Error(), "up": Error(), "down": Error()}
                writer.write_object(obj.id, bank_chunks(base, ggml, bank, importance, pool, threads, total))
                parts = ", ".join(f"{name} {error.summary()}" for name, error in total.items())
                progress(f"[{time.monotonic() - started:7.1f} s] {bank.binding} -> {bank.target.name}: {parts}")
            writer.finish()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("base", type=Path, help="a converted qwen4exp artifact")
    parser.add_argument("output", type=Path, nargs="?", help="the new artifact (omit with --sample)")
    parser.add_argument("--gate-up", default="q5_k", choices=[n.removeprefix("ggml_") for n in ENCODABLE])
    parser.add_argument("--down", default="q6_k", choices=[n.removeprefix("ggml_") for n in ENCODABLE])
    parser.add_argument("--mtp", default="keep", choices=["keep", *[n.removeprefix("ggml_") for n in ENCODABLE]],
                        help="the MTP drafter's experts: keep them, or one type for gate/up and down")
    parser.add_argument("--imatrix", help="a llama.cpp importance matrix GGUF (llama-imatrix's output)")
    parser.add_argument("--ggml-base", default=default_ggml_base(),
                        help="llama.cpp's ggml-base shared library (default: $NINFER_GGML_BASE_DLL)")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--sample", type=int, help="requantize this many experts a bank, report the error, write nothing")
    parser.add_argument("--measure-only", action="store_true",
                        help="with --sample: encode unweighted, use the imatrix only to weight the reported error")
    args = parser.parse_args(argv)
    if not args.ggml_base:
        parser.error("--ggml-base (or NINFER_GGML_BASE_DLL) must name llama.cpp's ggml-base library")
    requant_experts(args.base, args.output, gate_up="ggml_" + args.gate_up, down="ggml_" + args.down,
                    mtp=args.mtp if args.mtp == "keep" else "ggml_" + args.mtp, ggml_base=args.ggml_base,
                    imatrix=args.imatrix, threads=args.threads, sample=args.sample,
                    measure_only=args.measure_only)
    if args.output and args.sample is None:
        print(f"wrote {args.output}")


if __name__ == "__main__":
    sys.exit(main())
