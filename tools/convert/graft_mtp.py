"""Replace a converted qwen4exp artifact's MTP drafter with an updated source's, in place.

Qwen re-published Qwen4-35B-A3B's MTP weights (2026-12-07), and Unsloth's GGUFs changed only in their NextN
block (``blk.40.*``). Converting the whole GGUF again would stream 25-60 GB and need a second copy of the
artifact on disk; this rewrites only the drafter's objects. The drafter is built by the converter itself
(:func:`tools.convert.qwen4_exp.build_model` with ``drafter_only``, then the ``qwen4_exp_gguf`` recipe), so its
bytes are the ones a fresh conversion of the updated source writes. The artifact's directory (object ids,
offsets, formats, bindings, uses, components) and every non-drafter byte stay as they are, and so does the
artifact id: an expert-state file or n-gram volume of the artifact still applies.

    python -m tools.convert.graft_mtp ARTIFACT.ninfer \\
        --model https://huggingface.co/<repo>/resolve/<new revision>/<quant>/<name>-00001-of-0000N.gguf \\
        --base-model https://huggingface.co/<repo>/resolve/<old revision>/<quant>/<name>-00001-of-0000N.gguf \\
        --backup /path/to/backup-dir

It refuses, writing nothing, when the updated drafter differs in its objects, shapes, formats, layouts,
bindings or uses, when the source's text config differs from the artifact's, when ``--base-model`` is given and
the artifact's drafter is not that source's conversion, or when another process has the artifact open. Before
writing it saves the drafter's current bytes and a manifest to ``--backup``; ``--restore BACKUP`` writes them
back. ``--dry-run`` converts and compares only (an artifact that already holds the update reports so).

Stop every server of the artifact first: the write is in place, so a reader would see a mix of old and new
drafter bytes while it runs (a few seconds). The open-file check is a scan of ``/proc``, and a process can open
the artifact after the scan, so the scan runs again after the write and read-back and fails loudly (exit 2,
the artifact itself written and verified) if anything opened it meanwhile: restart that process. An exclusive
``flock`` on every artifact file, held through the write and read-back, keeps a second graft or restore out;
``ninfer-serve`` does not take that lock, so it does not keep a server out. ``--force`` skips the open-file
checks and is unsafe while anything reads the artifact. An atomic swap would need a second copy of the
artifact (25-60 GB), which is what this tool exists to avoid.

The converted objects are staged in a file (in the backup directory, or the system temporary directory for a
dry run) rather than in memory, so the tool needs about as much free disk as the drafter (0.6-1 GB for
Qwen4-35B-A3B) and little RAM.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator

try:
    import fcntl
except ImportError:  # Windows: no flock
    fcntl = None

from tools.artifact.file_io import IO_CHUNK_BYTES, datasync, discard_cached_pages, pread, pwrite
from tools.artifact.framing import PAYLOAD_ALIGNMENT
from tools.artifact.reader import Artifact
from tools.artifact.schema import ArtifactError, TensorObject
from tools.artifact.tensor_output import TensorOutput
from tools.artifact.writer import _Coverage

from . import qwen4_exp
from .official_recipes import qwen4_exp_gguf
from .recipe import Recipe
from .sources.gguf import GgufModel

MTP = "mtp/"
_NEIGHBOUR_BYTES = 1 << 20
BACKUP_PAYLOAD = "mtp.bin"
BACKUP_MANIFEST = "manifest.json"
_STAGED = "staged-mtp.bin"


class GraftError(ArtifactError):
    """The update cannot be grafted onto this artifact."""


def _objects_of(binding: dict) -> list[str]:
    return [binding["object"]] if "object" in binding else [part["object"] for part in binding["parts"]]


def _renamed(binding: dict, ids: dict[str, str]) -> dict:
    if "object" in binding:
        return {**binding, "object": ids[binding["object"]]}
    return {**binding, "parts": [{**part, "object": ids[part["object"]]} for part in binding["parts"]]}


def _drafter_uses(uses) -> list[str]:
    return sorted(json.dumps(use, sort_keys=True) for use in uses
                  if use["parameter"].startswith(MTP) or use["input"].startswith(MTP))


def _digest(chunks: Iterable[bytes]) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk)
    return digest.hexdigest()


def drafter_objects(directory) -> dict[str, TensorObject]:
    """The artifact's objects that only the drafter binds, in payload order; refuses one shared with another component."""
    ours, theirs = set(), set()
    for name, binding in directory.bindings.items():
        (ours if name.startswith(MTP) else theirs).update(_objects_of(binding))
    if not ours:
        raise GraftError("the artifact has no MTP drafter")
    shared = ours & theirs
    if shared:
        raise GraftError(f"drafter objects also bound outside the drafter: {sorted(shared)[:4]}")
    by_id = {obj.id: obj for obj in directory.objects}
    for object_id in ours:
        if not isinstance(by_id[object_id], TensorObject):
            raise GraftError(f"{object_id}: a drafter object must be a tensor")
    return {object_id: by_id[object_id] for object_id in sorted(ours, key=lambda o: by_id[o].offset)}


@dataclass
class Staged:
    """Drafter objects held in a file, back to back in payload order, with each object's SHA-256."""

    path: Path
    objects: dict[str, TensorObject]
    offsets: dict[str, int]
    digests: dict[str, str]

    def chunks(self, object_id: str) -> Iterator[bytes]:
        begin, end = self.offsets[object_id], self.offsets[object_id] + self.objects[object_id].bytes
        fd = os.open(self.path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        try:
            while begin < end:
                data = pread(fd, min(IO_CHUNK_BYTES, end - begin), begin)
                if not data:
                    raise GraftError(f"{self.path}: truncated at {begin}")
                yield data
                begin += len(data)
        finally:
            os.close(fd)


def _layout(objects: dict[str, TensorObject]) -> tuple[dict[str, int], int]:
    offsets, cursor = {}, 0
    for object_id, obj in objects.items():
        offsets[object_id] = cursor
        cursor += obj.bytes
    return offsets, cursor


class _StagingWriter:
    """A TensorOutput target that writes each object to a staging file, with the writer's coverage checks."""

    def __init__(self, objects: dict[str, TensorObject], path: Path) -> None:
        self.by_id = objects
        self.path = path
        self.offsets, total = _layout(objects)
        self._coverage = {object_id: _Coverage() for object_id in objects}
        self._fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o644)
        os.ftruncate(self._fd, total)

    def write_region(self, object_id: str, offset: int, data) -> None:
        view = memoryview(data).cast("B")
        end = offset + len(view)
        if offset < 0 or end > self.by_id[object_id].bytes:
            raise GraftError(f"{object_id}: output [{offset},{end}) exceeds {self.by_id[object_id].bytes} bytes")
        if not view:
            return
        self._coverage[object_id].add(offset, end, object_id)
        at = self.offsets[object_id] + offset
        while view:
            written = pwrite(self._fd, view[:IO_CHUNK_BYTES], at)
            if written <= 0:
                raise OSError(f"short write to {self.path}")
            view, at = view[written:], at + written

    def write_zeros(self, object_id: str, offset: int, length: int) -> None:
        zero = bytes(min(length, IO_CHUNK_BYTES))
        while length:
            count = min(length, len(zero))
            self.write_region(object_id, offset, memoryview(zero)[:count])
            offset, length = offset + count, length - count

    def finish(self) -> Staged:
        try:
            for object_id, obj in self.by_id.items():
                if self._coverage[object_id].ranges != [(0, obj.bytes)]:
                    raise GraftError(f"{object_id}: the conversion did not write the whole object")
            datasync(self._fd)
            discard_cached_pages(self._fd)
        finally:
            os.close(self._fd)
        staged = Staged(self.path, self.by_id, self.offsets, {})
        staged.digests = {object_id: _digest(staged.chunks(object_id)) for object_id in self.by_id}
        return staged


def convert_drafter(artifact: Artifact, model_path, mtp_path, staging: Path, *, progress=print) -> Staged:
    """Stage the drafter objects a fresh ``qwen4_exp_gguf`` conversion of *model_path* writes, keyed by the
    artifact's object ids.

    Refuses unless the conversion's drafter has exactly the artifact's objects (shape, format, layout), bindings
    and uses, and the source's text config and ``mtp`` component are the artifact's.
    """
    directory = artifact.directory
    text = directory.components.get("text", {}).get("config", {})
    if text.get("model_type") != "qwen4_exp_text":
        raise GraftError(f"{artifact.path} is not a qwen4exp artifact")
    targets = drafter_objects(directory)
    with GgufModel(model_path) as gguf:
        mtp = GgufModel(mtp_path) if mtp_path else None
        try:
            model = qwen4_exp.build_model(gguf, mtp=mtp, drafter_only=True)
            if qwen4_exp.has_ple(model.config):
                volume = text.get("ngram_table", {}).get("volume_id")
                if not isinstance(volume, str):
                    raise GraftError("the artifact's text config has no n-gram volume id")
                qwen4_exp.bind_ngram_volume(model, bytes.fromhex(volume))
            if model.config != text:
                keys = sorted(k for k in set(model.config) | set(text) if model.config.get(k) != text.get(k))
                raise GraftError(f"the source's text config differs from the artifact's: {keys[:6]}")
            if model.components["mtp"] != directory.components.get("mtp"):
                raise GraftError("the source's mtp component differs from the artifact's")
            recipe = Recipe(model)
            qwen4_exp_gguf(model, recipe, {})
            prepared = recipe.prepare(device="cpu", rows_per_chunk=512)
            jobs = [job for job in prepared.weights if all(p.startswith(MTP) for p in job.parameters)]

            # The conversion's object ids are its own; match them to the artifact's through the bindings.
            ours = {n: b for n, b in prepared.bindings.items() if n.startswith(MTP)}
            theirs = {n: b for n, b in directory.bindings.items() if n.startswith(MTP)}
            if set(ours) != set(theirs):
                raise GraftError(f"drafter parameters differ: only in the source {sorted(set(ours) - set(theirs))[:4]}, "
                                 f"only in the artifact {sorted(set(theirs) - set(ours))[:4]}")
            ids: dict[str, str] = {}
            for name in sorted(ours):
                for new, old in zip(_objects_of(ours[name]), _objects_of(theirs[name])):
                    if ids.setdefault(new, old) != old:
                        raise GraftError(f"{name}: the source packs its objects differently")
                if _renamed(ours[name], ids) != theirs[name]:
                    raise GraftError(f"{name}: binding {ours[name]} does not match the artifact's {theirs[name]}")
            if len(set(ids.values())) != len(ids) or sorted(ids[job.spec.id] for job in jobs) != sorted(targets):
                raise GraftError("the source's drafter objects do not map one to one onto the artifact's")
            if _drafter_uses(prepared.uses) != _drafter_uses(directory.uses):
                raise GraftError("the drafter's uses (inputs or activation policies) differ from the artifact's")
            for job in jobs:
                obj = targets[ids[job.spec.id]]
                if (tuple(job.spec.shape), job.spec.format, job.spec.layout) != (obj.shape, obj.format, obj.layout):
                    raise GraftError(
                        f"{', '.join(job.parameters)}: the source gives {job.spec.format} {tuple(job.spec.shape)} "
                        f"{job.spec.layout}, the artifact holds {obj.format} {obj.shape} {obj.layout}"
                    )

            writer = _StagingWriter(targets, staging)
            started = time.monotonic()
            for job in jobs:
                job.prepared.produce(TensorOutput(writer, ids[job.spec.id]))
            staged = writer.finish()
            progress(f"converted {len(jobs)} drafter objects ({sum(o.bytes for o in targets.values()) / 2**20:.1f} MiB) "
                     f"from {model_path} in {time.monotonic() - started:.1f} s")
            return staged
        finally:
            if mtp is not None:
                mtp.close()


def _open_elsewhere(paths: list[Path]) -> list[int]:
    """PIDs of other processes holding one of *paths* open or mapped (Linux /proc; elsewhere, none found)."""
    proc = Path("/proc")
    if not proc.is_dir():
        return []
    wanted = {(path.stat().st_dev, path.stat().st_ino) for path in paths}
    names = {str(path.resolve()) for path in paths}
    found = set()
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            for fd in (entry / "fd").iterdir():
                try:
                    st = os.stat(fd)
                except OSError:
                    continue
                if (st.st_dev, st.st_ino) in wanted:
                    found.add(int(entry.name))
            for line in (entry / "maps").read_text().splitlines():
                fields = line.split(maxsplit=5)
                if len(fields) == 6 and fields[5] in names:
                    found.add(int(entry.name))
        except OSError:
            continue
    return sorted(found)


@contextlib.contextmanager
def _exclusive(paths: list[Path]) -> Iterator[None]:
    """Holds an exclusive ``flock`` on every file of the artifact: a second graft or restore is refused, not
    interleaved. Advisory only (the server does not take it); a no-op where ``fcntl`` is missing."""
    if fcntl is None:
        yield
        return
    fds = []
    try:
        for path in paths:
            fds.append(os.open(path, os.O_RDONLY))
            try:
                fcntl.flock(fds[-1], fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise GraftError(f"{path} is locked by another graft or restore; wait for it to finish") from None
        yield
    finally:
        for fd in fds:
            os.close(fd)  # closing releases the lock


def _framing_digest(artifact: Artifact) -> str:
    """A digest of every file's header and the directory: what a patch must leave untouched."""
    digest = hashlib.sha256()
    for index in range(len(artifact.directory.files)):
        with artifact.file_path(index).open("rb") as stream:
            digest.update(stream.read(artifact.payload_offset if index == 0 else PAYLOAD_ALIGNMENT))
    return digest.hexdigest()


def _neighbours(artifact: Artifact, objects: Iterable[TensorObject]) -> str:
    """A digest of up to 1 MiB of non-drafter bytes before and after each run of drafter objects."""
    runs: list[list[int]] = []
    for obj in sorted(objects, key=lambda o: o.offset):
        if runs and obj.offset <= runs[-1][1]:
            runs[-1][1] = max(runs[-1][1], obj.offset + obj.bytes)
        else:
            runs.append([obj.offset, obj.offset + obj.bytes])
    digest = hashlib.sha256()
    for index, (begin, end) in enumerate(runs):
        floor = runs[index - 1][1] if index else 0
        ceiling = runs[index + 1][0] if index + 1 < len(runs) else artifact.payload_bytes
        before = max(floor, begin - _NEIGHBOUR_BYTES)
        after = min(ceiling, end + _NEIGHBOUR_BYTES)
        digest.update(artifact.read_range(before, begin - before))
        digest.update(artifact.read_range(end, after - end))
    return digest.hexdigest()


def _current(artifact: Artifact, objects: dict[str, TensorObject]) -> dict[str, str]:
    return {object_id: _digest(artifact.iter_object(object_id)) for object_id in objects}


def _write_objects(artifact: Artifact, objects: dict[str, TensorObject],
                   source: Callable[[str], Iterable[bytes]]) -> None:
    fds: dict[int, int] = {}
    try:
        for object_id, obj in objects.items():
            cursor = obj.offset
            for chunk in source(object_id):
                view = memoryview(chunk)
                if cursor + len(view) > obj.offset + obj.bytes:
                    raise GraftError(f"{object_id}: more bytes than the object holds")
                for index, file_offset, count in artifact.segments(cursor, len(view)):
                    if index not in fds:
                        fds[index] = os.open(artifact.file_path(index), os.O_WRONLY | getattr(os, "O_BINARY", 0))
                    piece = view[:count]
                    while piece:
                        written = pwrite(fds[index], piece, file_offset)
                        if written <= 0:
                            raise OSError(f"short write to {artifact.file_path(index)} at {file_offset}")
                        piece, file_offset = piece[written:], file_offset + written
                    view, cursor = view[count:], cursor + count
            if cursor != obj.offset + obj.bytes:
                raise GraftError(f"{object_id}: {cursor - obj.offset} bytes for a {obj.bytes}-byte object")
        for fd in fds.values():
            datasync(fd)
            discard_cached_pages(fd)
    finally:
        for fd in fds.values():
            os.close(fd)


def _patch(artifact: Artifact, objects: dict[str, TensorObject], source: Callable[[str], Iterable[bytes]],
           digests: dict[str, str], *, force: bool, progress, before_write: Callable[[], None] | None = None) -> None:
    """Write *source*'s bytes over *objects*; checks that the framing and the neighbouring bytes did not change
    and that every object reads back with its expected digest. *before_write* (the graft's backup) runs only once
    the lock is held and no other process has the artifact open, so a refused write leaves nothing behind."""
    files = [artifact.file_path(i) for i in range(len(artifact.directory.files))]
    with _exclusive(files):
        holders = _open_elsewhere(files)
        if holders and not force:
            raise GraftError(f"processes {holders} have the artifact open; stop them first (or pass --force)")
        if before_write is not None:
            before_write()
        framing, around = _framing_digest(artifact), _neighbours(artifact, objects.values())
        _write_objects(artifact, objects, source)
        if _framing_digest(artifact) != framing or _neighbours(artifact, objects.values()) != around:
            raise GraftError("bytes outside the drafter objects changed; restore the backup")
        if _current(artifact, objects) != digests:
            raise GraftError("an object reads back differently from what was written; restore the backup")
        # The first scan cannot see a process that opened the artifact after it; this one can (module docstring).
        late = sorted(set(_open_elsewhere(files)) - set(holders))
    progress(f"wrote {len(objects)} objects ({sum(o.bytes for o in objects.values()) / 2**20:.1f} MiB); "
             "read back exactly; directory, headers and neighbouring bytes unchanged")
    if late and not force:
        raise GraftError(f"processes {late} opened the artifact while it was being written and may hold a mix of old "
                         "and new drafter bytes; the artifact itself is written and verified: restart them")


def _save_backup(backup: Path, artifact: Artifact, objects: dict[str, TensorObject], current: dict[str, str],
                 new: Staged, sources: dict) -> None:
    payload, manifest_path = backup / BACKUP_PAYLOAD, backup / BACKUP_MANIFEST
    if payload.exists() or manifest_path.exists():
        raise FileExistsError(f"{backup} already holds a backup")
    offsets, _ = _layout(objects)
    # The payload first, so a manifest exists only beside a complete payload; both read back before any write.
    temporary = payload.with_name(payload.name + ".tmp")
    with temporary.open("xb") as stream:
        for object_id in objects:
            for chunk in artifact.iter_object(object_id):
                stream.write(chunk)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(payload)
    saved = Staged(payload, objects, offsets, {})
    if {object_id: _digest(saved.chunks(object_id)) for object_id in objects} != current:
        raise GraftError(f"{payload}: the saved bytes differ from the artifact's")
    manifest = {
        "artifact": str(artifact.path.resolve()),
        "artifact_id": artifact.artifact_id.hex(),
        "framing_sha256": _framing_digest(artifact),
        "sources": sources,
        "objects": [{"id": object_id, "offset": obj.offset, "bytes": obj.bytes, "backup_offset": offsets[object_id],
                     "sha256": current[object_id], "grafted_sha256": new.digests[object_id]}
                    for object_id, obj in objects.items()],
    }
    temporary = manifest_path.with_name(manifest_path.name + ".tmp")
    with temporary.open("x") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(manifest_path)


def graft(path: Path, model, *, mtp_gguf=None, base_model=None, base_mtp_gguf=None, backup: Path | None,
          dry_run: bool = False, force: bool = False, progress: Callable[[str], None] = print) -> str:
    """Graft the drafter of *model* (and *mtp_gguf*) onto the artifact at *path*.

    Returns ``"grafted"``, ``"unchanged"`` (the artifact already holds it) or ``"dry run"``.
    """
    if backup is None and not dry_run:
        raise ValueError("a backup directory is required to write")
    if backup is not None and not dry_run:
        backup.mkdir(parents=True, exist_ok=True)
        if (backup / BACKUP_PAYLOAD).exists() or (backup / BACKUP_MANIFEST).exists():
            raise FileExistsError(f"{backup} already holds a backup")
    with Artifact(path) as artifact, tempfile.TemporaryDirectory(
        prefix=".graft-mtp-", dir=None if dry_run or backup is None else backup
    ) as work:
        objects = drafter_objects(artifact.directory)
        new = convert_drafter(artifact, model, mtp_gguf, Path(work) / _STAGED, progress=progress)
        current = _current(artifact, objects)
        changed = [object_id for object_id in objects if current[object_id] != new.digests[object_id]]
        if not changed:
            progress("the artifact's drafter already is this source's conversion: nothing to do")
            return "unchanged"
        progress(f"{len(changed)} of {len(objects)} drafter objects differ from the source's conversion")
        if base_model is not None:
            base = convert_drafter(artifact, base_model, base_mtp_gguf, Path(work) / ("base-" + _STAGED),
                                   progress=progress)
            base.path.unlink()
            differs = [object_id for object_id in objects if current[object_id] != base.digests[object_id]]
            if differs:
                raise GraftError(f"the artifact's drafter is not {base_model}'s conversion: {differs[:4]} differ")
            progress("the artifact's drafter is exactly the base source's conversion")
        if dry_run:
            return "dry run"
        def save_backup() -> None:
            _save_backup(backup, artifact, objects, current, new,
                         {"model": str(model), "mtp_gguf": str(mtp_gguf) if mtp_gguf else None,
                          "base_model": str(base_model) if base_model else None})
            progress(f"saved the current drafter to {backup}")

        _patch(artifact, objects, new.chunks, new.digests, force=force, progress=progress, before_write=save_backup)
        return "grafted"


def restore(backup: Path, path: Path | None = None, *, force: bool = False,
            progress: Callable[[str], None] = print) -> str:
    """Write a backup's bytes back over the artifact it was taken from; returns ``"restored"`` or ``"unchanged"``."""
    manifest = json.loads((backup / BACKUP_MANIFEST).read_text())
    with Artifact(path or manifest["artifact"]) as artifact:
        if artifact.artifact_id.hex() != manifest["artifact_id"] or _framing_digest(artifact) != manifest["framing_sha256"]:
            raise GraftError(f"{artifact.path} is not the artifact {backup} was taken from")
        objects = drafter_objects(artifact.directory)
        entries = {entry["id"]: entry for entry in manifest["objects"]}
        if set(entries) != set(objects) or any(
            (entries[i]["offset"], entries[i]["bytes"]) != (objects[i].offset, objects[i].bytes) for i in objects
        ):
            raise GraftError("the backup's objects do not match the artifact's drafter objects")
        saved = Staged(backup / BACKUP_PAYLOAD, objects, {i: entries[i]["backup_offset"] for i in objects}, {})
        saved.digests = {object_id: _digest(saved.chunks(object_id)) for object_id in objects}
        wanted = {object_id: entries[object_id]["sha256"] for object_id in objects}
        if saved.digests != wanted:
            raise GraftError(f"{backup}: the saved bytes do not match the manifest")
        current = _current(artifact, objects)
        if current == wanted:
            progress("the artifact already holds the backup's drafter: nothing to do")
            return "unchanged"
        unknown = [i for i in objects if current[i] not in (entries[i]["sha256"], entries[i]["grafted_sha256"])]
        if unknown and not force:
            raise GraftError(f"objects changed since the graft: {unknown[:4]} (pass --force to restore anyway)")
        _patch(artifact, objects, saved.chunks, wanted, force=force, progress=progress)
        return "restored"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("artifact", type=Path, nargs="?", help="the converted qwen4exp artifact to patch")
    parser.add_argument("--model", help="the updated GGUF (a path or an https URL; the first split file)")
    parser.add_argument("--mtp-gguf", help="the updated drafter's own GGUF, for a model converted with --mtp-gguf")
    parser.add_argument("--base-model", help="the GGUF the artifact was converted from: its drafter must match")
    parser.add_argument("--base-mtp-gguf", help="the base conversion's --mtp-gguf")
    parser.add_argument("--backup", type=Path, help="directory to save the current drafter bytes to (required to write)")
    parser.add_argument("--restore", type=Path, metavar="BACKUP", help="write a backup's bytes back instead")
    parser.add_argument("--dry-run", action="store_true", help="convert and compare only; write nothing")
    parser.add_argument("--force", action="store_true", help="write although another process has the artifact open (unsafe while anything reads it)")
    args = parser.parse_args(argv)
    try:
        if args.restore is not None:
            restore(args.restore, args.artifact, force=args.force)
            return 0
        if args.artifact is None or args.model is None:
            parser.error("give the artifact and --model (or --restore BACKUP)")
        if not args.dry_run and args.backup is None:
            parser.error("--backup is required unless --dry-run")
        graft(args.artifact, args.model, mtp_gguf=args.mtp_gguf, base_model=args.base_model,
              base_mtp_gguf=args.base_mtp_gguf, backup=args.backup, dry_run=args.dry_run, force=args.force)
    except (GraftError, FileExistsError) as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
