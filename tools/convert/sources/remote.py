"""Read a GGUF over HTTP(S) with range requests, so a model converts without first being downloaded.

A Hugging Face ``resolve`` URL (``https://huggingface.co/<repo>/resolve/<rev>/<file>``) serves byte ranges,
and the converter only ever reads bounded ranges (``GgufModel.iter_range``), so a remote shard is read the
same way as a local one: the header once, then each tensor's bytes as the converter needs them. Nothing is
written to disk. That halves the space a conversion needs: the GGUF never lands next to the artifact.

Transient failures (connection resets, 5xx, short bodies) are retried with backoff; a range that still
fails after the retries raises, and the conversion stops rather than writing a damaged artifact.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

_USER_AGENT = "ninfer-convert/1 (range reader)"
_CONTENT_RANGE = re.compile(r"^bytes (\d+)-(\d+)/(\d+)$")
_BODY_CHUNK = 4 * 1024 * 1024
# A large read is split into parts fetched at once (helps on links faster than one stream; this box tops out ~60 MB/s).
_PART_BYTES = 8 * 1024 * 1024
_PARALLEL = 4


def is_url(path: object) -> bool:
    return isinstance(path, str) and path.startswith(("https://", "http://"))


class RemoteError(OSError):
    """A remote range could not be read."""


def _hf_origin(url: str) -> bool:
    """True for an https URL on huggingface.co itself (the only place ``HF_TOKEN`` may be sent)."""
    parts = urllib.parse.urlsplit(url)
    return parts.scheme == "https" and parts.hostname == "huggingface.co"


def _origin(url: str) -> tuple[str, str | None, int | None]:
    parts = urllib.parse.urlsplit(url)
    default = {"http": 80, "https": 443}.get(parts.scheme)
    return parts.scheme, parts.hostname, parts.port or default


class _DropCredentialsOffOrigin(urllib.request.HTTPRedirectHandler):
    """Follow redirects, but never carry the bearer token to a different origin (Hugging Face's CDN needs none)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and _origin(newurl) != _origin(req.full_url):
            new.headers.pop("Authorization", None)
            new.unredirected_hdrs.pop("Authorization", None)
        return new


_OPENER = urllib.request.build_opener(_DropCredentialsOffOrigin)


class RemoteFile:
    """A read-only file served over HTTP(S) that honours ``Range`` requests."""

    def __init__(self, url: str, *, retries: int = 8, timeout: float = 120.0, parallel: int = _PARALLEL) -> None:
        self.url = url
        self._pool = ThreadPoolExecutor(parallel) if parallel > 1 else None
        self.retries = retries
        self.timeout = timeout
        self.bytes_read = 0
        headers = {"User-Agent": _USER_AGENT}
        token = os.environ.get("HF_TOKEN")
        if token and _hf_origin(url):
            headers["Authorization"] = f"Bearer {token}"
        self._headers = headers
        _, total = self._get(0, 1, want_total=True)
        self.size = total

    def read(self, offset: int, count: int) -> bytes:
        """Exactly bytes ``[offset, offset + count)``."""
        if count <= 0:
            return b""
        if offset < 0 or offset + count > self.size:
            raise RemoteError(f"{self.url}: range [{offset},{offset + count}) outside {self.size} bytes")
        if self._pool is None or count <= _PART_BYTES:
            return self._get(offset, count)[0]
        parts = [(begin, min(_PART_BYTES, offset + count - begin)) for begin in range(offset, offset + count, _PART_BYTES)]
        return b"".join(data for data, _ in self._pool.map(lambda part: self._get(*part), parts))

    def _get(self, offset: int, count: int, *, want_total: bool = False) -> tuple[bytes, int]:
        delay = 1.0
        for attempt in range(self.retries + 1):
            try:
                return self._get_once(offset, count)
            except (urllib.error.URLError, OSError, RemoteError) as error:
                if isinstance(error, urllib.error.HTTPError) and error.code in (401, 403, 404):
                    raise RemoteError(f"{self.url}: HTTP {error.code}") from error
                if attempt == self.retries:
                    raise RemoteError(
                        f"{self.url}: bytes [{offset},{offset + count}) failed after {self.retries} retries: {error}"
                    ) from error
                time.sleep(delay)
                delay = min(delay * 2, 30.0)
        raise AssertionError("unreachable")

    def _get_once(self, offset: int, count: int) -> tuple[bytes, int]:
        end = offset + count - 1
        request = urllib.request.Request(self.url, headers={**self._headers, "Range": f"bytes={offset}-{end}"})
        with _OPENER.open(request, timeout=self.timeout) as response:
            if response.status != 206:
                raise RemoteError(f"{self.url}: expected 206 Partial Content, got {response.status}")
            match = _CONTENT_RANGE.match(response.headers.get("Content-Range", ""))
            if match is None or int(match[1]) != offset or int(match[2]) != end:
                raise RemoteError(f"{self.url}: unexpected Content-Range {response.headers.get('Content-Range')!r}")
            total = int(match[3])
            chunks, remaining = [], count
            while remaining:
                chunk = response.read(min(remaining, _BODY_CHUNK))
                if not chunk:
                    raise RemoteError(f"{self.url}: body ended {remaining} bytes short")
                chunks.append(chunk)
                remaining -= len(chunk)
        self.bytes_read += count
        return b"".join(chunks), total


def split_urls(url: str, pattern: re.Pattern[str]) -> tuple[str, ...]:
    """All shard URLs of a split GGUF named ``<stem>-0000N-of-0000M.gguf``, or just *url*."""
    base, _, name = url.rpartition("/")
    query = ""
    if "?" in name:
        name, _, query = name.partition("?")
        query = "?" + query
    match = pattern.match(name)
    if match is None:
        return (url,)
    count = int(match["count"])
    if int(match["no"]) != 1 or count < 1:
        raise RemoteError(f"{url}: name the first split file (-00001-of-{count:05d})")
    return tuple(
        f"{base}/{match['stem']}-{index:05d}-of-{count:05d}.gguf{query}" for index in range(1, count + 1)
    )
