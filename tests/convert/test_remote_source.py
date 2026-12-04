from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import re
import threading

import pytest

from tools.convert.sources.remote import RemoteError, RemoteFile, _hf_origin, is_url, split_urls

DATA = bytes(range(256)) * 64


class _Handler(BaseHTTPRequestHandler):
    seen_auth: list[str | None] = []
    fail_first = 0
    redirect_to: str | None = None
    bad_range = False

    def log_message(self, *args):
        pass

    def do_GET(self):
        type(self).seen_auth.append(self.headers.get("Authorization"))
        if self.redirect_to and self.path == "/start":
            self.send_response(302)
            self.send_header("Location", self.redirect_to)
            self.end_headers()
            return
        if type(self).fail_first > 0:
            type(self).fail_first -= 1
            self.send_response(503)
            self.end_headers()
            return
        begin, end = map(int, re.match(r"bytes=(\d+)-(\d+)", self.headers["Range"]).groups())
        if type(self).bad_range:
            begin += 1
        body = DATA[begin : end + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {begin}-{end}/{len(DATA)}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def server():
    _Handler.seen_auth, _Handler.fail_first, _Handler.redirect_to, _Handler.bad_range = [], 0, None, False
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()
    httpd.server_close()


def test_reads_exact_ranges_and_size(server):
    remote = RemoteFile(f"{server}/f", parallel=1)
    assert remote.size == len(DATA)
    assert remote.read(10, 100) == DATA[10:110]
    assert remote.read(5, 0) == b""
    with pytest.raises(RemoteError):
        remote.read(len(DATA) - 1, 2)


def test_parallel_parts_reassemble_in_order(server, monkeypatch):
    monkeypatch.setattr("tools.convert.sources.remote._PART_BYTES", 1000)
    remote = RemoteFile(f"{server}/f", parallel=3)
    assert remote.read(7, 9000) == DATA[7:9007]


def test_transient_errors_are_retried(server, monkeypatch):
    monkeypatch.setattr("tools.convert.sources.remote.time.sleep", lambda _: None)
    remote = RemoteFile(f"{server}/f", parallel=1)
    _Handler.fail_first = 3
    assert remote.read(0, 16) == DATA[:16]


def test_gives_up_after_retries(server, monkeypatch):
    monkeypatch.setattr("tools.convert.sources.remote.time.sleep", lambda _: None)
    remote = RemoteFile(f"{server}/f", parallel=1, retries=2)
    _Handler.fail_first = 99
    with pytest.raises(RemoteError, match="failed after 2 retries"):
        remote.read(0, 16)


def test_wrong_content_range_is_rejected(server, monkeypatch):
    monkeypatch.setattr("tools.convert.sources.remote.time.sleep", lambda _: None)
    _Handler.bad_range = True
    with pytest.raises(RemoteError, match="Content-Range"):
        RemoteFile(f"{server}/f", parallel=1, retries=0)


def test_split_urls_expands_shards_and_keeps_query():
    pattern = re.compile(r"^(?P<stem>.+)-(?P<no>\d{5})-of-(?P<count>\d{5})\.gguf$")
    urls = split_urls("https://h/x/m-00001-of-00003.gguf?download=1", pattern)
    assert urls == tuple(f"https://h/x/m-0000{i}-of-00003.gguf?download=1" for i in (1, 2, 3))
    assert split_urls("https://h/x/plain.gguf", pattern) == ("https://h/x/plain.gguf",)
    with pytest.raises(RemoteError, match="first split file"):
        split_urls("https://h/x/m-00002-of-00003.gguf", pattern)


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://huggingface.co/o/r/resolve/main/f.gguf", True),
        ("http://huggingface.co/o/r/resolve/main/f.gguf", False),
        ("https://evil.example/huggingface.co/f.gguf", False),
        ("https://huggingface.co.evil.example/f.gguf", False),
        ("https://user@evil.example/huggingface.co/", False),
        ("https://huggingface.co:8443/o/r/resolve/main/f.gguf", False),
        ("https://huggingface.co:443/o/r/resolve/main/f.gguf", True),
    ],
)
def test_token_only_for_https_huggingface(url, expected):
    assert _hf_origin(url) is expected
    assert is_url(url)


def test_token_not_sent_to_untrusted_host(server, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret")
    RemoteFile(f"{server}/huggingface.co/f", parallel=1)
    assert _Handler.seen_auth == [None]


def test_redirect_to_other_host_drops_credentials(server):
    port = server.rsplit(":", 1)[1]
    remote = RemoteFile(f"{server}/f", parallel=1)
    remote._headers["Authorization"] = "Bearer secret"
    _Handler.seen_auth.clear()
    _Handler.redirect_to = f"http://localhost:{port}/f"
    remote.url = f"{server}/start"
    assert remote.read(0, 4) == DATA[:4]
    assert _Handler.seen_auth == ["Bearer secret", None]


def test_redirect_on_same_host_keeps_credentials(server):
    remote = RemoteFile(f"{server}/f", parallel=1)
    remote._headers["Authorization"] = "Bearer secret"
    _Handler.seen_auth.clear()
    _Handler.redirect_to = f"{server}/f"
    remote.url = f"{server}/start"
    assert remote.read(0, 4) == DATA[:4]
    assert _Handler.seen_auth == ["Bearer secret", "Bearer secret"]


def test_redirect_to_other_port_drops_credentials(server):
    remote = RemoteFile(f"{server}/f", parallel=1)
    remote._headers["Authorization"] = "Bearer secret"
    other = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=other.serve_forever, daemon=True).start()
    try:
        _Handler.seen_auth.clear()
        _Handler.redirect_to = f"http://127.0.0.1:{other.server_port}/f"
        remote.url = f"{server}/start"
        assert remote.read(0, 4) == DATA[:4]
        assert _Handler.seen_auth == ["Bearer secret", None]
    finally:
        other.shutdown()
        other.server_close()
