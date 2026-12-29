"""The streamable-http transport must only answer the names it is bound to.

The transport is opt-in (--transport streamable-http); the default stdio
transport does not listen on a socket and is unaffected by any of this.
"""
import pytest

pytest.importorskip("mcp")
pytest.importorskip("starlette")

from omicverse.mcp.server import (  # noqa: E402
    _is_loopback_host,
    _local_transport_allowlists,
    _LocalHostHeaderGuard,
)


@pytest.mark.parametrize("host,expected", [
    ("127.0.0.1", True), ("localhost", True), ("::1", True), ("[::1]", True),
    ("0.0.0.0", False), ("::", False), ("", False), ("*", False),
    ("192.168.1.5", False), ("example.com", False),
])
def test_loopback_detection(host, expected):
    assert _is_loopback_host(host) is expected


def test_allowlists_cover_the_bound_port_and_nothing_else():
    hosts, origins = _local_transport_allowlists("127.0.0.1", 8765)
    assert "127.0.0.1:8765" in hosts and "localhost:8765" in hosts
    assert "http://127.0.0.1:8765" in origins
    assert not any("example.com" in h for h in hosts)


class _Recorder:
    def __init__(self):
        self.called = False

    async def __call__(self, scope, receive, send):
        self.called = True
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})


def _run(guard, headers):
    import asyncio
    sent = []
    scope = {"type": "http", "method": "POST", "path": "/mcp",
             "headers": [(k.encode(), v.encode()) for k, v in headers.items()]}

    async def send(msg):
        sent.append(msg)

    async def receive():
        return {"type": "http.request", "body": b"{}"}

    asyncio.run(guard(scope, receive, send))
    return sent[0]["status"]


@pytest.mark.parametrize("headers,status", [
    ({"host": "127.0.0.1:8765"}, 200),
    ({"host": "localhost:8765"}, 200),
    ({"host": "127.0.0.1:8765", "origin": "http://localhost:8765"}, 200),
    ({"host": "attacker.example.com"}, 421),
    ({"host": "attacker.example.com:8765"}, 421),
    ({"host": "127.0.0.1:8765", "origin": "https://attacker.example.com"}, 421),
    ({}, 421),
])
def test_guard_accepts_only_bound_names(headers, status):
    hosts, origins = _local_transport_allowlists("127.0.0.1", 8765)
    inner = _Recorder()
    assert _run(_LocalHostHeaderGuard(inner, hosts, origins), headers) == status
    assert inner.called is (status == 200)


def test_non_loopback_bind_is_refused():
    """The local OAuth provider approves clients rather than authenticating
    them, so a bind reachable from elsewhere must not start."""
    from omicverse.mcp.server import RegistryMcpServer
    srv = object.__new__(RegistryMcpServer)
    import asyncio
    with pytest.raises(ValueError, match="loopback"):
        asyncio.run(RegistryMcpServer._run_streamable_http_async(
            srv, host="0.0.0.0", port=8765, path="/mcp"))
