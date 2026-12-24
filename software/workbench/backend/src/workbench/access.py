"""Who may reach the workbench: this PC, and your Tailscale devices when that is switched on.

There is no login, so three things are checked. Connections must come from this PC or over
Tailscale. The name in the address bar must be known, because a foreign web site can point its own
name at 127.0.0.1 (DNS rebinding) and reach this PC through the visitor's browser. The third check,
that a request does not come from another web site's page, is in ``app.py``.
"""

import asyncio
import contextlib
import ipaddress
import logging
import socket
import subprocess
from collections.abc import AsyncIterator

from starlette.requests import HTTPConnection
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

log = logging.getLogger("uvicorn.error")

# Every Tailscale device has an address in these ranges and a name below this domain. Tailscale
# drops packets that use such an address but did not arrive through it.
TAILSCALE = (ipaddress.ip_network("100.64.0.0/10"), ipaddress.ip_network("fd7a:115c:a1e0::/48"))
TAILSCALE_DOMAIN = ".ts.net"


def tailscale_address() -> str:
    """This PC's Tailscale IPv4 address."""
    try:
        result = subprocess.run(
            ["tailscale", "ip", "-4"], check=True, capture_output=True, text=True, timeout=10
        )
        return str(ipaddress.IPv4Address(result.stdout.split()[0]))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as error:
        raise SystemExit(f"Cannot read this PC's Tailscale address: {error}") from None


def _is_tailscale_address(text: str) -> bool:
    try:
        address = ipaddress.ip_address(text)
    except ValueError:
        return False
    return any(address in network for network in TAILSCALE)


def is_trusted_peer(address: str) -> bool:
    """A device on the local network can address this PC's Tailscale IP too, so look at the sender."""
    return _is_tailscale_address(address) or ipaddress.ip_address(address).is_loopback


class AccessMiddleware:
    """Covers websockets too."""

    def __init__(self, app: ASGIApp, hosts: set[str]):
        self.app = app
        self.hosts = hosts

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        refusal = self._refusal(HTTPConnection(scope)) if scope["type"] != "lifespan" else None
        await (refusal or self.app)(scope, receive, send)

    def _refusal(self, connection: HTTPConnection) -> PlainTextResponse | None:
        if not is_trusted_peer(connection.client.host):
            return PlainTextResponse("Only this PC and its Tailscale devices", 403)
        host = connection.url.hostname or ""
        known = host in self.hosts or host.endswith(TAILSCALE_DOMAIN)
        if known or _is_tailscale_address(host):
            return None
        return PlainTextResponse("Unknown host name", 400)


def listen(address: str, port: int) -> socket.socket:
    return socket.create_server((address, port), backlog=2048)


@contextlib.asynccontextmanager
async def forward(address: str, port: int) -> AsyncIterator[None]:
    """Pass connections to ``address`` on to the program at the same port of 127.0.0.1."""

    async def copy(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        with contextlib.suppress(OSError):
            while data := await reader.read(65536):
                writer.write(data)
                await writer.drain()
            writer.write_eof()

    async def connect(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        with contextlib.suppress(OSError), contextlib.closing(writer):
            if not is_trusted_peer(writer.get_extra_info("peername")[0]):
                return
            inner_reader, inner_writer = await asyncio.open_connection("127.0.0.1", port)
            with contextlib.closing(inner_writer):
                await asyncio.gather(copy(reader, inner_writer), copy(inner_reader, writer))

    try:
        server = await asyncio.start_server(connect, address, port)
    except OSError as error:
        log.warning("Port %s is not passed on to Tailscale: %s", port, error)
        yield
        return
    try:
        yield
    finally:
        server.close()
