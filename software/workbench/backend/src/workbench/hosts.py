"""Which addresses the workbench may be opened under.

A foreign web site can point its own name at 127.0.0.1 (DNS rebinding) and so reach a program on
this PC through the visitor's browser. Refusing unknown names stops that.
"""

import ipaddress

from starlette.requests import HTTPConnection
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

# Every Tailscale device has an address in these ranges and a name below this domain.
TAILSCALE = (ipaddress.ip_network("100.64.0.0/10"), ipaddress.ip_network("fd7a:115c:a1e0::/48"))
TAILSCALE_DOMAIN = ".ts.net"


def is_tailscale(host: str) -> bool:
    if host.endswith(TAILSCALE_DOMAIN):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return any(address in network for network in TAILSCALE)


class KnownHostsMiddleware:
    """Covers websockets too."""

    def __init__(self, app: ASGIApp, hosts: set[str]):
        self.app = app
        self.hosts = hosts

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] in ("http", "websocket"):
            host = HTTPConnection(scope).url.hostname or ""
            if host not in self.hosts and not is_tailscale(host):
                refusal = PlainTextResponse("Unknown host name", status_code=400)
                await refusal(scope, receive, send)
                return
        await self.app(scope, receive, send)
