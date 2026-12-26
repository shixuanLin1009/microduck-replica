"""The menu of the services on this PC. Standard library only, so it depends on none of them.

There is no login. Connections must come from this PC or over Tailscale, and the name in the
address bar must be known, because a foreign web site can point its own name at this PC (DNS
rebinding). The menu only shows links; it cannot start or change anything.
"""

import argparse
import asyncio
import contextlib
import html
import ipaddress
import logging
import shutil
import socket
import subprocess
import threading
import tomllib
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
CHECK_EVERY = 5  # seconds
log = logging.getLogger("portal")

# Every Tailscale device has an address in these ranges and a name below this domain. Tailscale
# drops packets that use such an address but did not arrive through it.
TAILSCALE = (ipaddress.ip_network("100.64.0.0/10"), ipaddress.ip_network("fd7a:115c:a1e0::/48"))
TAILSCALE_DOMAIN = ".ts.net"


@dataclass(frozen=True)
class Service:
    name: str
    port: int
    icon: str = "🔗"
    description: str = ""
    pass_on: bool = False

    def __post_init__(self) -> None:
        for field, kind in self.__annotations__.items():
            if type(getattr(self, field)) is not kind:
                raise ValueError(f"{field} must be of type {kind.__name__}")
        if not 0 < self.port < 65536:
            raise ValueError(f"port {self.port} is not between 1 and 65535")


def load(path: Path) -> list[Service]:
    try:
        services = tomllib.loads(path.read_text(encoding="utf-8")).get("services", [])
        return [Service(**service) for service in services]
    except (OSError, TypeError, ValueError) as error:
        raise ValueError(f"{path.name}: {error}") from None


def services_file() -> Path:
    own = HERE / "services.toml"
    if not own.exists():
        shutil.copy(HERE / "services.example.toml", own)
    return own


def is_tailscale_address(text: str) -> bool:
    try:
        address = ipaddress.ip_address(text)
    except ValueError:
        return False
    return any(address in network for network in TAILSCALE)


def is_trusted_peer(address: str) -> bool:
    """A device on the local network can address this PC's Tailscale IP too, so look at the sender."""
    return is_tailscale_address(address) or ipaddress.ip_address(address).is_loopback


def is_known_host(name: str) -> bool:
    known = name in ("127.0.0.1", "localhost") or name.endswith(TAILSCALE_DOMAIN)
    return known or is_tailscale_address(name)


def is_running(port: int) -> bool:
    with contextlib.suppress(OSError), socket.create_connection(("127.0.0.1", port), timeout=0.5):
        return True
    return False


def render(path: Path, host: str) -> str:
    """The list of services, with links to the address the visitor used."""
    try:
        services = load(path)
    except ValueError as error:
        return f'<p id="services">設定檔有錯誤：{html.escape(str(error))}</p>'
    items = []
    for service in services:
        name, icon, text = map(html.escape, (service.name, service.icon, service.description))
        state = ("on", "執行中") if is_running(service.port) else ("off", "還沒啟動")
        items.append(
            f'<article><div class="icon" aria-hidden="true">{icon}</div>'
            f'<h5><a href="http://{html.escape(host)}:{service.port}/">{name}</a></h5>'
            f"<p><small>{text}</small></p>"
            f'<small class="state {state[0]}">{state[1]}</small></article>'
        )
    return f'<div id="services">{"".join(items)}</div>'


def make_server(address: str, port: int, path: Path) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        timeout = 10

        def do_GET(self) -> None:
            if not is_trusted_peer(self.client_address[0]):
                return self.answer(403, "Only this PC and its Tailscale devices")
            try:
                host = urlsplit(f"//{self.headers.get('Host', '')}").hostname or ""
            except ValueError:
                host = ""
            if not is_known_host(host):
                return self.answer(400, "Unknown host name")
            wanted = urlsplit(self.path).path
            if wanted == "/pico.min.css":
                return self.answer(200, (HERE / "pico.min.css").read_text("utf-8"), "text/css")
            if wanted not in ("/", "/services"):
                # Such as a bookmark from when another service had this address.
                return self.answer(302, "The menu is at /", location="/")
            body = render(path, f"[{host}]" if ":" in host else host)
            if wanted == "/":
                body = (HERE / "page.html").read_text("utf-8").replace("<!--services-->", body)
            self.answer(200, body, "text/html")

        def answer(
            self, status: int, text: str, kind: str = "text/plain", location: str = ""
        ) -> None:
            body = text.encode()
            self.send_response(status)
            if location:
                self.send_header("Location", location)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args) -> None:
            pass  # the open page asks every few seconds

    return ThreadingHTTPServer((address, port), Handler)


async def pass_on(address: str, port: int) -> asyncio.Server:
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

    return await asyncio.start_server(connect, address, port)


async def keep_passing_on(address: str, path: Path) -> None:
    """Follow the file: pass on the ports it lists now, and stop with the others."""
    servers: dict[int, asyncio.Server] = {}
    said: set[str] = set()

    def say_once(message: str) -> None:
        if message not in said:
            said.add(message)
            log.warning(message)

    while True:
        try:
            wanted = {service.port for service in load(path) if service.pass_on}
        except ValueError as error:
            say_once(str(error))
            wanted = set(servers)  # a file that is being edited must not cut connections
        for port in servers.keys() - wanted:
            servers.pop(port).close()
        for port in wanted - servers.keys():
            try:
                servers[port] = await pass_on(address, port)
            except OSError as error:
                say_once(f"Port {port} is not passed on to Tailscale: {error}")
        await asyncio.sleep(CHECK_EVERY)


def tailscale_address() -> str:
    """This PC's Tailscale IPv4 address."""
    try:
        result = subprocess.run(
            ["tailscale", "ip", "-4"], check=True, capture_output=True, text=True, timeout=10
        )
        return str(ipaddress.IPv4Address(result.stdout.split()[0]))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as error:
        raise SystemExit(f"Cannot read this PC's Tailscale address: {error}") from None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--services", type=Path, help="defaults to services.toml beside this file")
    parser.add_argument(
        "--tailscale", action="store_true", help="also open the menu to your Tailscale devices"
    )
    args = parser.parse_args()
    logging.basicConfig(format="%(message)s")
    path = args.services or services_file()
    address = tailscale_address() if args.tailscale else None
    servers = [make_server(host, args.port, path) for host in ("127.0.0.1", address) if host]
    for server in servers:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(f"Open http://{server.server_address[0]}:{args.port}/", flush=True)
    with contextlib.suppress(KeyboardInterrupt):
        if address:
            asyncio.run(keep_passing_on(address, path))
        else:
            threading.Event().wait()


if __name__ == "__main__":
    main()
