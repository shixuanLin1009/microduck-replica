"""Command line entry point."""

import argparse
import contextlib
import json
from pathlib import Path

import uvicorn

from .access import listen, tailscale_address
from .app import create_app
from .config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="defaults to software/workbench/workbench.toml")
    parser.add_argument(
        "--print-openapi", action="store_true", help="print the API description and exit"
    )
    parser.add_argument(
        "--tailscale",
        action="store_true",
        help="also open this and the other projects' pages to your Tailscale devices",
    )
    args = parser.parse_args()
    try:
        config = load_config(args.config)
    except ValueError as error:
        parser.error(str(error))
    address = tailscale_address() if args.tailscale else None
    app = create_app(config, tailscale=address)
    if args.print_openapi:
        print(json.dumps(app.openapi(), indent=2, ensure_ascii=False))
        return
    port = config.server.port
    sockets = [listen(host, port) for host in (config.server.host, address) if host]
    for opened in sockets:
        print(f"Open http://{opened.getsockname()[0]}:{port}/", flush=True)
    # Forwarded headers would let a client choose the address that the access check sees.
    with contextlib.suppress(KeyboardInterrupt):
        uvicorn.Server(uvicorn.Config(app, proxy_headers=False)).run(sockets=sockets)


if __name__ == "__main__":
    main()
