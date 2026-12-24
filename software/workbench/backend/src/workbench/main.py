"""Command line entry point."""

import argparse
import json
from pathlib import Path

import uvicorn

from .app import create_app
from .config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="defaults to software/workbench/workbench.toml")
    parser.add_argument(
        "--print-openapi", action="store_true", help="print the API description and exit"
    )
    args = parser.parse_args()
    config = load_config(args.config)
    app = create_app(config)
    if args.print_openapi:
        print(json.dumps(app.openapi(), indent=2, ensure_ascii=False))
        return
    uvicorn.run(app, host=config.server.host, port=config.server.port)


if __name__ == "__main__":
    main()
