"""Stands in for a play program: serves a page the way Viser does, on every interface."""

import asyncio
import os
import sys


async def answer(reader, writer):
    await reader.readline()
    page = f"<h1>fake viewer</h1><p>{' '.join(sys.argv[1:])}</p>".encode()
    head = f"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: {len(page)}\r\n\r\n"
    writer.write(head.encode() + page)
    await writer.drain()
    writer.close()


async def main():
    if "model_0.pt" in " ".join(sys.argv):
        raise SystemExit("cannot load this checkpoint")
    server = await asyncio.start_server(answer, "0.0.0.0", int(os.environ["_VISER_PORT_OVERRIDE"]))
    await server.serve_forever()


asyncio.run(main())
