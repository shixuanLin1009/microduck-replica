"""Serves the 3D picture's own web server under /viser/, on the workbench's address.

The picture is only open to this PC. Passing it through here means that another computer needs to
reach just one port, and that the checks on the workbench's requests also cover the picture.
"""

import asyncio
import contextlib
from collections.abc import Callable
from urllib.parse import urlsplit

import httpx
from fastapi import APIRouter, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, WebSocketException

PASSED_ON = ("content-type", "content-encoding", "cache-control", "etag")


def make_router(find_port: Callable[[], int | None]) -> APIRouter:
    router = APIRouter()

    @router.get("/viser/{path:path}", include_in_schema=False)
    async def page(path: str, request: Request) -> Response:
        port = find_port()
        if port is None:
            raise HTTPException(404)
        headers = {
            name: request.headers[name]
            for name in ("accept-encoding", "if-none-match")
            if name in request.headers
        }
        try:
            async with (
                httpx.AsyncClient(trust_env=False) as client,
                client.stream("GET", f"http://127.0.0.1:{port}/{path}", headers=headers) as answer,
            ):
                body = b"".join([chunk async for chunk in answer.aiter_raw()])
        except httpx.HTTPError:
            raise HTTPException(502, "3D 畫面沒有回應") from None
        kept = {name: answer.headers[name] for name in PASSED_ON if name in answer.headers}
        return Response(body, answer.status_code, kept)

    @router.websocket("/viser/")
    @router.websocket("/viser")
    async def stream(browser: WebSocket) -> None:
        origin = browser.headers.get("origin")
        port = find_port()
        # Browsers let any web site open a websocket, so the origin has to be checked here.
        if port is None or (origin and urlsplit(origin).netloc != browser.headers.get("host")):
            await browser.close(1008)
            return
        try:
            async with connect(
                f"ws://127.0.0.1:{port}/",
                subprotocols=browser.scope["subprotocols"] or None,
                compression=None,
                max_size=None,
                proxy=None,
            ) as viewer:
                await browser.accept(viewer.subprotocol)
                await _relay(browser, viewer)
        except (OSError, WebSocketException):
            pass  # the view was closed
        with contextlib.suppress(RuntimeError, WebSocketDisconnect):  # already closed
            await browser.close()

    return router


async def _relay(browser: WebSocket, viewer) -> None:
    async def from_browser() -> None:
        with contextlib.suppress(WebSocketDisconnect, ConnectionClosed):
            while True:
                message = await browser.receive()
                if message["type"] == "websocket.disconnect":
                    return
                data = message.get("bytes")
                await viewer.send(message["text"] if data is None else data)

    async def from_viewer() -> None:
        with contextlib.suppress(WebSocketDisconnect, ConnectionClosed, RuntimeError):
            async for data in viewer:
                if isinstance(data, str):
                    await browser.send_text(data)
                else:
                    await browser.send_bytes(data)

    tasks = [asyncio.create_task(from_browser()), asyncio.create_task(from_viewer())]
    await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
