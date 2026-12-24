"""Stands in for the play programs of both engines, without a simulation.

It serves a page and a websocket the way Viser does, on every interface. For Isaac Lab it also
obeys the messages and writes the files of ``isaac/arena.py``.
"""

import asyncio
import json
import os
import socket
import sys
from pathlib import Path

from fake_train import AGENT_YAML, ENV_YAML
from websockets.asyncio.server import serve
from websockets.datastructures import Headers
from websockets.http11 import Response

SCORE = {
    "robots_per_test": 16,
    "seconds": 8.0,
    "push_seconds": 0.2,
    "walks": [
        {
            "name": name,
            "command": command,
            "velocity": [0.8 * v for v in command],
            "speed_error": 0.04,
            "turn_error": 0.1,
            "fall_rate": 0.125 if name == "backward" else 0.0,
        }
        for name, command in (
            ("stand", [0, 0, 0]),
            ("forward_slow", [0.15, 0, 0]),
            ("forward_fast", [0.3, 0, 0]),
            ("backward", [-0.2, 0, 0]),
            ("left", [0, 0.2, 0]),
            ("right", [0, -0.2, 0]),
            ("turn_left", [0, 0, 0.8]),
            ("turn_right", [0, 0, -0.8]),
        )
    ],
    "pushes": [
        {"side": side, "force": force, "fall_rate": (force - 1) / 4}
        for force in (1.0, 2.0, 3.0)
        for side in ("front", "back", "left", "right")
    ],
}


def option(name: str) -> str | None:
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else None


def page(connection, request):
    if "Upgrade" in request.headers:
        return None
    body = f"<h1>fake viewer</h1><p>{' '.join(sys.argv[1:])}</p>".encode()
    headers = Headers({"Content-Type": "text/html", "Content-Length": str(len(body))})
    return Response(200, "OK", headers, body)


async def echo(connection):
    async for message in connection:
        await connection.send(message)


def newest(folder: str) -> str:
    return max(Path(folder).glob("model_*.pt"), key=lambda p: int(p.stem[6:])).name


async def robot(control: str, status: str):
    receiver = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    receiver.bind(control)
    receiver.setblocking(False)
    state = {"auto": True, "command": [0.3, 0, 0], "falls": 0, "real_time_factor": 1.0}
    while True:
        try:
            message = json.loads(receiver.recv(4096))
            print(message, flush=True)
            if message["type"] == "walk":
                state["auto"] = False
                state["command"] = [message["forward"], message["left"], message["turn"]]
            elif message["type"] == "auto":
                state["auto"] = True
            elif message["type"] in ("push", "throw"):
                state["falls"] += 1
        except BlockingIOError:
            pass
        followed = option("--follow")
        state["checkpoint"] = newest(followed) if followed else Path(option("--checkpoint")).name
        state["velocity"] = state["command"]
        temporary = Path(status + ".new")
        temporary.write_text(json.dumps(state))
        temporary.replace(status)
        await asyncio.sleep(0.05)


async def main():
    if sys.argv[1].endswith("dump_config.py"):
        folder = Path(option("--output"))
        (folder / "env.yaml").write_text(ENV_YAML)
        (folder / "agent.yaml").write_text(AGENT_YAML)
        with (folder.parent / "dumps").open("a") as counter:
            counter.write("x")
        return
    if (option("--checkpoint") or option("--checkpoint-file") or "").endswith("model_0.pt"):
        raise SystemExit("cannot load this checkpoint")
    if "score" in sys.argv:
        await asyncio.sleep(0.5)
        Path(option("--output")).write_text(json.dumps(SCORE))
        return
    port = int(os.environ["_VISER_PORT_OVERRIDE"])
    async with serve(echo, "0.0.0.0", port, process_request=page, subprotocols=["viser-v1"]):
        if control := option("--control"):
            await robot(control, option("--status"))
        await asyncio.Event().wait()


asyncio.run(main())
