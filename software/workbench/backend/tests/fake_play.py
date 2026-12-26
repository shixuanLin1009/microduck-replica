"""Stands in for the play programs of both engines, without a simulation.

It serves a page and a websocket the way Viser does, on every interface. For Isaac Lab it also
obeys the messages and writes the files of ``isaac/arena.py``.
"""

import asyncio
import json
import math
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


# A robot that jumps instead of walking.
SKILL = SCORE | {
    "robots_per_test": 256,
    "seconds": 3.0,
    "walks": [],
    "pushes": [],
    "skill": {
        "success_rate": 0.98,
        "metrics": {"flew": 1.0, "landed": 0.98, "standing": 0.98, "height_cm": 3.1},
        "titles": {
            "flew": ["雙腳離地", "%"],
            "landed": ["落地後站穩", "%"],
            "height_cm": ["離地高度", "公分"],
        },
        "things": ["ball"],
        "note": "這是測試用的跳躍。",
    },
}

BODIES = ["trunk_base", "neck", "jaw_soft", "leg", "leg_2", "ankle_left", "ankle_right"]


def write_motions(folder: Path) -> None:
    """A robot that slides along, or tips over when it is pushed hard."""
    folder.mkdir(parents=True)
    tests = [(walk["name"], walk["command"], None) for walk in SCORE["walks"]]
    for push in SCORE["pushes"]:
        side, force = push["side"], push["force"]
        pushed = {"side": side, "force": force, "start": 3.0, "seconds": 0.2}
        tests.append((f"push_{side}_{force:g}", [0.2, 0, 0], pushed))
    for name, command, push in tests:
        fell_at = 4.0 if push and push["force"] == 3 else None
        frames = 99 if fell_at else 200
        poses = []
        for frame in range(frames):
            x, y = (0.8 * command[i] * frame / 25 for i in (0, 1))
            heights = (0.12, 0.18, 0.24, 0.07, 0.07, 0.02, 0.02)
            poses.append([v for z in heights for v in (x, y, z, 0, 0, 0, 1)])
        motion = {
            "test": name,
            "fps": 25.0,
            "command": command,
            "push": push,
            "fell_at": fell_at,
            "bodies": BODIES,
            "poses": poses,
            "velocity": [[0.8 * v for v in command]] * frames,
            "terms": ["track_lin_vel", "air_time", "action_rate_l2"],
            "rewards": [[0.9, 0.2, 0.5]] * frames,
        }
        (folder / f"{name}.json").write_text(json.dumps(motion))


def write_jump(folder: Path) -> None:
    folder.mkdir(parents=True)
    poses, balls = [], []
    for frame in range(75):
        up = 0.4 * math.sin(math.pi * frame / 74)
        heights = (0.12, 0.18, 0.24, 0.07, 0.07, 0.02, 0.02)
        poses.append([v for z in heights for v in (0, 0, z + up, 0, 0, 0, 1)])
        balls.append([0.08 + 0.01 * frame, 0, 0.035, 0, 0, 0, 1])
    for name in ("success", "failure"):
        motion = {
            "test": name,
            "fps": 25.0,
            "command": [0, 0, 0],
            "push": None,
            "fell_at": None,
            "bodies": BODIES,
            "poses": poses,
            "things": [{"name": "ball", "shape": "ball", "size": [0.035]}],
            "thing_poses": balls,
            "velocity": [[0, 0, 0]] * len(poses),
            "terms": ["track_lin_vel"],
            "rewards": [[0.9]] * len(poses),
        }
        (folder / f"{name}.json").write_text(json.dumps(motion))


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
    state = {
        "walks": "-Hop-" not in option("--task"),
        "auto": True,
        "command": [0.3, 0, 0],
        "falls": 0,
        "real_time_factor": 1.0,
    }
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
    if "--motions" in sys.argv:
        await asyncio.sleep(0.5)
        print("path", os.environ.get("PYTHONPATH"), "in", os.getcwd(), flush=True)
        skill = "-Hop-" in option("--task")
        (write_jump if skill else write_motions)(Path(option("--motions")))
        Path(option("--output")).write_text(json.dumps(SKILL if skill else SCORE))
        return
    port = int(os.environ["_VISER_PORT_OVERRIDE"])
    async with serve(echo, "0.0.0.0", port, process_request=page, subprotocols=["viser-v1"]):
        if control := option("--control"):
            await robot(control, option("--status"))
        await asyncio.Event().wait()


asyncio.run(main())
