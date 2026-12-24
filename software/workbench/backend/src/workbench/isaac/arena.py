"""Plays or scores a MicroDuck walking policy in Isaac Lab.

The workbench runs this file inside Isaac Lab's own Python environment, so it must not import
anything from the workbench. Two modes:

    arena.py play  --task T (--checkpoint FILE | --follow RUN_DIR) --control SOCKET --status FILE
    arena.py score --task T --checkpoint FILE --output FILE

``play`` shows one robot on a Viser page and obeys JSON messages sent to a Unix datagram socket:
walk, auto, push, throw, reset and camera. With ``--follow`` it switches to each new checkpoint of
a run that is still training. ``score`` runs a fixed test without a page and writes the result.
"""

import argparse
import contextlib
import json
import math
import os
import re
import socket
import sys
import time
from pathlib import Path
from pickle import UnpicklingError

import numpy as np
import warp as wp

# Isaac Lab's own entry points set this before other imports; it halves the kernel build time.
wp.config.enable_backward = False

import isaaclab.sim as sim_utils
import isaaclab_tasks  # noqa: F401
import torch
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.assets import RigidObjectCfg
from isaaclab.cli import load_external_tasks
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.utils.math import quat_apply_inverse, quat_apply_yaw, yaw_quat
from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl as cli_args
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import (
    configure_rsl_rl_env_cfg,
    create_rsl_rl_runner,
    wrap_rsl_rl_env,
)
from isaaclab_rl.entrypoints.common import (
    add_common_play_args,
    close_env,
    create_isaaclab_env,
    set_hydra_args,
)
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

CAMERA_OFFSET = (0.46, -0.38, 0.24)
CAMERA_TARGET_HEIGHT = 0.14
FALLEN_ANGLE = math.radians(70)
SECONDS_DOWN_BEFORE_RESET = 1.5
STATUS_INTERVAL_S = 0.25
CHECKPOINT_POLL_S = 2.0

# name: (radius [m], mass [kg], colour)
BALLS = {
    "light": (0.020, 0.010, (1.0, 0.6, 0.1)),
    "tennis": (0.033, 0.058, (0.75, 0.95, 0.1)),
    "heavy": (0.045, 0.200, (0.75, 0.15, 0.15)),
}
BALLS_PER_KIND = 3
THROW_DISTANCE = 0.7
# Of the trunk only the plate at its back collides, this far behind the body's origin.
TRUNK_CENTRE = (-0.036, 0.0, 0.0)
GRAVITY = 9.81

# Where a push or ball comes from, as a unit vector in the robot's heading frame.
SIDES = {
    "front": (1.0, 0.0, 0.0),
    "back": (-1.0, 0.0, 0.0),
    "left": (0.0, 1.0, 0.0),
    "right": (0.0, -1.0, 0.0),
    "top": (0.0, 0.0, 1.0),
}

# (seconds, forward [m/s], left [m/s], turn [rad/s])
AUTO_WALK = (
    (4.0, 0.3, 0.0, 0.0),
    (3.0, 0.0, 0.0, 0.8),
    (3.0, 0.3, 0.0, 0.0),
    (3.0, 0.0, 0.2, 0.0),
    (3.0, 0.0, -0.2, 0.0),
    (3.0, -0.2, 0.0, 0.0),
    (2.0, 0.0, 0.0, 0.0),
)

SCORE_WALKS = (
    ("stand", (0.0, 0.0, 0.0)),
    ("forward_slow", (0.15, 0.0, 0.0)),
    ("forward_fast", (0.3, 0.0, 0.0)),
    ("backward", (-0.2, 0.0, 0.0)),
    ("left", (0.0, 0.2, 0.0)),
    ("right", (0.0, -0.2, 0.0)),
    ("turn_left", (0.0, 0.0, 0.8)),
    ("turn_right", (0.0, 0.0, -0.8)),
)
SCORE_PUSH_FORCES = (1.0, 2.0, 3.0)
SCORE_PUSH_SIDES = ("front", "back", "left", "right")
SCORE_PUSH_COMMAND = (0.2, 0.0, 0.0)
SCORE_PUSH_START_S = 3.0
SCORE_PUSH_SECONDS = 0.2
SCORE_ROBOTS = 16  # per test
SCORE_SECONDS = 8.0
SCORE_SETTLE_S = 1.0


class ChosenVelocityCommand(UniformVelocityCommand):
    """Commands exactly ``target`` (num_envs, 3) instead of random velocities."""

    target: torch.Tensor | None = None

    def _resample_command(self, env_ids):
        self._update_command()

    def _update_command(self):
        if self.target is not None:
            self.vel_command_b[:] = self.target


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("play", "score"))
    parser.add_argument("--follow", type=Path)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--status", type=Path)
    parser.add_argument("--output", type=Path)
    add_common_play_args(parser, agent_default="rsl_rl_cfg_entry_point", agent_help="agent config")
    cli_args.add_rsl_rl_args(parser)
    add_launcher_args(parser)
    args, hydra_args = setup_preset_cli(parser)
    set_hydra_args(hydra_args)
    return args


def set_none(section, *names: str) -> None:
    for name in names:
        if hasattr(section, name):
            setattr(section, name, None)


def prepare(env_cfg, num_envs: int) -> None:
    env_cfg.scene.num_envs = num_envs
    # Curricula count steps, so they would change the commands and events during a long session.
    set_none(env_cfg.curriculum, *vars(env_cfg.curriculum))
    set_none(env_cfg.terminations, "time_out")
    commands = env_cfg.commands
    commands.base_velocity.class_type = ChosenVelocityCommand
    for name in ("head_pose", "body_pose"):
        if term := getattr(commands, name, None):
            term.ranges = tuple((0.0, 0.0) for _ in term.ranges)


def prepare_play(env_cfg) -> None:
    prepare(env_cfg, 1)
    set_none(env_cfg.terminations, "fell_over")  # let it lie there for a moment instead
    env_cfg.events.reset_base.params["pose_range"] = {}
    # The walking model only collides at the soles, so balls would fly through the body.
    spawn = env_cfg.scene.robot.spawn
    spawn.usd_path = str(spawn.usd_path).replace("microduck_walk", "microduck_allcollisions")
    solver = env_cfg.sim.physics.solver_cfg
    solver.nconmax, solver.njmax = max(solver.nconmax, 200), max(solver.njmax, 1024)
    for i, (kind, (radius, mass, color)) in enumerate(BALLS.items()):
        for j in range(BALLS_PER_KIND):
            ball = RigidObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/ball_{kind}_{j}",
                spawn=sim_utils.SphereCfg(
                    radius=radius,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
                    physics_material=RigidBodyMaterialBaseCfg(static_friction=0.7),
                    rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
                    collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                    mass_props=sim_utils.MassCfg(mass=mass),
                ),
                # A row beside the robot.
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=(0.15 * (i * BALLS_PER_KIND + j) - 0.6, 1.2, radius)
                ),
            )
            setattr(env_cfg.scene, f"ball_{kind}_{j}", ball)
    velocity = env_cfg.commands.base_velocity
    velocity.marker_pos_offset = (0.0, 0.0, 0.19)
    for marker in (velocity.goal_vel_visualizer_cfg, velocity.current_vel_visualizer_cfg):
        marker.markers["arrow"].scale = (0.4, 0.12, 0.12)
    # ``--viz viser`` has already put the viewer into these settings, so do not replace them.
    (view,) = env_cfg.sim.visualizer_cfgs
    view.eye, view.lookat = CAMERA_OFFSET, (0.0, 0.0, CAMERA_TARGET_HEIGHT)


def newest_checkpoint(folder: Path) -> Path | None:
    found = {
        int(match[1]): path
        for path in folder.glob("model_*.pt")
        if (match := re.fullmatch(r"model_(\d+)\.pt", path.name))
    }
    return found[max(found)] if found else None


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data), encoding="utf-8")
    temporary.replace(path)


class Robot:
    """The parts of the robot that both modes read and push."""

    def __init__(self, env):
        self.env = env.unwrapped
        self.asset = self.env.scene["robot"]
        self.device = self.env.device
        self.trunk = self.asset.find_bodies("trunk_base")[0]
        self.command = self.env.command_manager.get_term("base_velocity")
        self.command.target = torch.zeros(self.env.num_envs, 3, device=self.device)

    def velocity(self) -> torch.Tensor:
        """Forward and left speed in the heading frame, and turn rate. Shape (num_envs, 3)."""
        data = self.asset.data
        heading = yaw_quat(data.root_link_quat_w.torch)
        velocity = quat_apply_inverse(heading, data.root_link_lin_vel_w.torch)
        velocity[:, 2] = data.root_link_ang_vel_w.torch[:, 2]
        return velocity

    def fallen(self) -> torch.Tensor:
        return self.asset.data.projected_gravity_b.torch[:, 2] > -math.cos(FALLEN_ANGLE)

    def from_side(self, side: str) -> torch.Tensor:
        """World direction from the robot towards ``side``. Shape (num_envs, 3)."""
        vector = torch.tensor(SIDES[side], device=self.device).repeat(self.env.num_envs, 1)
        return quat_apply_yaw(self.asset.data.root_link_quat_w.torch, vector)

    def push(self, forces: torch.Tensor, env_ids: torch.Tensor) -> None:
        """Hold a world-frame force [N] at the trunk until ``release``. Shape (len(env_ids), 3)."""
        self.asset.permanent_wrench_composer.set_forces_and_torques_index(
            forces=forces.unsqueeze(1), body_ids=self.trunk, env_ids=env_ids, is_global=True
        )

    def release(self) -> None:
        self.asset.permanent_wrench_composer.reset()


class Player:
    def __init__(self, env, runner, args):
        self.env = env
        self.runner = runner
        self.args = args
        self.robot = Robot(env)
        self.dt = env.unwrapped.step_dt
        self.ranges = env.unwrapped.cfg.commands.base_velocity.ranges
        self.auto = True
        self.auto_time = 0.0
        self.push_steps = 0
        self.down_for = 0.0
        self.falls = 0
        self.next_ball = dict.fromkeys(BALLS, 0)
        self.reset_wanted = False
        self.smooth = torch.zeros(3)
        self.camera_follows = True
        self.checkpoint: Path | None = None
        args.control.unlink(missing_ok=True)
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.socket.bind(str(args.control))
        os.chmod(args.control, 0o600)
        self.socket.setblocking(False)

        visualizer = env.unwrapped.sim.visualizers[0]
        visualizer._pending_camera_pose = None  # it would point at the start, not at the robot
        self.server = visualizer._viewer.server
        self.server.gui.configure_theme(control_layout="collapsible", show_share_button=False)
        self.camera_at = self._target()
        self.opened: dict[int, float] = {}  # when each viewer connected

    def load(self, checkpoint: Path) -> None:
        self.runner.load(str(checkpoint), map_location=self.runner.device)
        self.policy = self.runner.get_inference_policy(device=self.robot.device)
        self.checkpoint = checkpoint
        print(f"Playing {checkpoint}", flush=True)

    # Camera -----------------------------------------------------------------------------------

    def _target(self) -> np.ndarray:
        """The point to look at. Its height is fixed, because the body bobs up and down."""
        target = self.robot.asset.data.root_link_pos_w.torch[0].cpu().numpy().astype(float)
        target[2] = CAMERA_TARGET_HEIGHT
        return target

    def _follow(self) -> None:
        """Move each viewer along with the robot, from the direction that viewer chose.

        Only that direction is read back: a browser reports its position late, so adding each
        step to the reported position would leave the robot behind.
        """
        target = self._target()
        moved = np.linalg.norm(target - self.camera_at) > 0.03
        if moved:
            self.camera_at = target
        clients = self.server.get_clients()
        # A new page also reports its own first view for a moment, so insist for a second.
        now = time.monotonic()
        self.opened = {key: self.opened.get(key, now) for key in clients}
        for key, client in clients.items():
            camera = client.camera
            if now - self.opened[key] < 1.0:
                offset = np.array(CAMERA_OFFSET) - (0.0, 0.0, CAMERA_TARGET_HEIGHT)
            elif moved and self.camera_follows:
                offset = camera.position - camera.look_at
            else:
                continue
            camera.position = target + offset
            camera.look_at = target

    # Messages ---------------------------------------------------------------------------------

    def _messages(self):
        while True:
            try:
                yield json.loads(self.socket.recv(4096))
            except BlockingIOError:
                return
            except ValueError as error:
                print(f"Ignored a message: {error}", flush=True)

    def _obey(self, message: dict) -> None:
        match message["type"]:
            case "walk":
                self.auto = False
                ranges = (self.ranges.lin_vel_x, self.ranges.lin_vel_y, self.ranges.ang_vel_z)
                wanted = (message["forward"], message["left"], message["turn"])
                self._walk(
                    *(min(max(v, low), high) for v, (low, high) in zip(wanted, ranges, strict=True))
                )
            case "auto":
                self.auto, self.auto_time = True, 0.0
            case "push":
                force = -message["force"] * self.robot.from_side(message["side"])
                self.robot.push(force, torch.zeros(1, dtype=torch.int32, device=self.robot.device))
                self.push_steps = max(1, round(message["seconds"] / self.dt))
                self._show_push(force[0])
            case "throw":
                self._throw(message["ball"], message["side"], message["speed"])
            case "reset":
                self.reset_wanted = True
            case "camera":
                self.camera_follows = message["follow"]
                if self.camera_follows:
                    self.opened.clear()  # start again from the first view

    def _walk(self, *velocity: float) -> None:
        self.robot.command.target[:] = torch.tensor(velocity, device=self.robot.device)

    def _show_push(self, force: torch.Tensor) -> None:
        """A red line ending at the body, on the side the push comes from."""
        end = self.robot.asset.data.root_link_pos_w.torch[0]
        start = end - (0.1 / force.norm() + 0.03) * force  # long enough to stick out of the body
        points = torch.stack((start, end)).cpu().numpy()[None]
        self.push_line = self.server.scene.add_line_segments(
            "/workbench/push", points=points, colors=(230, 40, 40), line_width=6.0
        )

    def _release(self) -> None:
        self.robot.release()
        self.push_line.remove()

    def _throw(self, kind: str, side: str, speed: float) -> None:
        index = self.next_ball[kind]
        self.next_ball[kind] = (index + 1) % BALLS_PER_KIND
        ball = self.env.unwrapped.scene[f"ball_{kind}_{index}"]
        data = self.robot.asset.data
        centre = torch.tensor([TRUNK_CENTRE], device=self.robot.device)
        target = data.root_link_pos_w.torch + quat_apply_yaw(data.root_link_quat_w.torch, centre)
        start = THROW_DISTANCE * self.robot.from_side(side)
        start[:, 2] += 0.05
        flight = THROW_DISTANCE / speed
        velocity = torch.zeros(1, 6, device=self.robot.device)
        velocity[:, :3] = -start / flight
        velocity[:, 2] += 0.5 * GRAVITY * flight
        pose = torch.zeros(1, 7, device=self.robot.device)
        pose[:, :3] = target + start
        pose[:, 6] = 1.0  # quaternion x, y, z, w
        ball.write_root_pose_to_sim_index(root_pose=pose)
        ball.write_root_velocity_to_sim_index(root_velocity=velocity)

    # Loop -------------------------------------------------------------------------------------

    def _auto_walk(self) -> None:
        time_left = self.auto_time % sum(step[0] for step in AUTO_WALK)
        for seconds, *velocity in AUTO_WALK:
            if time_left < seconds:
                self._walk(*velocity)
                break
            time_left -= seconds
        self.auto_time += self.dt

    def _step(self, obs):
        for message in self._messages():
            self._obey(message)
        if self.auto:
            self._auto_walk()
        obs, _, dones, _ = self.env.step(self.policy(obs))
        self.policy.reset(dones)
        if self.push_steps:
            self.push_steps -= 1
            if not self.push_steps:
                self._release()
        if bool(self.robot.fallen()[0]):
            self.falls += self.down_for == 0
            self.down_for += self.dt
        else:
            self.down_for = 0.0
        if self.reset_wanted or self.down_for > SECONDS_DOWN_BEFORE_RESET:
            if self.push_steps:
                self.push_steps = 0
                self._release()
            obs, _ = self.env.reset()
            self.policy.reset(torch.ones_like(dones))
            self.reset_wanted, self.down_for = False, 0.0
        self.smooth += 0.05 * (self.robot.velocity()[0].cpu() - self.smooth)
        self._follow()
        return obs

    def _new_checkpoint(self) -> None:
        newest = newest_checkpoint(self.args.follow)
        if newest is None or newest == self.checkpoint:
            return
        try:
            self.load(newest)
        except (OSError, RuntimeError, EOFError, UnpicklingError) as error:
            # Training may still be writing it. The next look tries again.
            print(f"Cannot load {newest.name} yet: {error}", flush=True)

    def run(self) -> None:
        obs = self.env.get_observations()
        next_look = next_status = 0.0
        steps, since = 0, time.monotonic()
        while self.env.unwrapped.sim.is_running():
            started = time.monotonic()
            if self.args.follow and started >= next_look:
                self._new_checkpoint()
                next_look = started + CHECKPOINT_POLL_S
            with torch.inference_mode():
                obs = self._step(obs)
            steps += 1
            if started >= next_status:
                write_json(
                    self.args.status,
                    {
                        "checkpoint": self.checkpoint.name,
                        "auto": self.auto,
                        "command": self.robot.command.target[0].tolist(),
                        "velocity": self.smooth.tolist(),
                        "falls": self.falls,
                        "real_time_factor": steps * self.dt / max(started - since, self.dt),
                    },
                )
                next_status = started + STATUS_INTERVAL_S
                if started - since > 2:
                    steps, since = 0, started
            time.sleep(max(0.0, self.dt - (time.monotonic() - started)))


def score(env, policy) -> dict:
    """Run every test at the same time, 16 robots each, and count the first fall of each robot."""
    robot = Robot(env)
    task = env.unwrapped
    pushes = [(side, force) for force in SCORE_PUSH_FORCES for side in SCORE_PUSH_SIDES]
    commands = [command for _, command in SCORE_WALKS] + [SCORE_PUSH_COMMAND] * len(pushes)
    target = torch.tensor(commands, device=task.device).repeat_interleave(SCORE_ROBOTS, dim=0)
    robot.command.target[:] = target
    first_push = len(SCORE_WALKS) * SCORE_ROBOTS
    pushed = torch.arange(first_push, task.num_envs, device=task.device, dtype=torch.int32)

    fell = torch.zeros(task.num_envs, dtype=torch.bool, device=task.device)
    total = torch.zeros(task.num_envs, 3, device=task.device)
    samples = torch.zeros(task.num_envs, 1, device=task.device)
    push_start = round(SCORE_PUSH_START_S / task.step_dt)
    push_end = push_start + round(SCORE_PUSH_SECONDS / task.step_dt)
    obs, _ = env.reset()
    for step in range(round(SCORE_SECONDS / task.step_dt)):
        if step == push_start:
            forces = torch.cat(
                [
                    -force * robot.from_side(side)[first_push + i * SCORE_ROBOTS :][:SCORE_ROBOTS]
                    for i, (side, force) in enumerate(pushes)
                ]
            )
            robot.push(forces, pushed)
        elif step == push_end:
            robot.release()
        obs, _, dones, _ = env.step(policy(obs))
        policy.reset(dones)
        fell |= dones.bool()
        if step * task.step_dt >= SCORE_SETTLE_S:
            standing = (~fell).unsqueeze(1)
            total += robot.velocity() * standing
            samples += standing

    mean = total / samples.clamp(min=1)
    measured = samples.squeeze(1) > 0

    def average(values: torch.Tensor, rows: slice) -> list[float] | None:
        """Mean over the robots that stood long enough to be measured."""
        kept = values[rows][measured[rows]]
        return kept.mean(dim=0).tolist() if len(kept) else None

    speed_error = (mean[:, :2] - target[:, :2]).norm(dim=1, keepdim=True)
    turn_error = (mean[:, 2:] - target[:, 2:]).abs()
    walks = []
    for i, (name, command) in enumerate(SCORE_WALKS):
        rows = slice(i * SCORE_ROBOTS, (i + 1) * SCORE_ROBOTS)
        errors = average(torch.cat((speed_error, turn_error), dim=1), rows)
        walks.append(
            {
                "name": name,
                "command": command,
                "velocity": average(mean, rows),
                "speed_error": errors and errors[0],
                "turn_error": errors and errors[1],
                "fall_rate": fell[rows].float().mean().item(),
            }
        )
    return {
        "robots_per_test": SCORE_ROBOTS,
        "seconds": SCORE_SECONDS,
        "push_seconds": SCORE_PUSH_SECONDS,
        "walks": walks,
        "pushes": [
            {
                "side": side,
                "force": force,
                "fall_rate": fell[first_push + i * SCORE_ROBOTS :][:SCORE_ROBOTS]
                .float()
                .mean()
                .item(),
            }
            for i, (side, force) in enumerate(pushes)
        ],
    }


def main() -> None:
    args = parse_args()
    load_external_tasks()  # the MicroDuck tasks; Isaac Lab's own commands do this too
    checkpoint = newest_checkpoint(args.follow) if args.follow else Path(args.checkpoint)
    if checkpoint is None:
        sys.exit(f"No checkpoint in {args.follow} yet")
    env_cfg, agent_cfg = resolve_task_config(args.task, args.agent, play_mode=True)
    if args.mode == "play":
        prepare_play(env_cfg)
    else:
        tests = len(SCORE_WALKS) + len(SCORE_PUSH_FORCES) * len(SCORE_PUSH_SIDES)
        prepare(env_cfg, tests * SCORE_ROBOTS)
    with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args)
        env_cfg.seed = agent_cfg.seed
        configure_rsl_rl_env_cfg(env_cfg, agent_cfg, inference=True)
        env = create_isaaclab_env(args.task, env_cfg, args, convert_marl_to_single_agent=False)
        cleanup.callback(close_env, env)
        env = wrap_rsl_rl_env(env, agent_cfg)
        runner = create_rsl_rl_runner(env, agent_cfg, inference=True)
        if args.mode == "play":
            player = Player(env, runner, args)
            player.load(checkpoint)
            with contextlib.suppress(KeyboardInterrupt):
                player.run()
        else:
            runner.load(str(checkpoint), map_location=agent_cfg.device)
            with torch.inference_mode():
                result = score(env, runner.get_inference_policy(device=env.unwrapped.device))
            write_json(args.output, result)


if __name__ == "__main__":
    main()
