"""Plays or scores a MicroDuck policy in Isaac Lab.

The workbench runs this file inside Isaac Lab's own Python environment, so it must not import
anything from the workbench. Two modes:

    arena.py play  --task T (--checkpoint FILE | --follow RUN_DIR) --control SOCKET --status FILE
    arena.py score --task T --checkpoint FILE --output FILE --motions DIR

``play`` shows one robot on a Viser page and obeys JSON messages sent to a Unix datagram socket:
walk, auto, push, throw, reset and camera. With ``--follow`` it switches to each new checkpoint of
a run that is still training. ``score`` runs the tests of ``robot_test.py`` without a page, and
writes the result and the recorded motions.

A policy for another skill, such as a jump, gets no walking commands. ``play`` repeats the skill in
its own training environment, and ``score`` runs ``skill_test.py`` instead.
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

# Python looks for modules beside this file, and what both engines share is one folder up.
sys.path.append(str(Path(__file__).resolve().parents[1] / "in_engine"))
from robot_test import NUM_ENVS, measure_all, run_tests, without_weights
from skill_test import FINAL_STEP, ROBOTS, prepare_skill, run_skill, skill_of

CAMERA_OFFSET = (0.46, -0.38, 0.24)
CAMERA_TARGET_HEIGHT = 0.14
# The scene moves down with a trunk above this height [m], so that a flip stays in the picture.
RISES_AT = 0.18
# Everything drawn in the 3D view is below one of these.
SCENE_NODES = ("/model", "/Visuals", "/workbench")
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
# Skills that turn the robot upside down.
TURNS = ("flip", "tumble")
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
    parser.add_argument("--motions", type=Path)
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


def prepare_play(env_cfg, skill: str | None) -> None:
    if skill:
        env_cfg.scene.num_envs = 1
        prepare_skill(env_cfg, skill, repeat=True)
        env_cfg.commands.base_velocity.debug_vis = False
    else:
        prepare(env_cfg, 1)
        set_none(env_cfg.terminations, "fell_over")  # let it lie there for a moment instead
        env_cfg.events.reset_base.params["pose_range"] = {}
        velocity = env_cfg.commands.base_velocity
        velocity.marker_pos_offset = (0.0, 0.0, 0.19)
        for marker in (velocity.goal_vel_visualizer_cfg, velocity.current_vel_visualizer_cfg):
            marker.markers["arrow"].scale = (0.4, 0.12, 0.12)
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
    # ``--viz viser`` has already put the viewer into these settings, so do not replace them.
    (view,) = env_cfg.sim.visualizer_cfgs
    view.eye, view.lookat = CAMERA_OFFSET, (0.0, 0.0, CAMERA_TARGET_HEIGHT)
    # The plots are folded away in the page, but were most of what is sent to the browser.
    view.enable_live_plots = False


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

    def __init__(self, env, walks: bool):
        self.env = env.unwrapped
        self.asset = self.env.scene["robot"]
        self.device = self.env.device
        self.trunk = self.asset.find_bodies("trunk_base")[0]
        if walks:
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
    def __init__(self, env, runner, args, skill: str | None):
        self.env = env
        self.runner = runner
        self.args = args
        self.skill = skill
        self.robot = Robot(env, walks=skill is None)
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
        self.follows = True
        self.checkpoint: Path | None = None
        args.control.unlink(missing_ok=True)
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.socket.bind(str(args.control))
        os.chmod(args.control, 0o600)
        self.socket.setblocking(False)

        visualizer = env.unwrapped.sim.visualizers[0]
        visualizer._pending_camera_pose = None  # it would replace the view set below
        viewer = visualizer._viewer
        viewer.picking_enabled = False  # Isaac Lab does not pass the clicks on to the robot
        target, up = (0.0, 0.0, CAMERA_TARGET_HEIGHT), (0.0, 0.0, 1.0)
        # The first view of every browser that connects.
        viewer._set_camera_request(np.array(CAMERA_OFFSET), np.array(target), np.array(up))
        self.server = viewer.server
        self.server.gui.configure_theme(control_layout="collapsible", show_share_button=False)
        self.scene = [self.server.scene.add_frame(name, show_axes=False) for name in SCENE_NODES]
        # Inside the viewer's frame, so that the browser moves the robot and the ground together.
        end_frame = viewer.end_frame

        def follow_and_end_frame() -> None:
            self._follow()
            end_frame()

        viewer.end_frame = follow_and_end_frame

    def load(self, checkpoint: Path) -> None:
        self.runner.load(str(checkpoint), map_location=self.runner.device)
        self.policy = self.runner.get_inference_policy(device=self.robot.device)
        self.checkpoint = checkpoint
        print(f"Playing {checkpoint}", flush=True)

    # Camera -----------------------------------------------------------------------------------

    def _follow(self) -> None:
        """Slide the scene so that the robot stays at the origin.

        The browser's camera is left alone: moving it from here would be choppy, and would fight
        with the visitor who turns or zooms it.
        """
        if self.follows:
            x, y, z = self.robot.asset.data.root_link_pos_w.torch[0].tolist()
            for node in self.scene:
                node.position = (-x, -y, min(0.0, RISES_AT - z))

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
        if self.skill and message["type"] in ("walk", "auto"):
            return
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
                self.follows = message["follow"]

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
        if self.auto and not self.skill:
            self._auto_walk()
        obs, _, dones, _ = self.env.step(self.policy(obs))
        self.policy.reset(dones)
        if self.push_steps:
            self.push_steps -= 1
            if not self.push_steps:
                self._release()
        # Getting up starts on the ground.
        if self.skill != "standup" and bool(self.robot.fallen()[0]):
            # A robot in the middle of a flip is upside down for a moment, but has not fallen.
            self.falls += self.skill not in TURNS and self.down_for == 0
            self.down_for += self.dt
        else:
            self.down_for = 0.0
        # A tumble takes a while on the ground.
        patience = SECONDS_DOWN_BEFORE_RESET * (2 if self.skill == "tumble" else 1)
        if self.reset_wanted or self.down_for > patience:
            self.falls += self.skill in TURNS and not self.reset_wanted
            if self.push_steps:
                self.push_steps = 0
                self._release()
            obs, _ = self.env.reset()
            self.policy.reset(torch.ones_like(dones))
            self.reset_wanted, self.down_for = False, 0.0
        self.smooth += 0.05 * (self.robot.velocity()[0].cpu() - self.smooth)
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
                        "walks": self.skill is None,
                        "auto": self.auto,
                        "command": [0.0] * 3
                        if self.skill
                        else self.robot.command.target[0].tolist(),
                        "velocity": self.smooth.tolist(),
                        "falls": self.falls,
                        "real_time_factor": steps * self.dt / max(started - since, self.dt),
                    },
                )
                next_status = started + STATUS_INTERVAL_S
                if started - since > 2:
                    steps, since = 0, started
            time.sleep(max(0.0, self.dt - (time.monotonic() - started)))


class TestedRobot(Robot):
    """What ``robot_test`` and ``skill_test`` need, see there."""

    def __init__(self, env, walks: bool):
        super().__init__(env, walks)
        self.num_envs, self.step_dt = self.env.num_envs, self.env.step_dt
        # Isaac Lab renames a body that has the same name as its joint, such as neck_pitch_1.
        joints = set(self.asset.joint_names)
        self.bodies = [
            name if (plain := re.sub(r"_\d+$", "", name)) not in joints else plain
            for name in self.asset.body_names
        ]
        self.terms = list(self.env.reward_manager.active_terms)

    def set_command(self, target: torch.Tensor) -> None:
        self.command.target[:] = target

    def poses(self) -> torch.Tensor:
        poses = self.asset.data.body_link_pose_w.torch.clone()
        poses[..., :3] -= torch.as_tensor(self.env.scene.env_origins, device=self.device)[:, None]
        return poses

    def rewards(self) -> torch.Tensor:
        manager = self.env.reward_manager
        weights = [manager.get_term_cfg(name).weight for name in self.terms]
        return without_weights(manager._step_reward, weights)

    # For skills.

    def air_time(self) -> torch.Tensor:
        feet = self.env.reward_manager.get_term_cfg("hop_landing").params["sensor_cfg"]
        time_up = self.env.scene.sensors[feet.name].data.current_air_time.torch
        return time_up[:, feet.body_ids].min(dim=1).values

    def turned(self) -> torch.Tensor:
        if tumble := getattr(self.env, "_microduck_tumble", None):
            return tumble.best
        return self.env._microduck_flip.best_turned

    def turned_in_air(self) -> torch.Tensor:
        return self.env._microduck_tumble.air

    def thing(self, name: str) -> torch.Tensor | None:
        if name not in self.env.scene.keys():  # noqa: SIM118 (a scene is not a dictionary)
            return None
        data = self.env.scene[name].data
        origins = torch.as_tensor(self.env.scene.env_origins, device=self.device)
        position = data.root_link_pos_w.torch - origins
        parts = (position, data.root_link_quat_w.torch, data.root_link_lin_vel_w.torch)
        return torch.cat(parts, dim=1)


def main() -> None:
    args = parse_args()
    if args.mode == "play":
        # One robot runs in real time on the CPU, also while other programs fill the GPU.
        args.device = "cpu"
    load_external_tasks()  # the MicroDuck tasks; Isaac Lab's own commands do this too
    checkpoint = newest_checkpoint(args.follow) if args.follow else Path(args.checkpoint)
    if checkpoint is None:
        sys.exit(f"No checkpoint in {args.follow} yet")
    skill = skill_of(args.task)
    kind = skill and skill[0]
    env_cfg, agent_cfg = resolve_task_config(args.task, args.agent, play_mode=skill is None)
    if args.mode == "play":
        prepare_play(env_cfg, kind)
    else:
        if skill:
            env_cfg.scene.num_envs = ROBOTS
            prepare_skill(env_cfg, kind, repeat=False)
        else:
            prepare(env_cfg, NUM_ENVS)
        measure_all(vars(env_cfg.rewards).values())
    with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args)
        env_cfg.seed = agent_cfg.seed
        configure_rsl_rl_env_cfg(env_cfg, agent_cfg, inference=True)
        env = create_isaaclab_env(args.task, env_cfg, args, convert_marl_to_single_agent=False)
        cleanup.callback(close_env, env)
        if skill:
            env.unwrapped.common_step_counter = FINAL_STEP  # the end of every curriculum
        env = wrap_rsl_rl_env(env, agent_cfg)
        runner = create_rsl_rl_runner(env, agent_cfg, inference=True)
        if args.mode == "play":
            player = Player(env, runner, args, kind)
            player.load(checkpoint)
            with contextlib.suppress(KeyboardInterrupt):
                player.run()
        else:
            runner.load(str(checkpoint), map_location=agent_cfg.device)
            with torch.inference_mode():
                policy = runner.get_inference_policy(device=env.unwrapped.device)
                robot = TestedRobot(env, walks=skill is None)
                if skill:
                    result = run_skill(env, policy, robot, args.motions, *skill)
                else:
                    result = run_tests(env, policy, robot, args.motions)
            write_json(args.output, result)


if __name__ == "__main__":
    main()
