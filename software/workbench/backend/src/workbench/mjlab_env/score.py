"""Tests a MicroDuck policy in mjlab and records it; see ``robot_test.py`` for walking policies and
``skill_test.py`` for other skills, both in ``in_engine``.

The workbench runs this file inside mjlab's own Python environment, so it must not import anything
from the workbench:

    score.py --task T --checkpoint FILE --output FILE --motions DIR
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import mjlab.tasks  # noqa: F401
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_apply_yaw, yaw_quat
from mjlab.utils.torch import configure_torch_backends

sys.path.append(str(Path(__file__).resolve().parents[1] / "in_engine"))
from known_skills import SKILLS
from robot_test import NUM_ENVS, measure_all, run_tests, without_weights
from skill_test import ROBOTS, prepare_skill, run_skill, skill_of

# Objects of the skills in ``known_skills.py``, as the page draws them.
THINGS = (
    {"name": "ball", "shape": "ball", "size": [0.035]},
    {"name": "plate", "shape": "box", "size": [0.18, 0.18, 0.02]},
)
# Where a push comes from, as a unit vector in the robot's heading frame.
SIDES = {
    "front": (1.0, 0.0, 0.0),
    "back": (-1.0, 0.0, 0.0),
    "left": (0.0, 1.0, 0.0),
    "right": (0.0, -1.0, 0.0),
}


class TestedRobot:
    def __init__(self, env):
        self.env = env.unwrapped
        self.asset = self.env.scene["robot"]
        self.num_envs, self.step_dt = self.env.num_envs, self.env.step_dt
        self.device = self.env.device
        self.bodies = list(self.asset.body_names)
        self.trunk = self.asset.find_bodies("trunk_base")[0]
        self.terms = list(self.env.reward_manager.active_terms)

    def set_command(self, target: torch.Tensor) -> None:
        """Replace the random commands. The policy and the rewards read the same tensor."""
        term = self.env.command_manager.get_term("twist")
        term._resample_command = lambda _env_ids: None
        term._update_command = lambda: term.vel_command_b.copy_(target)

    def velocity(self) -> torch.Tensor:
        data = self.asset.data
        velocity = quat_apply_inverse(yaw_quat(data.root_link_quat_w), data.root_link_lin_vel_w)
        velocity[:, 2] = data.root_link_ang_vel_w[:, 2]
        return velocity

    def from_side(self, side: str) -> torch.Tensor:
        vector = torch.tensor(SIDES[side], device=self.device).repeat(self.num_envs, 1)
        return quat_apply_yaw(self.asset.data.root_link_quat_w, vector)

    def push(self, forces: torch.Tensor, env_ids: torch.Tensor) -> None:
        self.pushed = env_ids.long()
        self._press(forces)

    def release(self) -> None:
        self._press(torch.zeros(len(self.pushed), 3, device=self.device))

    def _press(self, forces: torch.Tensor) -> None:
        forces = forces.unsqueeze(1)
        self.asset.write_external_wrench_to_sim(
            forces, torch.zeros_like(forces), env_ids=self.pushed, body_ids=self.trunk
        )

    def poses(self) -> torch.Tensor:
        data = self.asset.data
        position = data.body_link_pos_w - self.env.scene.env_origins[:, None]
        return torch.cat((position, data.body_link_quat_w[..., [1, 2, 3, 0]]), dim=-1)

    def rewards(self) -> torch.Tensor:
        manager = self.env.reward_manager
        weights = [manager.get_term_cfg(name).weight for name in self.terms]
        return without_weights(manager._step_reward, weights)

    # For skills.

    def things(self) -> list[dict]:
        return [thing for thing in THINGS if thing["name"] in self.env.scene.entities]

    def thing(self, name: str) -> torch.Tensor:
        data = self.env.scene[name].data
        position = data.root_link_pos_w - self.env.scene.env_origins
        rotation = data.root_link_quat_w[:, [1, 2, 3, 0]]
        return torch.cat((position, rotation), dim=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    for name in ("checkpoint", "output", "motions"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()

    configure_torch_backends()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    skill = skill_of(args.task, SKILLS)
    env_cfg = load_env_cfg(args.task, play=skill is None)
    agent_cfg = load_rl_cfg(args.task)
    env_cfg.seed = agent_cfg.seed
    if skill:
        env_cfg.scene.num_envs = ROBOTS
        prepare_skill(env_cfg, skill, repeat=False)
    else:
        env_cfg.scene.num_envs = NUM_ENVS
        # Curricula count steps, so they would change the weights and commands during the test.
        env_cfg.curriculum = {}
        env_cfg.terminations.pop("time_out", None)
        env_cfg.events.pop("push_robot", None)
        for name in ("head_pose", "body_pose"):
            if term := env_cfg.commands.get(name):
                term.ranges = tuple((0.0, 0.0) for _ in term.ranges)
    measure_all(env_cfg.rewards.values())

    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(args.task) or MjlabOnPolicyRunner
    runner = runner_cls(env, asdict(agent_cfg), device=device)
    runner.load(str(args.checkpoint), load_cfg={"actor": True}, strict=True, map_location=device)
    with torch.inference_mode():
        policy = runner.get_inference_policy(device=device)
        robot = TestedRobot(env)
        if skill:
            result = run_skill(env, policy, robot, args.motions, skill)
        else:
            result = run_tests(env, policy, robot, args.motions)
    env.close()
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result), encoding="utf-8")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
