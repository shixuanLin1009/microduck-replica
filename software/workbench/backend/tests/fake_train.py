"""Stands in for both training engines: same arguments, folders and files, no GPU.

    python fake_train.py isaaclab --task T --run_name N --max_iterations 5 ...
    python fake_train.py mjlab T --agent.run-name N --agent.max-iterations 5 ...

A run name containing "crash" fails half way; one containing "slow" takes 0.2 s per iteration.
"""

import json
import math
import os
import struct
import sys
import time
from datetime import datetime
from pathlib import Path

from tensorboard.compat.proto.event_pb2 import Event

ENV_YAML = """\
decimation: 4
episode_length_s: 20.0
sim:
  dt: 0.005
  physics:
    class_type: isaaclab_newton.physics.newton_manager:NewtonManager
    solver_cfg:
      class_type: isaaclab_newton.physics.mjwarp_solver:MJWarpSolver
      iterations: 100
      ccd_iterations: 35
scene:
  terrain:
    terrain_type: plane
  robot:
    actuators:
      servos:
        armature: 0.002
        motor:
          kt: 0.6
          resistance: 3.0
          max_pwm: 0.97
        kp_fw: 5.0
        vin_range: !!python/tuple
        - 6.4
        - 8.4
        vin_min: 5.0
        min_delay: 3
        max_delay: 6
rewards:
  track_lin_vel:
    func: microduck_hd1910_isaaclab.rewards:track_lin_vel
    params:
      std: 0.3
      joint_ids: !!python/object/apply:builtins.slice
      - null
      - null
      - null
    weight: 2.0
  air_time:
    func: !!python/name:isaaclab_tasks.contrib.microduck.mdp.air_time ''
    weight: 3.0
  action_rate_l2:
    func: isaaclab_tasks.contrib.microduck.mdp:action_rate_l2
    weight: -0.1
  head_bias:
    func: microduck_hd1910_isaaclab.rewards:head_bias
    weight: 0.5
  gone:
    func: microduck_hd1910_isaaclab.rewards:deleted_function
    weight: 0.0
terminations:
  fell_over:
    func: isaaclab.envs.mdp.terminations:bad_orientation
    params:
      limit_angle: 1.22
    time_out: false
observations:
  policy:
    concatenate_terms: true
    joint_pos:
      func: isaaclab.envs.mdp.observations:joint_pos_rel
      params: {}
      noise:
        operation: add
        n_min: -0.01
        n_max: 0.01
events:
  push_robot:
    func: isaaclab.envs.mdp.events:push_by_setting_velocity
    mode: interval
    interval_range_s: !!python/tuple
    - 3.0
    - 6.0
    params:
      velocity_range:
        x: !!python/tuple
        - -0.3
        - 0.3
  randomize_com:
    func: isaaclab.envs.mdp.events:randomize_rigid_body_com
    mode: reset
    params:
      com_range:
        x: !!python/tuple
        - -0.003
        - 0.003
  no_bodies:
    func: isaaclab.envs.mdp.events:randomize_rigid_body_com
    mode: startup
    params:
      asset_cfg:
        body_names: !!python/tuple []
      com_range: 0.02
curriculum:
  com_range:
    params:
      address: events.randomize_com.params.com_range
      modify_params:
        stages:
        - !!python/tuple
          - 12000
          - x: !!python/tuple
            - -0.01
            - 0.01
  action_rate_weight:
    params:
      address: rewards.action_rate_l2.weight
      modify_params:
        stages:
        - !!python/tuple
          - 12000
          - -0.2
        - !!python/tuple
          - preset:36000,smaller:18000
          - -1.0
"""
AGENT_YAML = "num_steps_per_env: 24\nalgorithm:\n  learning_rate: 0.001\n  gamma: 0.99\n"


def write_scalars(stream, step: int, scalars: dict[str, float]) -> None:
    event = Event(step=step, wall_time=time.time())
    for tag, value in scalars.items():
        event.summary.value.add(tag=tag, simple_value=value)
    payload = event.SerializeToString()
    stream.write(struct.pack("<QI", len(payload), 0) + payload + struct.pack("<I", 0))
    stream.flush()


def main() -> None:
    engine, args = sys.argv[1], sys.argv[2:]

    def option(name: str) -> str:
        return args[args.index(name) + 1]

    if engine == "isaaclab":
        task, name = option("--task"), option("--run_name")
        iterations, experiment = int(option("--max_iterations")), "fake_isaac"
        for arg in args:
            if arg.startswith("agent.experiment_name="):
                experiment = arg.partition("=")[2]
    else:
        task, name = args[0], option("--agent.run-name")
        iterations, experiment = int(option("--agent.max-iterations")), "fake_mjlab"

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run = Path("logs/rsl_rl") / experiment / f"{stamp}_{name}"
    (run / "params").mkdir(parents=True)
    env_yaml = ENV_YAML
    if "env.rewards.air_time.weight=1.5" in args:
        env_yaml = env_yaml.replace("weight: 3.0", "weight: 1.5")
    (run / "params" / "env.yaml").write_text(env_yaml)
    (run / "params" / "agent.yaml").write_text(
        f"max_iterations: {iterations}\nseed: 42\n{AGENT_YAML}"
    )
    if engine == "isaaclab":
        (run / "run.json").write_text(json.dumps({"task": task}))
    print("mass", os.environ.get("MICRODUCK_HD1910_MASS_KG"), flush=True)

    with (run / f"events.out.tfevents.{int(time.time())}.pc.1.0").open("wb") as events:
        for i in range(iterations):
            if "crash" in name and i >= iterations // 2:
                raise RuntimeError("simulated failure")
            reward = 120 * (1 - math.exp(-3 * i / iterations)) + 3 * math.sin(i)
            write_scalars(
                events,
                i,
                {
                    "Training/mean_reward": reward,
                    "Training/mean_episode_length": 8 * reward,
                    "Episode_Reward/track_lin_vel": reward / 90,
                    "Episode_Reward/air_time": reward / 110,
                    "Loss/value": float("nan") if i == 0 else 1 / i,
                },
            )
            print(f"\x1b[1mLearning iteration {i}/{iterations}\x1b[0m\nMean reward: {reward:.2f}")
            sys.stdout.flush()
            if i % 5 == 0 or i == iterations - 1:
                (run / f"model_{i}.pt").write_bytes(b"checkpoint")
            time.sleep(0.2 if "slow" in name else 0)


if __name__ == "__main__":
    main()
