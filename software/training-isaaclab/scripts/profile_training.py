#!/usr/bin/env python3
"""Where the time of a training goes, measured on the real task, policy and PPO.

    uv run --no-sync python .../scripts/profile_training.py                     # speed of whole iterations
    uv run --no-sync python .../scripts/profile_training.py --phases            # and time of each part of a step
    uv run --no-sync python .../scripts/profile_training.py --kernels           # and GPU time of each physics kernel
    uv run --no-sync python .../scripts/profile_training.py --original          # without this package's speedups

Run it from the Isaac Lab folder, with nothing else on the GPU. Give ``--checkpoint model_N.pt``: a
robot that can walk falls less and touches the ground differently from an untrained one. Every
curriculum is at its last stage. ``--phases`` waits for the GPU after each part, so its parts add
up to more than the undisturbed step that is printed first.
"""

import argparse
import contextlib
import json
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import warp as wp

wp.config.enable_backward = False  # as in Isaac Lab's own training

import gymnasium as gym
import torch
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.cli import load_external_tasks
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import (
    configure_rsl_rl_env_cfg,
    create_rsl_rl_runner,
    wrap_rsl_rl_env,
)
from isaaclab_rl.entrypoints.common import close_env, scoped_torch_backend_flags
from isaaclab_tasks.utils import resolve_task_config

from microduck_hd1910_isaaclab import inverse_weights


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="Replica-Velocity-Flat-MicroDuck-HD1910FT")
    parser.add_argument("--agent", default="rsl_rl_cfg_entry_point")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--num_envs", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--phases", action="store_true")
    parser.add_argument("--kernels", action="store_true")
    parser.add_argument("--original", action="store_true")
    parser.add_argument("--json", type=Path)
    add_launcher_args(parser)
    args, overrides = parser.parse_known_args()
    sys.argv = [sys.argv[0], *overrides]  # Hydra reads the rest, such as env.sim.physics.solver_cfg.tolerance=1e-5
    return args


def measure_iterations(runner, count: int) -> dict[str, float]:
    """Medians of RSL-RL's own timers, which are the ones in a training's log."""
    seen = []
    runner.logger.log = lambda **values: seen.append((values["collect_time"], values["learn_time"]))
    runner.learn(num_learning_iterations=count + 10, init_at_random_ep_len=True)
    torch.cuda.synchronize()
    collect, learn = (statistics.median(column) for column in zip(*seen[10:], strict=True))
    steps = runner.env.num_envs * runner.cfg["num_steps_per_env"]
    return {
        "collect_ms": 1e3 * collect,
        "learn_ms": 1e3 * learn,
        "env_step_ms": 1e3 * collect / runner.cfg["num_steps_per_env"],
        "steps_per_s": steps / (collect + learn),
    }


@contextlib.contextmanager
def timed(targets: dict[str, tuple[object, str]], totals: dict[str, list[float]]):
    """Time each named method until the GPU has finished it."""

    def wrap(name, function):
        def call(*args, **kwargs):
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = function(*args, **kwargs)
            torch.cuda.synchronize()
            totals[name].append(time.perf_counter() - start)
            return result

        if hasattr(function, "reset"):  # a term with a state is an object, which its manager resets
            call.reset = function.reset
        return call

    before = [(owner, attribute, getattr(owner, attribute)) for owner, attribute in targets.values()]
    for name, (owner, attribute) in targets.items():
        setattr(owner, attribute, wrap(name, getattr(owner, attribute)))
    try:
        yield
    finally:
        for owner, attribute, function in before:
            setattr(owner, attribute, function)


def rollout(runner, steps: int, each=lambda: None) -> None:
    obs = runner.env.get_observations()
    for _ in range(steps):
        obs, rewards, dones, extras = runner.env.step(runner.alg.act(obs))
        if runner.alg.storage.step >= runner.cfg["num_steps_per_env"]:
            runner.alg.storage.clear()
        runner.alg.process_env_step(obs, rewards, dones, extras)
        each()


def measure_phases(runner, steps: int = 240) -> dict[str, dict[str, float]]:
    env, totals = runner.env.unwrapped, defaultdict(list)
    backend = env.sim.backend_manager.backend
    targets = {
        "env step": (env, "step"),
        "1 process action": (env.action_manager, "process_action"),
        "2 sim.step (physics)": (env.sim, "step"),
        "2a of it: forward": (backend, "forward"),
        "2b of it: model changes": (backend.solver, "notify_model_changed"),
        "3 scene update": (env.scene, "update"),
        "4 terminations": (env.termination_manager, "compute"),
        "5 rewards": (env.reward_manager, "compute"),
        "6 reset": (env, "_reset_idx"),
        "6a of it: scene": (env.scene, "reset"),
        "6b of it: events": (env.event_manager, "apply"),
        "6c of it: curriculum": (env.curriculum_manager, "compute"),
        "7 sim.forward after reset": (env.sim, "forward"),
        "8 commands": (env.command_manager, "compute"),
        "9 observations": (env.observation_manager, "compute"),
        "PPO act": (runner.alg, "act"),
        "PPO store": (runner.alg, "process_env_step"),
    }
    with torch.inference_mode(), timed(targets, totals):
        rollout(runner, steps)
    terms = defaultdict(list)
    configs = {f"reward {n}": (env.reward_manager.get_term_cfg(n), "func") for n in env.reward_manager.active_terms}
    for group, names in env.observation_manager.active_terms.items():
        for name, cfg in zip(names, env.observation_manager._group_obs_term_cfgs[group], strict=True):
            configs[f"observation {group}.{name}"] = (cfg, "func")
    for name in env.event_manager.active_terms.get("reset", ()):
        configs[f"reset event {name}"] = (env.event_manager.get_term_cfg(name), "func")
    with torch.inference_mode(), timed(configs, terms):
        rollout(runner, steps // 4)
    return {
        name: {"ms_per_step": 1e3 * sum(v) / count, "calls_per_step": len(v) / count}
        for group, count in ((totals, steps), (terms, steps // 4))
        for name, v in group.items()
    }


def measure_solver(runner, steps: int = 48) -> dict[str, float]:
    """Newton iterations of the contact solver: the GPU goes on until the slowest robot has finished."""
    data = runner.env.unwrapped.sim.backend_manager.backend.solver.mjw_data
    seen = []
    with torch.inference_mode():
        rollout(runner, steps, lambda: seen.append(wp.to_torch(data.solver_niter).float().clone()))
    iterations = torch.stack(seen)
    return {
        "mean": iterations.mean().item(),
        "p99": iterations.flatten()[::7].quantile(0.99).item(),
        "slowest_robot_mean": iterations.max(1).values.mean().item(),
        "slowest_robot_max": iterations.max().item(),
    }


def measure_kernels(runner, steps: int = 12) -> list[dict]:
    """GPU time per kernel with the graphs switched off, since Warp can't look into a graph."""
    backend = runner.env.unwrapped.sim.backend_manager.backend
    backend.capture, backend.graphs = None, {}
    inverse_weights.use_graph = False
    with torch.inference_mode():
        rollout(runner, 2)
        wp.timing_begin(cuda_filter=wp.TIMING_KERNEL)
        rollout(runner, steps)
        results = wp.timing_end()
    totals = defaultdict(lambda: [0.0, 0])
    for result in results:
        entry = totals[result.name.split("_cuda_")[0]]
        entry[0] += result.elapsed
        entry[1] += 1
    rows = [{"kernel": k, "ms_per_step": ms / steps, "launches_per_step": n / steps} for k, (ms, n) in totals.items()]
    return sorted(rows, key=lambda row: -row["ms_per_step"])


@contextlib.contextmanager
def gpu_load(out: dict):
    """What nvidia-smi sees meanwhile."""
    fields = "utilization.gpu,clocks.sm,power.draw,power.limit,memory.used"
    command = ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits", "-lms", "500"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
        try:
            yield
        finally:
            process.terminate()
            rows = [[float(x) for x in line.split(",")] for line in process.stdout.read().splitlines() if line.strip()]
            out |= {n: statistics.median(c) for n, c in zip(fields.split(","), zip(*rows, strict=True), strict=True)}


def main() -> None:
    args = parse_args()
    load_external_tasks()
    env_cfg, agent_cfg = resolve_task_config(args.task, args.agent)
    env_cfg.scene.num_envs = args.num_envs
    result = {"task": args.task, "envs": args.num_envs, "original": args.original, "overrides": sys.argv[1:]}
    if args.original:
        inverse_weights.mujoco_warp.set_const_0 = inverse_weights.original_set_const_0
    else:
        result["fast_inverse_weights"] = inverse_weights.install()
    # The same settings as `isaaclab train`; without TF32 the learning phase takes a third longer.
    flags = scoped_torch_backend_flags(
        cuda_matmul_allow_tf32=True, cudnn_allow_tf32=True, cudnn_deterministic=False, cudnn_benchmark=True
    )
    with flags, launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
        configure_rsl_rl_env_cfg(env_cfg, agent_cfg)
        env = gym.make(args.task, cfg=env_cfg)
        cleanup.callback(close_env, env)
        env.unwrapped.common_step_counter = 10**7
        runner = create_rsl_rl_runner(wrap_rsl_rl_env(env, agent_cfg), agent_cfg)
        if args.checkpoint:
            runner.load(str(args.checkpoint), map_location=agent_cfg.device)
        load: dict[str, float] = {}
        with gpu_load(load):
            result["speed"] = measure_iterations(runner, args.iterations)
        result["gpu"] = load
        result["solver_iterations"] = measure_solver(runner)
        if args.phases:
            result["phases"] = measure_phases(runner)
        if args.kernels:
            result["kernels"] = measure_kernels(runner)
    for name in ("speed", "gpu", "solver_iterations"):
        print(name, {k: round(v, 3) for k, v in result[name].items()})
    for name, row in result.get("phases", {}).items():
        print(f"{row['ms_per_step']:8.3f} ms {row['calls_per_step']:6.2f} x  {name}")
    for row in result.get("kernels", [])[:40]:
        print(f"{row['ms_per_step']:8.3f} ms {row['launches_per_step']:6.1f} x  {row['kernel']}")
    if args.json:
        args.json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
