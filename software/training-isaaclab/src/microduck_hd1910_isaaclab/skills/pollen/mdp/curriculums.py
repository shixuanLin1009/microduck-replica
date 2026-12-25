# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Curricula for command ranges, disturbances, rewards and terrain difficulty."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _resolve_stage_index(
    env: ManagerBasedRLEnv,
    stages: Sequence[dict[str, Any]],
    key: str,
    term_name: str,
    *,
    inclusive: bool,
) -> int | None:
    """Return the index of the last stage the run has passed, or None if it has passed none.

    Args:
        env: The environment instance, read for :attr:`common_step_counter`.
        stages: The stage table, ordered by strictly increasing ``"step"``.
        key: Name of the payload entry every stage must carry.
        term_name: Name of the calling term, used in the error messages.
        inclusive: Whether a stage triggers on the step that equals its boundary.

    Returns:
        The index of the applicable stage, or None if the run is still before the first boundary.

    Raises:
        ValueError: If the stage table is empty, is not ordered by strictly increasing steps, or
            has a stage missing either ``"step"`` or the payload entry.
    """
    if not stages:
        raise ValueError(f"The curriculum term '{term_name}' was given an empty stage table.")
    previous_step: int | None = None
    for index, stage in enumerate(stages):
        if "step" not in stage or key not in stage:
            raise ValueError(
                f"Stage {index} of the curriculum term '{term_name}' must carry both a 'step' and a"
                f" '{key}' entry. Received: {stage}."
            )
        if previous_step is not None and stage["step"] <= previous_step:
            raise ValueError(
                f"The stage table of the curriculum term '{term_name}' must be ordered by strictly"
                f" increasing 'step', so that later stages win. Stage {index} steps at"
                f" {stage['step']} after {previous_step}."
            )
        previous_step = stage["step"]

    resolved = None
    for index, stage in enumerate(stages):
        passed = env.common_step_counter >= stage["step"] if inclusive else env.common_step_counter > stage["step"]
        if passed:
            resolved = index
    return resolved


def _resolve_stage(
    env: ManagerBasedRLEnv,
    stages: Sequence[dict[str, Any]],
    key: str,
    term_name: str,
    *,
    inclusive: bool,
) -> Any | None:
    """Return the payload of the last stage the run has passed, or None if it has passed none.

    See :func:`_resolve_stage_index` for the arguments and the validation it performs.
    """
    index = _resolve_stage_index(env, stages, key, term_name, inclusive=inclusive)
    return None if index is None else stages[index][key]


def reward_weight_stages(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    reward_name: str,
    weight_stages: Sequence[dict[str, Any]],
) -> float:
    """Ramp a reward weight through a staged schedule.

    Args:
        env: The environment instance.
        env_ids: The environments being updated. Unused: the weight is global.
        reward_name: Name of the reward term to rewrite.
        weight_stages: Stages of the schedule, each a ``{"step": int, "weight": float}`` mapping,
            ordered by strictly increasing ``"step"``. A stage applies once the global step count
            is **strictly greater** than its ``"step"``.

    Returns:
        The weight now in force.
    """
    del env_ids
    term_cfg = env.reward_manager.get_term_cfg(reward_name)
    weight = _resolve_stage(env, weight_stages, "weight", "reward_weight_stages", inclusive=False)
    if weight is not None:
        term_cfg.weight = weight
        env.reward_manager.set_term_cfg(reward_name, term_cfg)
    return term_cfg.weight


def command_range_stages(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    command_name: str,
    range_stages: Sequence[dict[str, Any]],
) -> float:
    """Widen the per-dimension ranges of a pose-delta command through a staged schedule.

    Args:
        env: The environment instance.
        env_ids: The environments being updated. Unused: the ranges are global.
        command_name: Name of the
            :class:`~isaaclab_tasks.contrib.microduck.mdp.commands.ZeroablePoseDeltaCommand` term to
            rewrite.
        range_stages: Stages of the schedule, each a
            ``{"step": int, "ranges": tuple[tuple[float, float],...]}`` mapping ordered by strictly
            increasing ``"step"``. The range tuple must stay as wide as the command, which the
            command term asserts.

    Returns:
        The widest half-range currently commanded [m or rad, depending on the dimension].
    """
    del env_ids
    command_cfg = env.command_manager.get_term(command_name).cfg
    ranges = _resolve_stage(env, range_stages, "ranges", "command_range_stages", inclusive=True)
    if ranges is None:
        ranges = range_stages[0]["ranges"]
    command_cfg.ranges = tuple(ranges)
    return max((max(abs(low), abs(high)) for low, high in command_cfg.ranges), default=0.0)


def event_range_stages(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    event_name: str,
    range_stages: Sequence[dict[str, Any]],
    param_name: str = "com_range",
    range_keys: Sequence[str] = ("x", "y", "z"),
) -> float:
    """Widen a symmetric per-axis range of an event term through a staged schedule.

    Args:
        env: The environment instance.
        env_ids: The environments being updated. Unused: the range is global.
        event_name: Name of the event term whose parameters are rewritten.
        range_stages: Stages of the schedule, each a ``{"step": int, "range": float}`` mapping
            ordered by strictly increasing ``"step"``. The payload is the **half**-width; the range
            written out is ``(-range, +range)``. A stage applies once the global step count is
            **strictly greater** than its ``"step"``.
        param_name: Entry of the event term's ``params`` to rewrite. Defaults to ``"com_range"``,
            which is what :class:`isaaclab.envs.mdp.randomize_rigid_body_com` reads.
        range_keys: Axis keys the range is written under. Defaults to ``("x", "y", "z")``.

    Returns:
        The half-width now in force [m].
    """
    del env_ids
    event_cfg = env.event_manager.get_term_cfg(event_name)
    half_width = _resolve_stage(env, range_stages, "range", "event_range_stages", inclusive=False)
    if half_width is None:
        half_width = range_stages[0]["range"]
    event_cfg.params[param_name] = {key: (-half_width, half_width) for key in range_keys}
    return half_width


def event_param_stages(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    event_name: str,
    param_stages: Sequence[dict[str, Any]],
    inclusive: bool = True,
) -> float:
    """Rewrite named parameters of an event term through a staged schedule.

    The merge is shallow, so a stage lists only the parameters it changes and the rest of the event
    term's configuration -- height bands, joint poses -- is left alone.

    :func:`event_range_stages` is the narrower sibling for the common case of one symmetric per-axis
    range; this one takes the parameter mapping itself.

    Args:
        env: The environment instance.
        env_ids: The environments being updated. Unused: the parameters are global.
        event_name: Name of the event term whose parameters are rewritten.
        param_stages: Stages of the schedule, each a ``{"step": int, "params": dict}`` mapping,
            ordered by strictly increasing ``"step"``. Before the first boundary the first stage's
            parameters apply.
        inclusive: Whether a stage triggers on the step that equals its boundary. Defaults to True,
            which is what ``event_param_curriculum`` does; its ``push_curriculum`` uses
            the exclusive comparison instead, and that inconsistency is reproduced rather than
            smoothed over (see the module note).

    Returns:
        The index of the stage now in force.
    """
    del env_ids
    event_cfg = env.event_manager.get_term_cfg(event_name)
    index = _resolve_stage_index(env, param_stages, "params", "event_param_stages", inclusive=inclusive)
    if index is None:
        index = 0
    event_cfg.params.update(param_stages[index]["params"])
    return float(index)
