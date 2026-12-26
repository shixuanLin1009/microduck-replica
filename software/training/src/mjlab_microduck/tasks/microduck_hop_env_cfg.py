"""Microduck Hop task: one small jump in place on command, then stand.

Pollen's develop branch has no jump task for the plain robot: theirs (branch
spring_v2) hops periodically on sprung feet, and measured about 3 mm of rise for
rigid feet with XL330 servos. This task is written for the rigid-foot robot and
is meant for the stronger HD-1910 build. Command and rewards: "Hop task" in mdp.py.

Built on the BallKick recipe (standing start on the full-collision model, domain
randomization, observation noise, 61-D actor layout) with the ball removed.
"""

import math
from copy import deepcopy
from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import is_terminated
from mjlab.managers import ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_ball_kick_env_cfg import (
    MicroduckBallKickRlCfg,
    make_microduck_ball_kick_env_cfg,
)

EPISODE_LENGTH_S = 8.0  # two to three triggers
HOP_S = 0.8             # trigger length; also the skill duration on the robot

# Total payout of one saturated jump (see mdp.py). The standing stack pays about 6
# per second. Leaving the ground pays at most 10, less than a crash costs, so only
# a landed jump is worth it. With 20 + 30 at takeoff and no landing term or crash
# cost, 5000 iterations learned to dive forward and fall (0 of 512 still standing).
TAKEOFF_SPEED_WEIGHT = 5.0
FLIGHT_TIME_WEIGHT = 5.0
LANDING_WEIGHT = 50.0
CRASH_COST = 10.0
CONTROL_DT = 0.02


def make_microduck_hop_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_ball_kick_env_cfg(play=play)

    # ── Remove the ball and the one-footed terms ──────────────────────────────
    del cfg.scene.entities["ball"]
    del cfg.events["reset_ball"]
    for name in ("ball_forward_velocity", "ball_speed_overshoot", "support_foot_grounded"):
        del cfg.rewards[name]
    for name in ("ball_position", "ball_velocity"):
        del cfg.observations["critic"].terms[name]

    # Nothing but the feet may touch the ground, so "feet off the ground" always
    # means flying and never lying on the back.
    cfg.scene.sensors = tuple(
        s for s in cfg.scene.sensors if s.name != "support_foot_ground_contact"
    ) + (
        ContactSensorCfg(
            name="nonfoot_ground_contact",
            primary=ContactMatch(
                mode="body", pattern=r"^(?!ankle_left$|ankle_right$).*", entity="robot"
            ),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"),
            reduce="netforce",
            num_slots=1,
        ),
    )
    cfg.terminations["nonfoot_contact"] = TerminationTermCfg(
        func=microduck_mdp.balance_nonfoot_contact
    )
    cfg.terminations["fell_over"].params["limit_angle"] = math.radians(50.0)
    cfg.episode_length_s = EPISODE_LENGTH_S

    # ── Command ───────────────────────────────────────────────────────────────
    base = cfg.commands["twist"]
    cfg.commands["twist"] = microduck_mdp.HopCommandCfg(
        entity_name=base.entity_name,
        ranges=base.ranges,
        resampling_time_range=(1e9, 1e9),  # HopCommand runs its own clock
        heading_command=False,
        debug_vis=False,
        hop_s=HOP_S,
    )
    cfg.observations["critic"].terms["hop_progress"] = ObservationTermCfg(
        func=microduck_mdp.hop_progress
    )

    # ── Rewards ───────────────────────────────────────────────────────────────
    cfg.rewards["hop_takeoff_speed"] = RewardTermCfg(
        func=microduck_mdp.hop_takeoff_speed_gain, weight=TAKEOFF_SPEED_WEIGHT
    )
    cfg.rewards["hop_flight_time"] = RewardTermCfg(
        func=microduck_mdp.hop_flight_time_gain, weight=FLIGHT_TIME_WEIGHT
    )
    cfg.rewards["hop_landing"] = RewardTermCfg(
        func=microduck_mdp.hop_landing, weight=LANDING_WEIGHT
    )
    cfg.rewards["hop_idle_stance"] = RewardTermCfg(
        func=microduck_mdp.hop_idle_stance, weight=4.0
    )
    # Divided by the control step, so one crash costs CRASH_COST in total.
    cfg.rewards["crash"] = RewardTermCfg(func=is_terminated, weight=-CRASH_COST / CONTROL_DT)
    cfg.rewards["hop_idle_airborne"] = RewardTermCfg(
        func=microduck_mdp.hop_idle_airborne, weight=-3.0
    )
    cfg.rewards["horizontal_speed"] = RewardTermCfg(
        func=microduck_mdp.horizontal_speed_l2, weight=-2.0
    )

    # A jump needs large fast actions: end the smoothness ramp at half the kick's,
    # and only after the skill exists.
    cfg.rewards["action_rate_l2"].weight = -0.05
    cfg.curriculum["action_rate_weight"].params["weight_stages"] = [
        {"step": 0, "weight": -0.05},
        {"step": 1500 * 24, "weight": -0.15},
        {"step": 2250 * 24, "weight": -0.3},
        {"step": 3000 * 24, "weight": -0.5},
    ]
    return cfg


MicroduckHopRlCfg = replace(
    deepcopy(MicroduckBallKickRlCfg),
    experiment_name="hop",
    run_name="hop",
    max_iterations=5_000,
)
