"""How each skill is tested and shown: the one place to describe a new skill.

The web workbench and ``scripts/skill_eval.py`` read this file by its name. ``SKILLS`` has one entry per skill, named like the second
part of the task's name: ``Hop`` for ``Replica-Hop-Flat-MicroDuck-HD1910FT``. A task without an entry
can be trained, watched and tested too, but then the test only says whether the robot stands at the end.

Every key is optional:

title     what the page calls the skill. Write it as plain text here, because the workbench reads it
          without running this file.
seconds   length of the test; without it, one episode of the task.
prepare   ``prepare(cfg, repeat)`` changes the task's settings. For a test (``repeat`` is False) the
          skill is done once, at a fixed time. For the live view it is repeated. The workbench has
          already taken out the pushes and the terminations.
watch     ``watch(env)`` returns what to keep of every step, as a dictionary of tensors whose first
          dimension is the robot.
judge     ``judge(env, seen, standing, dt)`` returns which robots did it, and numbers to show, both
          with one value per robot. The page shows the share of the robots for a true-or-false
          number and the median for others, without robots whose value is NaN. ``seen`` holds what
          ``watch`` returned, stacked over time, and also ``cos`` (1 when upright, -1 upside down)
          and ``z`` (height of the trunk) [m]. ``standing`` tells which robots stood straight
          through the last second. Without ``judge``, those are the ones that did it.
metrics   title and unit of each number of ``judge``, in the order of the page. Unit "%" for
          true-or-false.
starts    for a skill that starts in different ways: title and ``mask(env)`` of each. Every start
          gets its own success rate and recording.
may_lie   True when the robot is meant to be on the ground or upside down, so that this does not
          count as a fall.
note      a sentence the page shows under the results.
"""

import math

import torch
from isaaclab.utils.math import quat_apply

START_AT_S = 0.5
MIN_FLIGHT_S = 0.04
FULL_TURN_DEG = 330.0
SECOND_TURN_DEG = 540.0
MAX_DANCE_ERROR_DEG = 10.0


# Get up ---------------------------------------------------------------------------------------


def prepare_stand_up(cfg, repeat: bool) -> None:
    cfg.curriculum.ground_state_mix = None
    cfg.events.lean = None  # half fallen starts, which only help the training
    cfg.events.set_ground_state.params.update(
        face_down_prob=0.4, face_up_prob=0.4, sitting_prob=0.2, standing_prob=0.0, face_up_roll_max=math.radians(90.0)
    )
    # The plain "get up and stand" case: head and trunk commands at zero.
    cfg.commands.head_pose.zero_command_prob = cfg.commands.body_pose.zero_command_prob = 1.0


def _lying(env) -> dict[str, torch.Tensor]:
    gravity = env.scene["robot"].data.projected_gravity_b.torch
    front, back, upright = gravity[:, 0] > 0.5, gravity[:, 0] < -0.5, -gravity[:, 2] > 0.8
    return {"face_down": front, "face_up": back, "sitting": upright, "on_side": ~(front | back | upright)}


def judge_stand_up(env, seen, standing, dt):
    upright = (seen["cos"] > math.cos(math.radians(20.0))) & (seen["z"] > 0.095)
    # The first moment after which it stays standing to the end.
    since = len(upright) - upright.flip(0).int().cumprod(0).sum(0)
    return standing, {"stand_up_s": torch.where(standing, since * dt, math.nan)}


# Kick -----------------------------------------------------------------------------------------


def watch_kick(env) -> dict:
    robot, ball = env.scene["robot"].data, env.scene["ball"].data
    ahead = torch.tensor([[1.0, 0.0, 0.0]], device=env.device).repeat(env.num_envs, 1)
    return {
        "ahead": quat_apply(robot.root_link_quat_w.torch, ahead)[:, :2],
        "ball": ball.root_link_pos_w.torch[:, :2],
        "ball_velocity": ball.root_link_lin_vel_w.torch[:, :2],
    }


def judge_kick(env, seen, standing, dt):
    ahead = torch.nn.functional.normalize(seen["ahead"][0], dim=1)
    speed = (seen["ball_velocity"] * ahead).sum(-1).max(0).values
    rolled = ((seen["ball"][-1] - seen["ball"][0]) * ahead).sum(1)
    hit = speed > 0.1
    return hit & standing, {"hit": hit, "ball_speed": speed, "ball_distance": rolled}


KICK = {
    "seconds": 5.0,
    "watch": watch_kick,
    "judge": judge_kick,
    "metrics": {"hit": ("踢到球", "%"), "ball_speed": ("球速", "m/s"), "ball_distance": ("球滾的距離", "公尺")},
}


# Hop ------------------------------------------------------------------------------------------


def prepare_hop(cfg, repeat: bool) -> None:
    if not repeat:
        cfg.commands.base_velocity.delay_range_s = (START_AT_S, START_AT_S)
        cfg.commands.base_velocity.recover_s = 1.0e6  # one jump only


def watch_hop(env) -> dict:
    from .skills import hop_mdp

    feet = env.reward_manager.get_term_cfg("hop_landing").params["sensor_cfg"]
    return {
        "crashed": hop_mdp.ground_contact(env, "nonfoot_ground_contact"),
        "air": hop_mdp._air_time(env, feet).min(dim=1).values,
    }


def judge_hop(env, seen, standing, dt):
    # Lying on the back also keeps both feet in the air, so only an upright robot that has touched
    # the ground with nothing but its feet is flying.
    ok = (seen["crashed"].int().cumsum(0) == 0) & (seen["cos"] > 0.87)
    flight = (seen["air"] * ok)[round(START_AT_S / dt) :].max(0).values
    flew = flight >= MIN_FLIGHT_S
    return flew & standing, {
        "flew": flew,
        "landed": flew & standing,
        "height_cm": 100 * 9.81 * flight**2 / 8,
        "flight_s": flight,
    }


# Flips and tumbles ----------------------------------------------------------------------------


def prepare_flip(cfg, repeat: bool) -> None:
    cfg.events.draw_toss.params["hold_range"] = (1.0, 2.0)


def judge_flip(env, seen, standing, dt):
    from .skills import flip_mdp

    turned = torch.rad2deg(flip_mdp.flip_state(env).best_turned)  # the best single flight
    full = turned >= FULL_TURN_DEG
    return full & standing, {"full_turn": full, "landed": full & standing, "turn_deg": turned}


FLIP = {
    "seconds": 5.0,
    "prepare": prepare_flip,
    "judge": judge_flip,
    "metrics": {"full_turn": ("轉滿一圈", "%"), "landed": ("落地後站穩", "%"), "turn_deg": ("轉動角度", "°")},
    "may_lie": True,
    "note": "機器人是被一塊板子拋上去的，不是自己跳起來。",
}


def prepare_tumble(cfg, repeat: bool) -> None:
    cfg.curriculum.midway_starts = None  # training starts some robots in the middle of the turn
    cfg.events.start_tumble.params["midway_prob"] = 0.0
    cfg.commands.base_velocity.delay_range_s = (START_AT_S, START_AT_S)
    if repeat:
        cfg.commands.base_velocity.recover_s = 2.5  # training asks once per episode


def judge_tumble(env, seen, standing, dt):
    from .skills import tumble_mdp

    state = tumble_mdp.tumble_state(env)
    turned = torch.rad2deg(state.best)
    full, again = turned >= FULL_TURN_DEG, turned > SECOND_TURN_DEG
    done = full & standing & ~again
    return done, {
        "full_turn": full,
        "landed": full & standing,
        "again": again,
        "turn_deg": turned,
        "air_deg": torch.rad2deg(state.air),
        "tilt_deg": torch.rad2deg(torch.asin(state.lean.clamp(max=1.0))),
    }


TUMBLE = {
    "seconds": 6.0,
    "prepare": prepare_tumble,
    "judge": judge_tumble,
    "metrics": {
        "full_turn": ("轉滿一圈", "%"),
        "landed": ("轉完站穩", "%"),
        "again": ("又多轉了一圈", "%"),
        "turn_deg": ("轉動角度", "°"),
        "air_deg": ("其中在空中轉的", "°"),
        "tilt_deg": ("最大側傾", "°"),
    },
    "may_lie": True,
    "note": "翻的時候可以用頭或背碰地。",
}


# Dance ----------------------------------------------------------------------------------------


def watch_dance(env) -> dict:
    from .skills import dance_mdp

    return {"error": dance_mdp.error_obs(env, **env.reward_manager.get_term_cfg("feet_drift").params)}


def judge_dance(env, seen, standing, dt):
    off = seen["error"][1:].square().mean(0).sqrt()  # (num_envs, channel)
    degrees = torch.rad2deg(off)
    # Standing still through the dance is 19 degrees off in pitch and 15 in roll.
    follows = (degrees[:, :3] < MAX_DANCE_ERROR_DEG).all(dim=1)
    return standing & follows, {
        "follows": follows,
        "roll_deg": degrees[:, 0],
        "pitch_deg": degrees[:, 1],
        "yaw_deg": degrees[:, 2],
        "height_mm": 1000 * off[:, 3],
        "head_deg": degrees[:, 4:].median(dim=1).values,
    }


SKILLS = {
    "StandUp": {
        "title": "跌倒後爬起",
        "seconds": 8.0,
        "prepare": prepare_stand_up,
        "judge": judge_stand_up,
        "metrics": {"stand_up_s": ("站起來所需時間", "秒")},
        "starts": {
            "face_down": ("從趴著開始", lambda env: _lying(env)["face_down"]),
            "face_up": ("從仰躺開始", lambda env: _lying(env)["face_up"]),
            "on_side": ("從側躺開始", lambda env: _lying(env)["on_side"]),
            "sitting": ("從坐著開始", lambda env: _lying(env)["sitting"]),
        },
        "may_lie": True,
    },
    "KickRight": {"title": "右腳踢球", **KICK},
    "KickLeft": {"title": "左腳踢球", **KICK},
    "Hop": {
        "title": "跳躍",
        "seconds": 3.0,
        "prepare": prepare_hop,
        "watch": watch_hop,
        "judge": judge_hop,
        "metrics": {
            "flew": ("雙腳離地", "%"),
            "landed": ("落地後站穩", "%"),
            "height_cm": ("離地高度", "公分"),
            "flight_s": ("離地時間", "秒"),
        },
    },
    "Backflip": {"title": "後空翻（板子拋起）", **FLIP},
    "FrontFlip": {"title": "前空翻（板子拋起）", **FLIP},
    "BackTumble": {"title": "後翻（可碰地）", **TUMBLE},
    "FrontTumble": {"title": "前翻（可碰地）", **TUMBLE},
    "Dance": {
        "title": "跳舞",
        "seconds": 18.2,  # it is back at the stand only after 17.3 s
        "watch": watch_dance,
        "judge": judge_dance,
        "metrics": {
            "follows": ("跟上舞步", "%"),
            "roll_deg": ("左右傾誤差", "°"),
            "pitch_deg": ("前後傾誤差", "°"),
            "yaw_deg": ("轉向誤差", "°"),
            "height_mm": ("高度誤差", "公釐"),
            "head_deg": ("頭部誤差", "°"),
        },
    },
}
