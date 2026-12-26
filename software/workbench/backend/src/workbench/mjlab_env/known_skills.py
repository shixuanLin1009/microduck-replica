"""Tests of the skills that were trained in mjlab before a task package could describe its own.

New skills belong into ``skill_tests.py`` of the task package; see ``in_engine/skill_test.py``.
"""

import torch

START_AT_S = 0.5


def _axis(env, axis: tuple[float, float, float]) -> torch.Tensor:
    """A direction of the trunk in the world. Shape (num_envs, 3)."""
    quat = env.scene["robot"].data.root_link_quat_w  # w, x, y, z
    vector = torch.tensor(axis, device=quat.device).expand(len(quat), 3)
    side = 2 * torch.linalg.cross(quat[:, 1:], vector, dim=1)
    return vector + quat[:, :1] * side + torch.linalg.cross(quat[:, 1:], side, dim=1)


def prepare_stand_up(cfg, repeat: bool) -> None:
    cfg.curriculum.pop("ground_state_mix", None)
    cfg.events["set_ground_state"].params.update(
        face_down_prob=0.4, face_up_prob=0.4, sitting_prob=0.2, standing_prob=0.0
    )
    for name in ("head_pose", "body_pose"):
        if command := cfg.commands.get(name):
            command.zero_command_prob = 1.0


def _lying(env) -> dict[str, torch.Tensor]:
    nose, up = _axis(env, (1.0, 0.0, 0.0))[:, 2], _axis(env, (0.0, 0.0, 1.0))[:, 2]
    front, back = nose < -0.5, nose > 0.5
    sitting = ~front & ~back & (up > 0.8)
    return {
        "face_down": front,
        "face_up": back,
        "on_side": ~(front | back | sitting),
        "sitting": sitting,
    }


def watch_kick(env) -> dict:
    ball = env.scene["ball"].data
    return {
        "ahead": _axis(env, (1.0, 0.0, 0.0))[:, :2],
        "ball": ball.root_link_pos_w[:, :2],
        "ball_velocity": ball.root_link_lin_vel_w[:, :2],
    }


def judge_kick(env, seen, standing, dt):
    ahead = torch.nn.functional.normalize(seen["ahead"][0], dim=1)
    speed = (seen["ball_velocity"] * ahead).sum(-1).max(0).values
    rolled = ((seen["ball"][-1] - seen["ball"][0]) * ahead).sum(1)
    hit = speed > 0.1
    return hit & standing, {"hit": hit, "ball_speed": speed, "ball_distance": rolled}


def prepare_hop(cfg, repeat: bool) -> None:
    if not repeat:
        cfg.commands["twist"].delay_range_s = (START_AT_S, START_AT_S)
        cfg.commands["twist"].recover_s = 1.0e6  # one jump only


def watch_hop(env) -> dict:
    up = env.scene.sensors["feet_ground_contact"].data.current_air_time[:, :2]
    return {"air": up.min(dim=1).values}


def judge_hop(env, seen, standing, dt):
    # Lying on the back also keeps both feet in the air, so only an upright robot flies.
    upright = (seen["cos"] < 0.87).int().cumsum(0) == 0
    flight = (seen["air"] * upright)[round(START_AT_S / dt) :].max(0).values
    flew = flight >= 0.04
    numbers = {"flew": flew, "landed": flew & standing}
    return flew & standing, numbers | {"height_cm": 100 * 9.81 * flight**2 / 8, "flight_s": flight}


def prepare_flip(cfg, repeat: bool) -> None:
    cfg.events["backflip_launch_params"].params["hold_range"] = (1.0, 2.0)


def judge_flip(env, seen, standing, dt):
    turned = torch.rad2deg(env._backflip_max)
    full = turned >= 330.0
    return full & standing, {"full_turn": full, "landed": full & standing, "turn_deg": turned}


KICK = {
    "seconds": 5.0,
    "watch": watch_kick,
    "judge": judge_kick,
    "metrics": {
        "hit": ("踢到球", "%"),
        "ball_speed": ("球速", "m/s"),
        "ball_distance": ("球滾的距離", "公尺"),
    },
}

SKILLS = {
    "StandUp": {
        "seconds": 8.0,
        "prepare": prepare_stand_up,
        "starts": {
            "face_down": ("從趴著開始", lambda env: _lying(env)["face_down"]),
            "face_up": ("從仰躺開始", lambda env: _lying(env)["face_up"]),
            "on_side": ("從側躺開始", lambda env: _lying(env)["on_side"]),
            "sitting": ("從坐著開始", lambda env: _lying(env)["sitting"]),
        },
        "may_lie": True,
    },
    "BallKickRight": KICK,
    "BallKickLeft": KICK,
    "Hop": {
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
    "Backflip": {
        "seconds": 5.0,
        "prepare": prepare_flip,
        "judge": judge_flip,
        "metrics": {
            "full_turn": ("轉滿一圈", "%"),
            "landed": ("落地後站穩", "%"),
            "turn_deg": ("轉動角度", "°"),
        },
        "may_lie": True,
        "note": "機器人是由一塊會彈起的平台拋上去的，不是自己跳起來。",
    },
    "Dance": {"seconds": 18.2},  # it is back at the stand only after 17.3 s
}
