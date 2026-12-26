# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Body, joint and collider names shared by the MicroDuck tasks."""

MICRODUCK_JOINT_NAMES = [
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
]
"""The 14 servo joints in MJCF order: left leg, then neck/head, then right leg."""

MICRODUCK_LEG_JOINT_NAMES = [
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
]
"""The 10 leg joints, which are the ones the posture reward holds at the stand pose."""

MICRODUCK_HEAD_JOINT_NAMES = ["neck_pitch", "head_pitch", "head_yaw", "head_roll"]
"""The 4 head servos, in the order the head-pose command indexes its columns.

This order is a contract between the command term and the two head rewards, not a preference, so
every selection of these joints pins it with ``preserve_order=True``.
"""

MICRODUCK_FOOT_BODY_NAMES = ["ankle_left", "ankle_right"]
"""Foot bodies in ``[left, right]`` site order."""

MICRODUCK_TRUNK_BODY_NAME = "trunk_base"
"""Body measures the base pose, upright reward and self-collisions on."""

MICRODUCK_HEAD_BODY_NAMES = ["neck", "neck_pitch(_[0-9]+)?", "yaw_roll_motion", "jaw_soft"]
"""Body-name patterns the head centre-of-mass randomization perturbs."""

MICRODUCK_ALLCOLLISIONS_COLLIDER_XFORMS = [
    "left_foot_collision",
    "right_foot_collision",
    "leg_1",
    "hip_l_1",
    "top_head_shell_1",
    "jaw_1",
    "bottom_head_shell_1",
    "np_f970_1",
]
"""Xforms holding the ten enabled colliders of the all-collisions model, by disambiguated name."""

MICRODUCK_ALLCOLLISIONS_COLLIDER_SHAPE_EXPR = (
    "{ENV_REGEX_NS}/Robot/Geometry/trunk_base/(.*/)?(" + "|".join(MICRODUCK_ALLCOLLISIONS_COLLIDER_XFORMS) + ")/[^/]*"
)
"""Shape-level prim expression selecting those ten colliders, for the Newton contact sensor.

Shape expressions full-match against shape paths rather than body paths, so the trailing ``/[^/]*``
is what reaches the collider prim below its Xform, and the optional ``(.*/)?`` spans the bodies
between the trunk and each collider -- including none at all, for the battery pack bolted to the
trunk itself.
"""

MICRODUCK_STEPS_PER_ITERATION = 24
"""Environment steps per PPO iteration; the curriculum boundaries depend on it."""
