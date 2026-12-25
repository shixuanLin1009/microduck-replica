# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The all-collisions robot and the floorball prop."""

from pxr import Gf, Usd, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg
from isaaclab.sim.utils import clone

from isaaclab_assets.robots.microduck import MICRODUCK_ALLCOLLISIONS_CFG  # noqa: F401

MICRODUCK_BALL_RADIUS = 0.035
"""Radius [m] of the ball prop: a 70 mm-diameter floorball, as MJCF comment describes."""

MICRODUCK_BALL_MASS = 0.015
"""Mass [kg] of the ball prop, 2.0 % of the 0.737 kg robot."""

MICRODUCK_BALL_SLIDING_FRICTION = 0.5
"""Ball sliding friction coefficient.

With equal material priority, contact friction uses the maximum of the two coefficients.
The robot and ground coefficients are 1.0, so they mask the ball's 0.5 coefficient in those contacts.
"""


@clone
def _spawn_microduck_ball(
    prim_path: str,
    cfg: sim_utils.SphereCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn the ball prop and give it the inertia of a hollow shell rather than of a solid sphere.

    The tensor is derived from the configuration's own mass and radius rather than restated as a
    constant, so the three numbers cannot drift apart.

    Args:
        prim_path: Prim path or pattern to spawn the ball at.
        cfg: Sphere spawner configuration. Its ``mass_props.mass`` is required.
        translation: Translation w.r.t. the parent prim. Defaults to the origin.
        orientation: Orientation as (x, y, z, w) w.r.t. the parent prim. Defaults to identity.
        **kwargs: Forwarded to :func:`~isaaclab.sim.spawn_sphere`.

    Returns:
        The spawned prim.

    Raises:
        ValueError: If the configuration carries no explicit mass to derive the inertia from.
    """
    mass_cfg = next((fragment for fragment in cfg.mass_props or [] if isinstance(fragment, sim_utils.MassCfg)), None)
    if mass_cfg is None or mass_cfg.mass is None:
        raise ValueError(
            "The MicroDuck ball spawns with an explicit hollow-shell inertia derived from its mass,"
            f" so 'mass_props.mass' must be set. Received mass_props={cfg.mass_props}."
        )
    # ``spawn_sphere`` is itself clone-decorated, but this wrapper has already resolved the pattern
    # down to a single path, so the inner decorator is inert and the inertia below is authored on
    # the prototype prim the outer one copies into every environment.
    prim = sim_utils.spawn_sphere(prim_path, cfg, translation, orientation, **kwargs)
    inertia = 2.0 / 3.0 * mass_cfg.mass * cfg.radius**2
    UsdPhysics.MassAPI.Apply(prim).CreateDiagonalInertiaAttr().Set(Gf.Vec3f(inertia, inertia, inertia))
    return prim


MICRODUCK_BALL_CFG = RigidObjectCfg(
    spawn=sim_utils.SphereCfg(
        func=_spawn_microduck_ball,
        radius=MICRODUCK_BALL_RADIUS,
        # solver-common schemas rather than the PhysX ones: the ball has no backend-specific
        # property to set, and this task runs on MJWarp
        rigid_props=[sim_utils.UsdPhysicsRigidBodyCfg()],
        collision_props=[sim_utils.UsdPhysicsCollisionCfg()],
        mass_props=[sim_utils.MassCfg(mass=MICRODUCK_BALL_MASS)],
        physics_material=UsdPhysicsRigidBodyMaterialCfg(
            static_friction=MICRODUCK_BALL_SLIDING_FRICTION,
            dynamic_friction=MICRODUCK_BALL_SLIDING_FRICTION,
            # MuJoCo has no restitution coefficient -- its bounce comes out of the contact solver
            # reference, which the MJCF leaves at the default. Zero is the matching UsdPhysics value.
            restitution=0.0,
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.55, 0.0)),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.3, 0.0, MICRODUCK_BALL_RADIUS)),
)
"""Configuration for the ball prop of MicroDuck ball-kick task.

A free-floating, non-articulated 70 mm / 15 g hollow plastic sphere -- a floorball -- resting on the
ground 0.3 m in front of the robot. That initial position only decides where it sits before the
first reset: the ball-kick task places it in front of the kicking foot every episode, in the robot's
own yaw frame.
"""
