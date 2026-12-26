"""Gym registrations, loaded by ``isaaclab`` through the ``isaaclab.tasks`` entry point."""

import gymnasium as gym

_CFG = "microduck_hd1910_isaaclab.env_cfg"

gym.register(
    id="Replica-Velocity-Flat-MicroDuck-HD1910",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{_CFG}:HD1910VelocityFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{_CFG}:HD1910FlatPPORunnerCfg",
        "rsl_rl_with_symmetry_cfg_entry_point": f"{_CFG}:HD1910FlatSymmetricPPORunnerCfg",
    },
)

# Feetech's own m6 fit. Symmetry is the default here: without it the flat HD1910 policy walked asymmetrically.
gym.register(
    id="Replica-Velocity-Flat-MicroDuck-HD1910FT",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{_CFG}:HD1910FTVelocityFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{_CFG}:HD1910FTFlatSymmetricPPORunnerCfg",
        "rsl_rl_with_symmetry_cfg_entry_point": f"{_CFG}:HD1910FTFlatSymmetricPPORunnerCfg",
    },
)

gym.register(
    id="Replica-Velocity-Rough-MicroDuck-HD1910",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{_CFG}:HD1910VelocityRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{_CFG}:HD1910RoughSymmetricPPORunnerCfg",
        "rsl_rl_with_symmetry_cfg_entry_point": f"{_CFG}:HD1910RoughSymmetricPPORunnerCfg",
    },
)

# Skills. All use Feetech's fit, 61 observations and 14 actions like walking, on flat ground.
_SKILLS = "microduck_hd1910_isaaclab.skills"
for _name, _module, _cfg in (
    ("StandUp", "recover_kick_env_cfg", "StandUp"),
    ("KickRight", "recover_kick_env_cfg", "KickRight"),
    ("KickLeft", "recover_kick_env_cfg", "KickLeft"),
    ("Hop", "hop_env_cfg", "Hop"),
    ("Backflip", "flip_env_cfg", "Backflip"),
    ("FrontFlip", "flip_env_cfg", "FrontFlip"),
    ("BackTumble", "tumble_env_cfg", "BackTumble"),
    ("FrontTumble", "tumble_env_cfg", "FrontTumble"),
    ("Dance", "dance_env_cfg", "Dance"),
):
    gym.register(
        id=f"Replica-{_name}-Flat-MicroDuck-HD1910FT",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{_SKILLS}.{_module}:{_cfg}EnvCfg",
            "rsl_rl_cfg_entry_point": f"{_SKILLS}.{_module}:{_cfg}PPORunnerCfg",
        },
    )
