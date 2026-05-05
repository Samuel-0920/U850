"""Pick-and-place task for UF850 – Isaac Lab 3.x compatible.

Registered environments
-----------------------
Isaac-U850-PickPlace-IK-Abs-v0
    Full environment (multi-env RL training).

Isaac-U850-PickPlace-IK-Abs-Play-v0
    Single-env variant for teleoperation and data collection.
"""

import gymnasium as gym

from . import mdp  # noqa: F401
from .pick_place_env_cfg import PickPlaceEnvCfg  # noqa: F401

##
# Register gym environments.
##

gym.register(
    id="Isaac-U850-PickPlace-IK-Abs-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            "isaaclab_u850.tasks.pick_place.config.u850.ik_abs_env_cfg:U850PickPlaceEnvCfg"
        ),
    },
)

gym.register(
    id="Isaac-U850-PickPlace-IK-Abs-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            "isaaclab_u850.tasks.pick_place.config.u850.ik_abs_env_cfg:U850PickPlaceEnvCfg_PLAY"
        ),
    },
)
