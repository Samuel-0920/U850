"""MDP components for the UF850 pick-place task (Isaac Lab 3.x).

Re-exports built-in mdp terms, then adds custom reward / termination functions
specific to this task.
"""

from isaaclab.envs.mdp import *  # noqa: F401, F403
from isaaclab.envs.mdp.actions.actions_cfg import (  # noqa: F401
    AbsBinaryJointPositionActionCfg,
    BinaryJointPositionActionCfg,
    DifferentialInverseKinematicsActionCfg,
    JointPositionActionCfg,
)

from .rewards import object_ee_distance, object_goal_xy_distance, object_is_lifted  # noqa: F401
from .terminations import object_reached_goal_fixed  # noqa: F401
