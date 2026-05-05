"""Custom termination functions for the UF850 pick-place task (Isaac Lab 3.x).

Uses ``wp.to_torch()`` to convert Warp arrays to PyTorch tensors.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import warp as wp

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import RigidObject
    from isaaclab.envs import ManagerBasedRLEnv


def object_reached_goal_fixed(
    env: ManagerBasedRLEnv,
    goal_pos: tuple[float, float, float],
    threshold: float = 0.06,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Terminate (success) when the object is within *threshold* metres of a
    **fixed** world-frame goal position.

    Unlike the built-in ``object_reached_goal`` which requires the command
    manager, this function takes a static goal defined at config time – suitable
    for scripted pick-and-place where the drop zone does not change.

    Args:
        goal_pos: (x, y, z) target position in world frame.
        threshold: Euclidean distance threshold in metres.
        asset_cfg: Object scene entity.

    Returns:
        Boolean tensor (N,) – True means the episode succeeded.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    obj_pos_w = wp.to_torch(asset.data.root_pos_w)[:, :3]
    goal = torch.tensor(goal_pos, device=env.device).unsqueeze(0)
    dist = torch.linalg.norm(obj_pos_w - goal, dim=-1)
    return dist < threshold
