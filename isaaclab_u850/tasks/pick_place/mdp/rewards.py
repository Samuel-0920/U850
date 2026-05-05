"""Custom reward functions for the UF850 pick-place task (Isaac Lab 3.x).

Isaac Lab 3.x uses Warp as the physics backend; articulation/object data
tensors are Warp arrays and must be converted with ``wp.to_torch()`` before
any PyTorch operations.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import warp as wp

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def object_is_lifted(
    env: ManagerBasedRLEnv,
    minimal_height: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Reward for lifting the object above *minimal_height* (world Z)."""
    obj: RigidObject = env.scene[object_cfg.name]
    pos_w = wp.to_torch(obj.data.root_pos_w)
    return torch.where(pos_w[:, 2] > minimal_height, 1.0, 0.0)


def object_ee_distance(
    env: ManagerBasedRLEnv,
    std: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Tanh-kernel reward for EEF approaching the object."""
    obj: RigidObject = env.scene[object_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    cube_pos_w = wp.to_torch(obj.data.root_pos_w)
    ee_w = wp.to_torch(ee_frame.data.target_pos_w)[..., 0, :]
    dist = torch.linalg.norm(cube_pos_w - ee_w, dim=1)
    return 1 - torch.tanh(dist / std)


def object_goal_xy_distance(
    env: ManagerBasedRLEnv,
    goal_pos: tuple[float, float],
    std: float = 0.15,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Gaussian reward for the object's XY distance to a fixed goal position.

    Args:
        goal_pos: (x, y) target position in world frame.
        std: Standard deviation of the Gaussian kernel.
        asset_cfg: Object scene entity.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    obj_pos_w = wp.to_torch(asset.data.root_pos_w)[:, :2]
    goal = torch.tensor(goal_pos, device=env.device).unsqueeze(0)
    dist = torch.linalg.norm(obj_pos_w - goal, dim=-1)
    return torch.exp(-dist / std)
