"""Minimal LeRobot-compatible state encoding for Isaac eval (no teleop stack deps)."""

from __future__ import annotations

import numpy as np


def quat_wxyz_to_6d(q_wxyz: np.ndarray) -> np.ndarray:
    """Quaternion (w,x,y,z) -> 6D rotation (first two columns of R)."""
    q = np.asarray(q_wxyz, dtype=np.float64)
    q = q / (np.linalg.norm(q) + 1e-12)
    w, x, y, z = q
    r0 = np.array(
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y + w * z),
            2.0 * (x * z - w * y),
        ],
        dtype=np.float32,
    )
    r1 = np.array(
        [
            2.0 * (x * y - w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z + w * x),
        ],
        dtype=np.float32,
    )
    return np.concatenate([r0, r1])


def build_state_16d(
    joint_pos: np.ndarray,
    ee_pos: np.ndarray,
    ee_quat_wxyz: np.ndarray,
    gripper_norm: float,
) -> np.ndarray:
    """Pack observation.state float32 (16,) matching UF850 dataset conventions."""
    ee_6d = quat_wxyz_to_6d(ee_quat_wxyz)
    return np.concatenate(
        [
            np.asarray(joint_pos, dtype=np.float32),
            np.asarray(ee_pos, dtype=np.float32),
            ee_6d,
            np.array([float(gripper_norm)], dtype=np.float32),
        ]
    )
