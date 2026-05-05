"""U850-specific pick-place config using absolute IK control + xArm gripper (Isaac Lab 3.x).

Action space:
    arm_action:     7-dim  [pos_x, pos_y, pos_z, quat_w, quat_x, quat_y, quat_z]
    gripper_action: 6-dim continuous joint targets for xArm gripper

Controller: DifferentialIKController, command_type="pose", absolute mode.
IK is anchored at xarm_gripper_base_link (a proper movable body whose Jacobian is
well-defined in Newton) with a +0.172 m Z offset to reach link_tcp.
Using link_tcp directly as the IK body is problematic: it is connected only via
fixed joints (joint_eef, gripper_fix, joint_tcp) and Newton's fixed-joint Jacobian
computation can return a singular matrix.
"""

from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs.mdp.actions.actions_cfg import (
    DifferentialInverseKinematicsActionCfg,
    JointPositionActionCfg,
)
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import (
    FrameTransformerCfg,
    OffsetCfg,
)
from isaaclab.utils import configclass

from isaaclab_u850.robots.u850 import U850_HIGH_PD_WITH_GRIPPER_CFG
from isaaclab_u850.tasks.pick_place.pick_place_env_cfg import PickPlaceEnvCfg


@configclass
class U850PickPlaceEnvCfg(PickPlaceEnvCfg):
    """Full UF850 pick-place environment with absolute IK + binary gripper."""

    def __post_init__(self):
        super().__post_init__()

        # ── Robot (arm + xArm gripper) ────────────────────────────────────────
        self.scene.robot = U850_HIGH_PD_WITH_GRIPPER_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot"
        )

        # ── End-effector frame tracker ────────────────────────────────────────
        # Source: link_base (articulation root, has PhysicsRigidBodyAPI).
        # Target: xarm_gripper_base_link with +0.172 m offset along its local Z,
        #         which is where link_tcp sits (same as the IK target point).
        self.scene.ee_frame = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/Geometry/link_base",
            debug_vis=False,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/Geometry/link_base/link1/link2/link3/link4/link5/link6/link_eef/xarm_gripper_base_link",
                    name="end_effector",
                    offset=OffsetCfg(pos=(0.0, 0.0, 0.172)),
                )
            ],
        )

        # ── IK arm action ─────────────────────────────────────────────────────
        # body_name = xarm_gripper_base_link: this body is at the end of the
        # revolute joint chain and has a well-defined Jacobian in Newton.
        # body_offset = (0, 0, 0.172): brings the control point to link_tcp.
        # ik_method = "pinv": Moore-Penrose pseudo-inverse is more numerically
        # stable than DLS near singular configurations.
        self.actions.arm_action = DifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=["joint[1-6]"],
            body_name="xarm_gripper_base_link",
            controller=DifferentialIKControllerCfg(
                command_type="pose",
                use_relative_mode=False,
                ik_method="pinv",
                ik_params={"k_val": 1.0},
            ),
            body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(
                pos=(0.0, 0.0, 0.172)
            ),
        )

        # ── Continuous gripper action ────────────────────────────────────────
        # 输入范围建议 [0,1]（脚本层），映射到关节目标 [0,0.85]。
        # 这里直接控制 6 个夹爪关节，避免 mimic 在 Isaac 中不生效造成阻滞。
        self.actions.gripper_action = JointPositionActionCfg(
            asset_name="robot",
            joint_names=[
                "drive_joint",
                "left_finger_joint",
                "left_inner_knuckle_joint",
                "right_outer_knuckle_joint",
                "right_finger_joint",
                "right_inner_knuckle_joint",
            ],
            use_default_offset=False,
            scale=0.85,
            offset=0.0,
        )

        self.episode_length_s = 20.0


@configclass
class U850PickPlaceEnvCfg_PLAY(U850PickPlaceEnvCfg):
    """Lightweight single-env version for teleoperation and data collection."""

    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 1
        self.scene.env_spacing = 3.0

        # Disable observation noise for clean demo recording
        self.observations.policy.enable_corruption = False

        # 保留苹果位置随机化（继承父类 reset_object_position event）
        # 仅禁用机械臂关节抖动，保证 demo 起始姿态一致
        self.events.reset_robot_joints = None

