"""UF850 robot configuration for Isaac Lab 3.x.

Arm joint layout (6-DOF):
    joint1  – revolute, ±360°, effort 200 N·m
    joint2  – revolute, ±132°, effort 200 N·m
    joint3  – revolute, -242° ~ 3.5°, effort 90 N·m
    joint4  – revolute, ±360°, effort 68 N·m
    joint5  – revolute, ±124°, effort 19 N·m
    joint6  – revolute, ±360°, effort 19 N·m

Gripper joints (xArm gripper, all mimic drive_joint):
    drive_joint             – revolute, 0~0.85 rad (0=open, 0.85=closed)
    left_finger_joint       – mimic drive_joint ×1
    left_inner_knuckle_joint  – mimic drive_joint ×1
    right_outer_knuckle_joint – mimic drive_joint ×1
    right_finger_joint      – mimic drive_joint ×1
    right_inner_knuckle_joint – mimic drive_joint ×1

TCP link: link_tcp (172 mm above xarm_gripper_base_link)
"""

import math
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim.converters.urdf_converter_cfg import UrdfConverterCfg

# In Isaac Lab 3.x, joint_drive=None means "URDF has NO joints" (joint parsing skipped).
# Use JointDriveCfg(target_type="none") to disable URDF drive settings while keeping joints.
_NO_DRIVE = UrdfConverterCfg.JointDriveCfg(target_type="none")

def _repo_root() -> Path:
    """Git repo root: parent of the ``isaaclab_u850`` package directory."""
    return Path(__file__).resolve().parent.parent.parent


# URDF files live next to this repo under ``u850_importer_workspace/``.
_URDF_ROOT = str(_repo_root() / "u850_importer_workspace")
_URDF_PATH = f"{_URDF_ROOT}/uf850.urdf"
# Use the "noworld" variant: world link + world_joint removed so that link_base is the
# URDF root.  This ensures joint1's body0 in the generated USD correctly references
# link_base (the articulation root) rather than the inert "world" prim, which caused
# Newton to report 0 DOFs.
_URDF_WITH_GRIPPER_PATH = f"{_URDF_ROOT}/uf850_with_gripper_noworld.urdf"

##
# Standard PD config (arm only, no gripper)
##

U850_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=_URDF_PATH,
        fix_base=True,
        merge_fixed_joints=False,  # keep all links (link_base must remain as a prim)
        make_instanceable=True,
        joint_drive=_NO_DRIVE,     # 3.x: keep joints, drive stiffness/damping=0
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            # UF850 MoveIt SRDF "home": all arm joints at 0 rad
            "joint1": 0.0,
            "joint2": 0.0,
            "joint3": 0.0,
            "joint4": 0.0,
            "joint5": 0.0,
            "joint6": 0.0,
        },
    ),
    actuators={
        "arm_j123": ImplicitActuatorCfg(
            joint_names_expr=["joint[1-3]"],
            effort_limit=200.0,
            velocity_limit=math.pi,
            stiffness=400.0,
            damping=40.0,
        ),
        "arm_j4": ImplicitActuatorCfg(
            joint_names_expr=["joint4"],
            effort_limit=68.0,
            velocity_limit=math.pi,
            stiffness=200.0,
            damping=20.0,
        ),
        "arm_j56": ImplicitActuatorCfg(
            joint_names_expr=["joint[5-6]"],
            effort_limit=19.0,
            velocity_limit=math.pi,
            stiffness=80.0,
            damping=8.0,
        ),
    },
)

##
# High-PD arm-only config – stiffer tracking, recommended for IK-based control
##

U850_HIGH_PD_CFG = U850_CFG.copy()
U850_HIGH_PD_CFG.actuators["arm_j123"].stiffness = 800.0
U850_HIGH_PD_CFG.actuators["arm_j123"].damping = 80.0
U850_HIGH_PD_CFG.actuators["arm_j4"].stiffness = 400.0
U850_HIGH_PD_CFG.actuators["arm_j4"].damping = 40.0
U850_HIGH_PD_CFG.actuators["arm_j56"].stiffness = 160.0
U850_HIGH_PD_CFG.actuators["arm_j56"].damping = 16.0

##
# Arm + xArm gripper configs
##

U850_WITH_GRIPPER_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=_URDF_WITH_GRIPPER_PATH,
        fix_base=True,
        merge_fixed_joints=False,  # keep all links (link_base must remain as a prim)
        make_instanceable=True,
        joint_drive=_NO_DRIVE,     # 3.x: keep joints, drive stiffness/damping=0
        # activate_contact_sensors 对 URDF→USD 缓存资产无效，FSR 触觉改用夹爪关节代理
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            # UF850 MoveIt SRDF "home": all arm joints at 0 rad
            "joint1": 0.0,
            "joint2": 0.0,
            "joint3": 0.0,
            "joint4": 0.0,
            "joint5": 0.0,
            "joint6": 0.0,
            # xArm gripper open at reset
            "drive_joint": 0.0,
            "left_finger_joint": 0.0,
            "left_inner_knuckle_joint": 0.0,
            "right_outer_knuckle_joint": 0.0,
            "right_finger_joint": 0.0,
            "right_inner_knuckle_joint": 0.0,
        },
    ),
    actuators={
        "arm_j123": ImplicitActuatorCfg(
            joint_names_expr=["joint[1-3]"],
            effort_limit=200.0,
            velocity_limit=math.pi,
            stiffness=400.0,
            damping=40.0,
        ),
        "arm_j4": ImplicitActuatorCfg(
            joint_names_expr=["joint4"],
            effort_limit=68.0,
            velocity_limit=math.pi,
            stiffness=200.0,
            damping=20.0,
        ),
        "arm_j56": ImplicitActuatorCfg(
            joint_names_expr=["joint[5-6]"],
            effort_limit=19.0,
            velocity_limit=math.pi,
            stiffness=80.0,
            damping=8.0,
        ),
        # drive_joint + mimic joints, all driven in sync by BinaryJointPositionActionCfg.
        # effort_limit must be >> stiffness × target_pos to avoid torque saturation.
        "gripper": ImplicitActuatorCfg(
            joint_names_expr=[
                "drive_joint",
                "left_finger_joint",
                "left_inner_knuckle_joint",
                "right_outer_knuckle_joint",
                "right_finger_joint",
                "right_inner_knuckle_joint",
            ],
            effort_limit=200.0,
            velocity_limit=2.0,
            stiffness=800.0,
            damping=40.0,
        ),
    },
)

U850_HIGH_PD_WITH_GRIPPER_CFG = U850_WITH_GRIPPER_CFG.copy()
U850_HIGH_PD_WITH_GRIPPER_CFG.actuators["arm_j123"].stiffness = 800.0
U850_HIGH_PD_WITH_GRIPPER_CFG.actuators["arm_j123"].damping = 80.0
U850_HIGH_PD_WITH_GRIPPER_CFG.actuators["arm_j4"].stiffness = 400.0
U850_HIGH_PD_WITH_GRIPPER_CFG.actuators["arm_j4"].damping = 40.0
U850_HIGH_PD_WITH_GRIPPER_CFG.actuators["arm_j56"].stiffness = 160.0
U850_HIGH_PD_WITH_GRIPPER_CFG.actuators["arm_j56"].damping = 16.0
