"""Pick-and-place environment configuration for UF850 (Isaac Lab 3.x).

Scene layout:
    - U850 arm fixed at world origin
    - SeattleLabTable 与桌面对齐的物体 z≈0.05 m（env 内坐标，与官方 lift 里立方体
      ``pos_z=0.055`` 同量级）
    - Small cube / YCB fruit object on table (randomised xy on reset)
    - ``overhead_cam``、``third_person_cam`` 固定机位
    - ``wrist_d435i_cam``：D435i 等效 640×480 针孔、挂在 ``link_tcp`` 上随动

MDP structure (Manager-Based RL env):
    Scene    → U850TableSceneCfg
    Actions  → IK absolute pose (arm) + binary gripper
    Obs      → joint pos/vel, EE pose, object pose, last action
    Events   → reset arm + randomise object xy
    Rewards  → ee→obj distance, object lifted, object at goal
    Done     → time-out, object dropped off table

Key Isaac Lab 3.x differences vs 2.x:
    - Physics backend: Warp arrays require ``wp.to_torch()`` before PyTorch ops.
    - PhysxCfg is imported from ``isaaclab_physx.physics`` and assigned to
      ``self.sim.physics`` (instead of ``self.sim.physx.*`` attributes).
    - Camera API: unchanged.

GPU 显存紧张（PhysX ``mGpuContactPairsDev`` / ``CUDA out of memory``）时可设环境变量：

- ``U850_PHYSX_LOW_VRAM=1``：缩小 PhysX GPU 相关缓冲区（与官方 lift 同量级参数相比更保守）。
- ``U850_SIM_DEVICE=cpu``：物理在 CPU 上跑，把 GPU 留给渲染与策略（更慢但更省显存）。
"""

import os
from dataclasses import MISSING

from isaaclab_physx.physics import PhysxCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg, FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg, UsdFileCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from isaaclab_u850.utils.spawn_usd_fruit import spawn_usd_fruit_with_rigid

from . import mdp

# ──────────────────────────────────────────────────────────────────────────────
# Object asset selection (same env-var interface as Isaac Lab 2.x version)
# ──────────────────────────────────────────────────────────────────────────────

_YCB_FRUIT_TO_USD = {
    "apple": "013_apple.usd",
    "lemon": "014_lemon.usd",
    "peach": "015_peach.usd",
    "pear": "016_pear.usd",
    "orange": "017_orange.usd",
    "banana": "011_banana.usd",
    "strawberry": "012_strawberry.usd",
}

_SELECTED_FRUIT = os.environ.get("U850_YCB_FRUIT", "").strip().lower()
_USE_YCB_FRUIT = _SELECTED_FRUIT in _YCB_FRUIT_TO_USD
_SELECTED_FRUIT_USD = _YCB_FRUIT_TO_USD.get(_SELECTED_FRUIT, "013_apple.usd")
_YCB_ROOT = os.environ.get(
    "U850_YCB_ROOT",
    f"{ISAAC_NUCLEUS_DIR}/Props/YCB/Axis_Aligned_Physics",
).rstrip("/")
_OBJECT_USD_OVERRIDE = os.environ.get(
    "U850_OBJECT_USD",
    "",  # default: use YCB / sphere via flags below; set env for a custom .usd/.usdz
).strip()
# U850_OBJECT_SCALE: uniform scale applied on top of the base scale.
# Apple.usdz is Y-up, metersPerUnit=0.01, raw height ~1.04 m.
# 默认 0.00077 = 先前 0.077 的 1/100（可再用 U850_OBJECT_SCALE 细调；过大则设环境变量 U850_APPLE_BASE_SCALE）
_APPLE_BASE_SCALE = float(os.environ.get("U850_APPLE_BASE_SCALE", "0.00077"))
_OBJECT_SCALE = float(os.environ.get("U850_OBJECT_SCALE", "1.0"))
_OBJECT_MASS = float(os.environ.get("U850_OBJECT_MASS", "0.16"))
_APPLE_RADIUS = float(os.environ.get("U850_APPLE_RADIUS", "0.04")) * _OBJECT_SCALE
_FINAL_SCALE = _APPLE_BASE_SCALE * _OBJECT_SCALE

# Apple.usdz is Y-up; rotate +90° around X so Y → Z in Isaac Sim.
# 物体原点在桌上方 z=0.05 m（5 cm，与官方 Franka+Seattle 桌上 dex_cube 的 0.055 同量级）。
_APPLE_USD_ROT = (0.707, 0.0, 0.0, 0.707)  # (x,y,z,w)  +90° around X
_APPLE_USD_POS = (0.40, 0.0, 0.05)

##
# Scene
##


@configclass
class U850TableSceneCfg(InteractiveSceneCfg):
    """Scene with UF850 arm on a table."""

    # ── robot (filled by robot-specific cfg) ──────────────────────────────────
    robot: ArticulationCfg = MISSING

    # ── end-effector frame tracker (filled by robot-specific cfg) ─────────────
    ee_frame: FrameTransformerCfg = MISSING

    # ── target object (randomised on reset) ───────────────────────────────────
    object: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=_APPLE_USD_POS if _OBJECT_USD_OVERRIDE else (0.40, 0.0, _APPLE_RADIUS + 0.005),
            rot=_APPLE_USD_ROT if _OBJECT_USD_OVERRIDE else (0.0, 0.0, 0.0, 1.0),
        ),
        spawn=(
            UsdFileCfg(
                # default spawn_from_usd 只 modify 已有 RigidBodyAPI; ARKit/通用 usdz 无刚体
                func=spawn_usd_fruit_with_rigid,
                usd_path=_OBJECT_USD_OVERRIDE,
                scale=(_FINAL_SCALE, _FINAL_SCALE, _FINAL_SCALE),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=1,
                    max_angular_velocity=1000.0,
                    max_linear_velocity=1000.0,
                    max_depenetration_velocity=5.0,
                    disable_gravity=False,
                ),
                mass_props=sim_utils.MassPropertiesCfg(mass=_OBJECT_MASS),
                collision_props=sim_utils.CollisionPropertiesCfg(),
            )
            if _OBJECT_USD_OVERRIDE
            else UsdFileCfg(
                usd_path=f"{_YCB_ROOT}/{_SELECTED_FRUIT_USD}",
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=1,
                    max_angular_velocity=1000.0,
                    max_linear_velocity=1000.0,
                    max_depenetration_velocity=5.0,
                    disable_gravity=False,
                ),
                mass_props=sim_utils.MassPropertiesCfg(mass=0.04),
                collision_props=sim_utils.CollisionPropertiesCfg(),
            )
            if _USE_YCB_FRUIT
            else sim_utils.SphereCfg(
                # Red sphere as apple proxy. Radius controlled by U850_APPLE_RADIUS
                # (metres, default 0.04) scaled by U850_OBJECT_SCALE (default 1.0).
                radius=_APPLE_RADIUS,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=1,
                    max_angular_velocity=1000.0,
                    max_linear_velocity=1000.0,
                    max_depenetration_velocity=5.0,
                    disable_gravity=False,
                ),
                mass_props=sim_utils.MassPropertiesCfg(mass=_OBJECT_MASS),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.85, 0.1, 0.08),  # apple red
                    roughness=0.6,
                    metallic=0.0,
                ),
            )
        ),
    )

    # ── overhead camera ───────────────────────────────────────────────────────
    overhead_cam: CameraCfg = CameraCfg(
        prim_path="{ENV_REGEX_NS}/OverheadCam",
        update_period=0.033,  # ~30 Hz
        height=480,
        width=640,
        data_types=["rgb", "depth"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.1, 10.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(1.0, 0.0, 1.5),
            rot=(0.5696, -0.4156, 0.4156, -0.5696),  # looking down ~45° from front
            convention="world",
        ),
    )

    # 固定第三方机位 (perspective)：斜俯视工作区，头显主画面。
    # 调整方法：运行 python scripts/compute_cam_quat.py --eye X Y Z --target X Y Z
    # 粘贴输出的 rot= 和 pos= 即可；重启仿真生效。
    #
    # 参数说明：
    #   pos             相机世界坐标 (m)，调整位置
    #   rot (wxyz)      朝向四元数，用 compute_cam_quat.py 由 eye+target 自动算
    #   focal_length    越小视角越广(广角), 越大越窄(长焦)
    #   horizontal_aperture  水平孔径，配合 focal_length 决定 FOV
    third_person_cam: CameraCfg = CameraCfg(
        prim_path="{ENV_REGEX_NS}/ThirdPersonCam",
        update_period=0.033,
        height=480,
        width=640,
        data_types=["rgb", "depth"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=400.0,
            # front 默认视角（约 47° HFOV）
            horizontal_aperture=20.955,
            clipping_range=(0.1, 10.0),
        ),
        offset=CameraCfg.OffsetCfg(
            # 用户确认的 third_person_cam 变换：
            # translate=(2.1, 0.0, 0.3), rotateXYZ=(97.0, 89.0, -7.0)
            pos=(2.1, 0.0, 0.3),
            # 直接使用用户提供的 xformOp:orient (w, x, y, z)
            rot=(0.50378, 0.50484, 0.49618, 0.49512),
            convention="world",
        ),
    )

    # 腕部 RealSense D435i 等效（仿真中无实机传感器，用针孔+典型内参 640×480 近似）。
    # 父系为 xArm TCP 连杆 link_tcp，随末端运动；与 LeRobot ``observation.images.wrist`` 对应。
    wrist_d435i_cam: CameraCfg = CameraCfg(
        prim_path=(
            "{ENV_REGEX_NS}/Robot/Geometry/link_base/link1/link2/link3/link4/link5/"
            "link6/link_eef/xarm_gripper_base_link/link_tcp/d435i_color"
        ),
        width=640,
        height=480,
        update_period=0.0,
        data_types=["rgb", "depth"],
        spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
            intrinsic_matrix=[
                380.0, 0.0, 320.0, 0.0, 380.0, 240.0, 0.0, 0.0, 1.0
            ],
            width=640,
            height=480,
            clipping_range=(0.05, 2.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(0.0, 0.0, 0.045),
            rot=(0.0, 0.0, 0.0, 1.0),
            convention="ros",
        ),
    )

    # ── 夹爪 FSR 触觉 ────────────────────────────────────────────────────────
    # ContactSensorCfg 对 URDF→USD 缓存资产无法激活 PhysxContactReportAPI，
    # 触觉信号改在 teleop_sim_keyboard.py 的 _get_contact_tactile() 里
    # 用夹爪关节位置差值估算，输出形状 (5,16,16) 与真实 FSR 格式一致。

    # ── table ─────────────────────────────────────────────────────────────────
    # SeattleLabTable 与全仓库 lift/stack 等任务一致 (0.5,0,0)+绕 Z 转 90°。桌面在 env
    # 坐标里取物块高度 z≈0.05~0.055 m（与 isaaclab_tasks Franka dex_cube 相同量级）。
    table: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(0.5, 0.0, 0.0),
            rot=(0.0, 0.0, 0.707, 0.707),  # (x,y,z,w) 90° around Z
        ),
        spawn=UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/SeattleLabTable/table_instanceable.usd"
        ),
    )

    # ── ground plane ──────────────────────────────────────────────────────────
    plane: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -1.05)),
        spawn=GroundPlaneCfg(),
    )

    # ── dome light ────────────────────────────────────────────────────────────
    light: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0),
    )


##
# Actions
##


@configclass
class ActionsCfg:
    """Action spec – filled by robot-specific cfg."""

    arm_action: mdp.DifferentialInverseKinematicsActionCfg = MISSING
    gripper_action: mdp.JointPositionActionCfg = MISSING


##
# Observations
##


@configclass
class ObservationsCfg:
    """Observations for the policy."""

    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        ee_pos_w = ObsTerm(
            func=mdp.body_pose_w,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=["xarm_gripper_base_link"])},
        )
        object_pos_w = ObsTerm(
            func=mdp.root_pos_w,
            params={"asset_cfg": SceneEntityCfg("object")},
        )
        object_quat_w = ObsTerm(
            func=mdp.root_quat_w,
            params={"asset_cfg": SceneEntityCfg("object")},
        )
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


##
# Events
##


@configclass
class EventCfg:
    """Reset and randomisation events."""

    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")

    reset_object_position = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x":   (-0.12, 0.12),           # ±12 cm，苹果 x ∈ [0.28, 0.52] m
                "y":   (-0.15, 0.15),           # ±15 cm，苹果 y ∈ [-0.15, 0.15] m
                "z":   (0.0,   0.0),            # Z 固定（桌面高度不变）
                "yaw": (-3.14159, 3.14159),     # 绕 Z 轴 ±180°，朝向完全随机
            },
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object", body_names="Object"),
        },
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (-0.05, 0.05),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )


##
# Rewards
##


@configclass
class RewardsCfg:
    """Shaped rewards for pick-and-place."""

    reaching_object = RewTerm(
        func=mdp.object_ee_distance,
        params={"std": 0.1},
        weight=1.0,
    )
    lifting_object = RewTerm(
        func=mdp.object_is_lifted,
        # 高于桌面约 0.1 m 才算 “抬起”，避免 z≈0.05 的初始位姿立刻满足高度条件
        params={"minimal_height": 0.10},
        weight=10.0,
    )
    object_goal_xy = RewTerm(
        func=mdp.object_goal_xy_distance,
        params={"goal_pos": (0.50, 0.05), "std": 0.15},
        weight=8.0,
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-4)
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        params={"asset_cfg": SceneEntityCfg("robot")},
        weight=-1e-4,
    )


##
# Terminations
##


@configclass
class TerminationsCfg:
    """Episode termination conditions."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    object_dropped = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={
            "minimum_height": -0.05,
            "asset_cfg": SceneEntityCfg("object"),
        },
    )

    task_success = DoneTerm(
        func=mdp.object_reached_goal_fixed,
        params={
            "goal_pos": (0.50, 0.05, 0.05),
            "threshold": 0.06,
            "asset_cfg": SceneEntityCfg("object"),
        },
    )


##
# Top-level env cfg
##


@configclass
class PickPlaceEnvCfg(ManagerBasedRLEnvCfg):
    """Base pick-and-place env for UF850 (robot config filled by subclass)."""

    scene: U850TableSceneCfg = U850TableSceneCfg(num_envs=1, env_spacing=3.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self):
        self.decimation = 2           # policy at 50 Hz (sim at 100 Hz)
        self.episode_length_s = 20.0  # generous for teleoperation episodes
        self.sim.dt = 0.01            # 100 Hz physics

        self.sim.render_interval = self.decimation

        sim_dev = os.environ.get("U850_SIM_DEVICE", "").strip().lower()
        if sim_dev in ("cpu", "cuda:0", "cuda:1", "cuda"):
            self.sim.device = sim_dev if sim_dev != "cuda" else "cuda:0"

        # Isaac Lab 3.x: physx settings go through PhysxCfg object（与 isaaclab_tasks lift 默认一致）
        low_vram = os.environ.get("U850_PHYSX_LOW_VRAM", "").strip() in ("1", "true", "yes", "on")
        if low_vram:
            # 显存不足时缩小 GPU 侧预留（仍须满足单臂+桌面+物体场景的最低需求）
            self.sim.physics = PhysxCfg(
                bounce_threshold_velocity=0.01,
                gpu_found_lost_pairs_capacity=2**19,
                gpu_found_lost_aggregate_pairs_capacity=2**22,
                gpu_total_aggregate_pairs_capacity=2**19,
                gpu_max_rigid_contact_count=2**20,
                gpu_max_rigid_patch_count=5 * 2**14,
                gpu_collision_stack_size=2**24,
                gpu_heap_capacity=2**24,
                gpu_temp_buffer_capacity=2**22,
                friction_correlation_distance=0.00625,
            )
        else:
            self.sim.physics = PhysxCfg(
                bounce_threshold_velocity=0.01,
                gpu_found_lost_aggregate_pairs_capacity=1024 * 1024 * 4,
                gpu_total_aggregate_pairs_capacity=16 * 1024,
                friction_correlation_distance=0.00625,
            )
