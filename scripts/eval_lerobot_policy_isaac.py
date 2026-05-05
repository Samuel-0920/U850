#!/usr/bin/env python3
"""
在 Isaac Lab 中验证已训练的 LeRobot 策略（与数据采集脚本约定的观测 / 动作键一致）。

需要与训练数据一致：
  - 同一数据集根目录（用于 ``meta/stats.json`` 归一化）
  - 同一任务注册名、相机名（third_person_cam / wrist_d435i_cam）
  - 动作 8D：pos(3)+quat_wxyz(4)+gripper

用法：先 ``conda activate <你的 Isaac conda 环境>``，再在 **Isaac Lab 安装根目录**执行 ``isaaclab.sh``::

    conda activate env_isaaclab3
    cd $ISAACLAB_ROOT
    export U850_PHYSX_LOW_VRAM=1
    ./isaaclab.sh -p /path/to/U850/scripts/eval_lerobot_policy_isaac.py \\
        --sim_cpu_physics --gfx_headless --record_video_dir /tmp/u850_eval_videos \\
        --policy_path /path/to/pretrained_model \\
        --dataset_root /path/to/lerobot_dataset \\
        --task Isaac-U850-PickPlace-IK-Abs-v0 \\
        --n_episodes 1 --max_steps 400

或使用环境变量 ``U850_EVAL_POLICY_PATH`` / ``U850_EVAL_DATASET_ROOT`` 代替 ``--policy_path`` / ``--dataset_root``。

``--record_video_dir``：默认**关闭** Kit 主视窗（``visualizer=none``），每 episode 存 ``eval_ep000.mp4``（third_person | wrist 并排），并默认把相机改为 **320×240、仅 rgb**（可用 ``--eval_cam_w`` / ``--eval_cam_h`` 覆盖）。**余显存且想同时看 Omni 窗口时**加 ``--kit_window``，会重新打开 RTX 主视窗（仍可录像）。**未传 ``--policy_device`` 时**：只要开启 **Kit 主视窗**（默认 ``visualizer=kit``）或使用了 ``--record_video_dir``，脚本会将 **策略默认放在 CPU** 上加载/推理，避免与同一进程内的 Isaac/Vulkan 抢显存导致 ``safetensors`` **CUDA OOM**；需要 GPU 推理时再显式 ``--policy_device cuda:0``。

**排查 mp4 假影时**可改用 ``--save_cam_png_dir /path``：把两路相机 **直接写 PNG**（不经并排缩放与 VideoWriter），再对照 mp4 判断问题在渲染还是在编码。

``--sim_cpu_physics`` + ``--gfx_headless``：GPU 上仍有 vLLM 等大进程时的推荐组合（CPU 物理 + 无 Kit RTX 主视窗，避免 Vulkan OOM）。**显存充足、想开主视窗**时：不要加 ``--gfx_headless``，若同时用了 ``--record_video_dir`` 则再加 ``--kit_window``。

等价写法：``--viz none`` 代替 ``--gfx_headless``；可再加 ``--rendering_mode performance``。

独占 GPU、要看 Omni 窗口时可去掉 ``--gfx_headless`` / ``--sim_cpu_physics``（显存需充足）。

``--policy_path`` / ``--dataset_root`` **无仓库内默认路径**（避免泄露本机目录）；必须通过参数或上述环境变量传入。

**依赖策略（env_isaaclab3，务必遵守）**

- **不要**在该环境中执行 ``pip install -e .../third_party/lerobot``：会按 LeRobot 全量依赖改写 ``numpy`` / ``packaging`` / ``click`` 等，与 **Isaac Sim / isaacsim-kernel** 钉死的版本冲突。
- 本脚本会在运行时把本仓库 ``third_party/lerobot/src``（若存在）插入 ``sys.path``；也可用环境变量 ``LEROBOT_SRC`` 指向含 ``src`` 的 LeRobot 源码树。
- **一次性**在 ``env_isaaclab3`` 中补推理依赖时，**务必**避免让 ``transformers`` 顺带升级 ``click``（``typer`` 会拉 ``click>=8.2``，与 ``isaacsim-kernel`` 的 ``click==8.1.7`` 冲突）。推荐::

    pip install "transformers==5.3.0" --no-deps
    pip install "click==8.1.7"

  ``huggingface-hub`` 若已是 ``1.x`` 可不动；``diffusers`` / ``accelerate`` 已满足则不必重装。

  说明：``isaaclab`` 元数据可能仍写 ``transformers==4.57.6``，pip 会报 **冲突警告**；以 **Kit 与 eval 能否跑通** 为准。若必须严格对齐 IsaacLab 官方 pin，只能另开环境做策略评测。

PhysX **GPU 显存不足**（如 ``PxgCudaDeviceMemoryAllocator failed``、回退 CPU 后仍无 physics scene）时：先 **腾出 GPU**（停 Docker vLLM 等），或加 ``--sim_cpu_physics`` / ``export U850_SIM_DEVICE=cpu``，让**物理从开头就在 CPU**，避免先失败后处于坏状态。

本脚本默认 ``visualizer=kit`` 会开 **Omni Kit + RTX 视窗**；与同卡大进程共存时易出现 **Vulkan ``ERROR_OUT_OF_DEVICE_MEMORY``**（与 PhysX 是否 CPU 无关）。此时请加 ``--gfx_headless``（等效 ``--viz none``），仍保留 ``enable_cameras`` 做传感器渲染；或命令行显式 ``--viz none --rendering_mode performance``。

其它：
  - 若训练时 ``use_precomputed_clip_vision=true``，推理仍走 **在线 RGB → CLIP**（与 ``ObservationEncoder.encode`` 分支一致），
    需本机可加载 ``config.json`` 中的 ``vision_encoder_name`` / ``text_encoder_name``。
  - 若训练已改为 ``use_precomputed_clip_vision=false``（在线 CLIP），则与仿真评估 **同一条视觉分支**。
  - 成功率依赖环境 ``infos``；若无显式字段，仅打印步数与终止原因。
  - **Kit 主窗黑屏**：见脚本内 ``_print_kit_black_screen_checklist`` 打印的逐项排查；常见原因含 **performance 渲染模式 + 小视口/DLSS**、**主视口绑到场景相机 prim 与 RTX 管线不兼容** 等。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

try:
    import warp as _wp_runtime_check  # noqa: F401
except ModuleNotFoundError:
    import os

    conda = os.environ.get("CONDA_DEFAULT_ENV", "")
    prefix = os.environ.get("CONDA_PREFIX", "")
    print(
        "\n[错误] 当前 Python 里没有 `warp`。\n"
        "  `isaaclab.sh` 在已激活 conda 时会使用 `$CONDA_PREFIX/bin/python`。\n"
        "  若在 (base) 下运行，会得到 miniconda 的 base，通常没有 Isaac/warp。\n\n"
        "  请先:  conda activate env_isaaclab3\n"
        "  再:    cd ~/IsaacLab3 && ./isaaclab.sh -p .../eval_lerobot_policy_isaac.py ...\n\n"
        f"  当前: CONDA_DEFAULT_ENV={conda!r} CONDA_PREFIX={prefix!r}\n",
        flush=True,
    )
    sys.exit(1)

import gymnasium as gym
from isaaclab.app import AppLauncher

_DEFAULT_POLICY = os.environ.get("U850_EVAL_POLICY_PATH", "")
_DEFAULT_DATASET = os.environ.get("U850_EVAL_DATASET_ROOT", "")

parser = argparse.ArgumentParser(
    description="Isaac UF850：加载 LeRobot checkpoint 做闭环验证（勿在 Isaac env 内 pip install -e lerobot；见文件头）。",
)
parser.add_argument(
    "--policy_path",
    type=str,
    default=_DEFAULT_POLICY,
    help=f"含 config.json / model.safetensors 的 pretrained_model 目录（默认: {_DEFAULT_POLICY}）",
)
parser.add_argument(
    "--dataset_root",
    type=str,
    default=_DEFAULT_DATASET,
    help=f"训练用的 LeRobot 数据集根，须与训练时一致（默认: {_DEFAULT_DATASET}）",
)
parser.add_argument(
    "--task",
    type=str,
    default="Isaac-U850-PickPlace-IK-Abs-v0",
    help="gym 注册的任务名",
)
parser.add_argument("--task_desc", type=str, default="pick the apple and place it on the plate")
parser.add_argument("--n_episodes", type=int, default=3)
parser.add_argument("--max_steps", type=int, default=800, help="单 episode 最大策略步数")
parser.add_argument("--step_hz", type=float, default=30.0, help="控制循环目标频率（sleep 用）")
parser.add_argument(
    "--policy_device",
    type=str,
    default=None,
    help="覆盖策略推理 device（如 cuda:0）；默认用 checkpoint 的 config。勿用 --device，该名由 Isaac AppLauncher 保留。"
    "与 --record_video_dir 联用时若省略本参数，脚本会强制 cpu 策略以免加载权重时 CUDA OOM。",
)
parser.add_argument(
    "--sim_cpu_physics",
    action="store_true",
    help="CPU 物理：设置 U850_SIM_DEVICE=cpu，且 parse_env_cfg 传 device=cpu（否则会被 AppLauncher 的 cuda 覆盖）。",
)
parser.add_argument(
    "--gfx_headless",
    action="store_true",
    help="关闭 Kit 主视窗（设为 --viz none），用 Isaac Lab 的 headless+rendering 体验；省 Vulkan 显存，与 --sim_cpu_physics 同用时常必要。",
)
parser.add_argument(
    "--kit_window",
    action="store_true",
    help="打开 Omni Kit RTX 主视窗（visualizer=kit）。显存充足时使用；"
    "覆盖 --gfx_headless 与 --record_video_dir 对 visualizer=none 的设置（可同时录像）。",
)
parser.add_argument(
    "--record_video_dir",
    type=str,
    default=None,
    help="每 episode 保存 third_person|wrist 并排 mp4；默认 visualizer=none；加 --kit_window 可同时打开 Kit 主视窗。"
    "默认传感器 320×240 仅 rgb。未传 --policy_device 时策略默认 CPU，避免与同卡大进程抢 CUDA 导致 safetensors 加载 OOM。",
)
parser.add_argument(
    "--record_layout",
    type=str,
    default="hstack",
    choices=("hstack", "front", "wrist"),
    help="录像构图：hstack=第三人称|腕并排；front / wrist=仅一路并加宽，便于排错。",
)
parser.add_argument(
    "--debug_cam",
    action="store_true",
    help="每个相机仅首次打印 rgb 的 shape/dtype/min/max/mean（排查白屏/竖线：确认是否为 NHWC、缓冲是否全 0 或未写完）。",
)
parser.add_argument(
    "--save_cam_png_dir",
    type=str,
    default=None,
    help="与 mp4 无关的验证：将 third_person / wrist 的 BGR 帧直接写 PNG + meta.json（可区分「渲染/张量异常」与「VideoWriter/拼接异常」）。"
    "未同时指定 --eval_cam_w/h 且无 --record_video_dir 时，脚本会为传感器默认 640×480。",
)
parser.add_argument(
    "--save_cam_png_every",
    type=int,
    default=0,
    help="配合 --save_cam_png_dir：0=仅写 reset 后 init 与「第一次 env.step 之后」各一张；"
    "N>0 时每 N 次 env.step 后再写一张（磁盘增长快，慎用）。",
)
parser.add_argument(
    "--eval_cam_w",
    type=int,
    default=0,
    help="创建 env 前覆盖场景相机宽；0=不改。使用 Kit 主视窗且为 0 时脚本会默认 320（省 Vulkan 显存）。",
)
parser.add_argument(
    "--eval_cam_h",
    type=int,
    default=0,
    help="创建 env 前覆盖场景相机高；0=不改。使用 Kit 主视窗且为 0 时脚本会默认 240。",
)
parser.add_argument(
    "--trace_log",
    type=str,
    default=None,
    help="每 episode 写 CSV（与采集对齐的轨迹）：ee、策略原始 8D、裁剪后末端目标、夹爪 cmd、苹果根位置。"
    "实际路径为 <stem>_ep00<suffix>（多 episode 递增）。",
)
parser.add_argument(
    "--trace_print_every",
    type=int,
    default=0,
    help="每 N 步在终端打印一行 ee / raw action / g_cmd / 苹果位置；0=关闭。",
)
parser.add_argument(
    "--eval_seed",
    type=int,
    default=None,
    help="可复现随机：写入 Isaac ManagerBasedEnvCfg.seed（消除初始化时 Seed not set 警告），并传给 "
    "env.reset(seed=eval_seed+ep)。含物体复位随机化等。便于与 --step_hz 做 A/B。",
)
parser.add_argument(
    "--eval_kit_usd_fix_third_person",
    action="store_true",
    help="有 Kit 主窗时仍对 ThirdPersonCam 做 USD ClearXform+位姿直写，再 Persp+eye。"
    "默认关闭（无此 flag 时用 Persp+eye，或加 --eval_kit_viewport_bind_third_person 绑 prim）。"
    "无 Kit（headless）时始终执行 USD 修正以保证策略 third_person 与采集一致。",
)
parser.add_argument(
    "--eval_kit_viewport_bind_third_person",
    action="store_true",
    help="Kit reset 后主视口强制绑到 /World/envs/env_0/ThirdPersonCam（调试用）。"
    "默认用 Persp+eye；若你机子上 Persp 黑而绑 prim 正常，可加本参数。",
)
# Isaac AppLauncher 不把这两项写进 argparse，但会传给 SimulationApp；此处补上以便与官方教程一致。
parser.add_argument(
    "--window_width",
    type=int,
    default=argparse.SUPPRESS,
    help="Omni Kit 窗口宽度（像素），交给 SimulationApp；不传则沿用 Isaac 默认。",
)
parser.add_argument(
    "--window_height",
    type=int,
    default=argparse.SUPPRESS,
    help="Omni Kit 窗口高度（像素），交给 SimulationApp；不传则沿用 Isaac 默认。",
)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(enable_cameras=True, headless=False, visualizer=["kit"])
args = parser.parse_args()

if not str(args.policy_path).strip():
    parser.error(
        "必须提供 --policy_path，或事先设置环境变量 U850_EVAL_POLICY_PATH（指向含 config.json / model.safetensors 的 pretrained_model 目录）。"
    )
if not str(args.dataset_root).strip():
    parser.error(
        "必须提供 --dataset_root，或事先设置环境变量 U850_EVAL_DATASET_ROOT（须与训练时 LeRobot 数据集根目录一致）。"
    )

if args.record_video_dir:
    if not getattr(args, "kit_window", False):
        args.visualizer = ["none"]
    if args.eval_cam_w <= 0:
        args.eval_cam_w = 320
    if args.eval_cam_h <= 0:
        args.eval_cam_h = 240
    _vw = "visualizer=none（省 Vulkan）"
    if getattr(args, "kit_window", False):
        _vw = "visualizer=kit（与 --kit_window 同时开主视窗）"
    print(
        f"[eval] --record_video_dir={args.record_video_dir!r}：{_vw}；"
        f"传感器将改为 {args.eval_cam_w}x{args.eval_cam_h}（仅 rgb），每 episode 写 mp4。",
        flush=True,
    )

if getattr(args, "save_cam_png_dir", None) and not args.record_video_dir:
    if args.eval_cam_w <= 0 and args.eval_cam_h <= 0:
        args.eval_cam_w, args.eval_cam_h = 640, 480
        print(
            f"[eval] --save_cam_png_dir 且未使用 --record_video_dir / 未显式 --eval_cam_w/h："
            f"已默认场景相机 {args.eval_cam_w}x{args.eval_cam_h}。",
            flush=True,
        )

if args.gfx_headless:
    args.visualizer = ["none"]
    if not args.record_video_dir:
        print(
            "[eval] --gfx_headless：已关闭 Kit 主窗口（visualizer=none），传感器相机仍启用。",
            flush=True,
        )

if getattr(args, "kit_window", False):
    args.visualizer = ["kit"]
    args.headless = False
    print(
        "[eval] --kit_window：已启用 Omni Kit 主视窗（visualizer=kit）；"
        "若仍显存不足可去掉本参数并改用 --gfx_headless。",
        flush=True,
    )

if "--headless" not in sys.argv and getattr(args, "headless", False):
    args.headless = False

# Kit 主视窗 + 全分辨率观测相机时，Vulkan/NGX 易 ERROR_OUT_OF_DEVICE_MEMORY（与 PhysX 是否 CPU 无关）。
_viz_final = getattr(args, "visualizer", None)
_kit_gui = isinstance(_viz_final, list) and len(_viz_final) > 0 and str(_viz_final[0]).lower() == "kit"
if _kit_gui and args.eval_cam_w <= 0 and args.eval_cam_h <= 0:
    args.eval_cam_w = 320
    args.eval_cam_h = 240
    print(
        "[eval] Kit 主视窗：已将观测相机默认降为 320×240（仅 rgb）以减轻 Vulkan 纹理与 NGX 显存；"
        "需与训练一致 640×480 时请显式传入 --eval_cam_w 640 --eval_cam_h 480（显存吃紧时仍可能报图形 OOM）。",
        flush=True,
    )
if _kit_gui and "--rendering_mode" not in sys.argv:
    # performance 常压低视口内部分辨率，易触发 DLSS「输入 <300px」类警告并与主视口黑屏相关；默认用 balanced。
    args.rendering_mode = "balanced"
    print(
        "[eval] Kit 主视窗：未指定 --rendering_mode，已设为 balanced（避免 performance 下过小渲染缓冲 + DLSS 异常）。"
        " 若显存吃紧可显式加 --rendering_mode performance；主视口仍黑可试 quality。",
        flush=True,
    )

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import time

import isaaclab_tasks  # noqa: F401
import warp as wp  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lerobot_state_utils import build_state_16d

# ── 与 teleop_sim_keyboard 对齐：工作区与相机 / IK 动作（勿改语义）────────────
WORKSPACE = {
    "x": (0.10, 0.85),
    "y": (-0.50, 0.50),
    "z": (0.02, 0.78),
}


def _new_episode_exec_diag() -> dict:
    """执行层诊断累加器：区分「策略意图 / workspace 裁剪 / 末端跟随 / 接近物体」。"""
    return {
        "steps": 0,
        "min_ee_z": float("inf"),
        "max_ee_z": float("-inf"),
        "min_cmd_z": float("inf"),
        "max_cmd_z": float("-inf"),
        "min_raw_z": float("inf"),
        "max_raw_z": float("-inf"),
        "sum_dz_cmd_minus_ee": 0.0,
        "min_dz_cmd_minus_ee": float("inf"),
        "max_dz_cmd_minus_ee": float("-inf"),
        "sum_abs_dz": 0.0,
        "min_dxy_obj": float("inf"),
        "clip_x_lo": 0,
        "clip_x_hi": 0,
        "clip_y_lo": 0,
        "clip_y_hi": 0,
        "clip_z_lo": 0,
        "clip_z_hi": 0,
        "steps_raw_below_ee_z": 0,
        "min_g_cmd": float("inf"),
        "max_g_meas": float("-inf"),
    }


def _print_episode_exec_diagnostics(
    ep_display: int,
    diag: dict,
    *,
    exit_reason: str,
    workspace: dict[str, tuple[float, float]] | None = None,
) -> None:
    ws = workspace or WORKSPACE
    n = int(diag["steps"])
    if n <= 0:
        print(f"[eval][diag] episode {ep_display}: 无步数 ({exit_reason})", flush=True)
        return
    mean_dz = float(diag["sum_dz_cmd_minus_ee"]) / n
    mean_abs = float(diag["sum_abs_dz"]) / n
    frac_want_down = float(diag["steps_raw_below_ee_z"]) / n
    print(
        f"\n[eval][diag] episode {ep_display} 结束原因: {exit_reason}\n"
        f"  步数={n}  WORKSPACE z∈[{ws['z'][0]:.3f},{ws['z'][1]:.3f}] m\n"
        f"  ee_z: min={diag['min_ee_z']:.4f} max={diag['max_ee_z']:.4f}\n"
        f"  策略 raw_cmd_z: min={diag['min_raw_z']:.4f} max={diag['max_raw_z']:.4f}\n"
        f"  裁剪后 cmd_z: min={diag['min_cmd_z']:.4f} max={diag['max_cmd_z']:.4f}\n"
        f"  (cmd_z−ee_z): mean={mean_dz:.5f} m  mean|·|={mean_abs:.5f} m"
        f"  range=[{diag['min_dz_cmd_minus_ee']:.5f},{diag['max_dz_cmd_minus_ee']:.5f}]\n"
        f"    → 负值多表示指令目标低于当前末端（希望下探）；全程接近 0 表示几乎不要求相对下探。\n"
        f"  策略 raw_z < ee_z 的步占比（意图下探）: {frac_want_down*100:.1f}%\n"
        f"  workspace 裁剪次数  "
        f"x_lo={diag['clip_x_lo']} x_hi={diag['clip_x_hi']} "
        f"y_lo={diag['clip_y_lo']} y_hi={diag['clip_y_hi']} "
        f"z_lo={diag['clip_z_lo']} z_hi={diag['clip_z_hi']}\n"
        f"  与物体 XY 最小水平距离 d_xy_obj min="
        f"{(diag['min_dxy_obj'] if diag['min_dxy_obj'] < float('inf') else float('nan')):.5f} m\n"
        f"  g_cmd min={diag['min_g_cmd']:.4f}（小≈闭合意图） g_meas max={diag['max_g_meas']:.4f}\n",
        flush=True,
    )


def _fix_third_person_cam_transform(num_envs: int = 1) -> None:
    """与 ``teleop_sim_keyboard`` 采集键盘数据时一致：USD 直写 ThirdPersonCam 位姿。

    绕开 ``CameraCfg.OffsetCfg`` 的 ``convention=world`` 转换，使 **传感器** ``third_person_cam``
    与数据集 ``observation.images.front`` 几何一致。

    注意：在本机 Isaac 版本上，对该 prim 做过 ``ClearXformOpOrder`` 后，Kit/Hydra 常出现 **主视口黑屏**
    （无论再把主视口绑到 ThirdPersonCam 还是改用 Persp+eye/target 都可能仍黑）。
    **有 Kit 主窗时 eval 默认不再调用本函数**（见 ``--eval_kit_usd_fix_third_person``）；无 Kit 时仍调用以保证
    策略用 ``third_person`` 与采集几何一致。
    """
    try:
        import omni.usd
        from pxr import Gf, UsdGeom

        stage = omni.usd.get_context().get_stage()
        if stage is None:
            print("[eval][视角] stage 为空，跳过 ThirdPersonCam 强制变换", flush=True)
            return

        _T = (2.1, 0.0, 0.3)
        _W, _QX, _QY, _QZ = (0.50378, 0.50484, 0.49618, 0.49512)

        for env_idx in range(num_envs):
            cam_path = f"/World/envs/env_{env_idx}/ThirdPersonCam"
            prim = stage.GetPrimAtPath(cam_path)
            if not prim.IsValid():
                print(f"[eval][视角] prim 不存在: {cam_path}", flush=True)
                continue

            xformable = UsdGeom.Xformable(prim)
            xformable.ClearXformOpOrder()

            t_op = xformable.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
            t_op.Set(Gf.Vec3d(*_T))

            q_op = xformable.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
            q_op.Set(Gf.Quatd(_W, _QX, _QY, _QZ))

            print(
                f"[eval][视角] ThirdPersonCam (env_{env_idx}) 已与采集对齐 "
                f"pos={_T} quat(wxyz)=({_W},{_QX},{_QY},{_QZ})",
                flush=True,
            )

        prim0 = stage.GetPrimAtPath("/World/envs/env_0/ThirdPersonCam")
        if prim0.IsValid():
            xf = UsdGeom.Xformable(prim0)
            ops = {op.GetOpName(): op for op in xf.GetOrderedXformOps()}
            t_val = ops.get("xformOp:translate")
            q_val = ops.get("xformOp:orient")
            print(
                f"[eval][视角] 读回验证 translate={t_val.Get() if t_val else 'N/A'}  "
                f"orient={q_val.Get() if q_val else 'N/A'}",
                flush=True,
            )

    except Exception as e:
        print(f"[eval][视角] ThirdPersonCam 强制变换失败: {e}", flush=True)


def _bind_kit_viewport_to_third_person_cam(env_namespace: str = "/World/envs/env_0") -> None:
    """将 Omni Kit 主视口相机对准场景里的 ThirdPersonCam。

    新版 Isaac Sim 已移除 ``omni.kit.viewport.utility.set_active_viewport_camera_path``，
    使用 ``isaacsim.core.utils.viewports.set_active_viewport_camera`` 或
    ``get_active_viewport().camera_path``。
    """
    cam_path = f"{env_namespace.rstrip('/')}/ThirdPersonCam"
    errs: list[str] = []

    try:
        from isaacsim.core.utils.viewports import set_active_viewport_camera

        set_active_viewport_camera(cam_path)
    except Exception as e1:
        errs.append(f"set_active_viewport_camera: {e1!r}")
        try:
            from omni.kit.viewport.utility import get_active_viewport

            viewport = get_active_viewport()
            if viewport is None:
                raise RuntimeError("get_active_viewport() 返回 None")
            viewport.camera_path = cam_path
        except Exception as e2:
            errs.append(f"viewport.camera_path: {e2!r}")
            try:
                import omni.kit.viewport.utility as vp_utils

                if not hasattr(vp_utils, "set_active_viewport_camera_path"):
                    raise AttributeError("no set_active_viewport_camera_path") from e2
                viewport = vp_utils.get_active_viewport()
                try:
                    vp_utils.set_active_viewport_camera_path(cam_path, viewport_api=viewport)
                except TypeError:
                    vp_utils.set_active_viewport_camera_path(cam_path)
            except Exception as e3:
                errs.append(f"legacy vp_utils: {e3!r}")
                print(
                    "[eval][视角] 绑定 ThirdPersonCam 失败（主窗可能仍黑）。尝试过:\n  "
                    + "\n  ".join(errs),
                    flush=True,
                )
                return

    if not getattr(_bind_kit_viewport_to_third_person_cam, "_logged_ok", False):
        print(f"[eval][视角] 主视口已绑定 {cam_path}", flush=True)
        _bind_kit_viewport_to_third_person_cam._logged_ok = True  # type: ignore[attr-defined]


def _set_kit_main_viewport_persp_like_dataset_front() -> None:
    """Kit 主视口：用默认 ``/OmniverseKit_Persp`` + eye/target，几何对齐采集用 ThirdPerson 机位。

    避免 ``viewport.camera_path = .../ThirdPersonCam``：该 prim 经 ``_fix_third_person_cam_transform``
    的 USD 改写后，在本机 Kit/Hydra 上易导致 **主视口全黑**；传感器仍走 ``ThirdPersonCam`` 不受影响。
    """
    eye = (2.1, 0.0, 0.3)
    # 与第三人称斜视一致：从 (2.1,0,0.3) 看向工作区 / 桌面中心一带（与 apple 随机范围相容）
    target = (0.42, 0.0, 0.10)
    try:
        from omni.kit.viewport.utility import get_active_viewport

        import isaacsim.core.utils.viewports as isaacsim_viewports

        vp = get_active_viewport()
        if vp is None:
            raise RuntimeError("get_active_viewport() 返回 None")
        isaacsim_viewports.set_camera_view(
            eye=list(eye),
            target=list(target),
            camera_prim_path="/OmniverseKit_Persp",
            viewport_api=vp,
        )
        print(
            f"[eval][视角] 主视口 Persp eye={eye} target={target}（与采集 ThirdPerson 位一致，未挂 ThirdPersonCam）",
            flush=True,
        )
    except Exception as e:
        print(f"[eval][视角] Persp set_camera_view 失败，回退绑定 ThirdPersonCam: {e}", flush=True)
        _bind_kit_viewport_to_third_person_cam()


def _pump_kit_viewport_render(env, n: int = 2) -> None:
    """reset / 改相机后泵几帧渲染，便于 Hydra/视口跟上。"""
    try:
        for _ in range(max(1, n)):
            env.sim.render()
    except Exception:
        pass


def _pump_headless_rtx(env, n: int = 6) -> None:
    """无 Kit 主窗时：headless RTX 传感器在 reset 后可能尚未写满首帧，多读几帧减轻撕裂/空白。"""
    try:
        for _ in range(max(1, n)):
            env.sim.render()
    except Exception:
        pass


def _print_kit_black_screen_checklist() -> None:
    """首次开 Kit 时打印：主视口全黑时的可能原因与建议验证顺序。"""
    if getattr(_print_kit_black_screen_checklist, "_done", False):
        return
    _print_kit_black_screen_checklist._done = True  # type: ignore[attr-defined]
    print(
        "\n[eval][Kit 黑屏排查] 下列逐项验证（与 --trace_log / --sim_cpu_physics 无必然关系）：\n"
        "  1) 渲染模式：若日志有 DLSS「输入分辨率 <300」类警告，避免默认 performance；"
        "本脚本已对 Kit 默认 balanced。可试: --rendering_mode quality\n"
        "  2) 主视口相机：场景 ThirdPersonCam 常为传感器/Replicator 用 prim，绑到主视口可能全黑；"
        "默认已改为 Persp + eye/target（未加 --eval_kit_usd_fix_third_person 时）。\n"
        "  3) Kit 窗口过小：放大视口或加大启动分辨率，例如追加: "
        "--window_width 1280 --window_height 720\n"
        "  4) 显存/Vulkan：nvidia-smi 是否有其它大进程；对比 --gfx_headless（无主窗）+ "
        "--record_video_dir 看 mp4 是否有画面，以区分「仅主视口」与「整段仿真不渲染」。\n"
        "  5) USD 改写 ThirdPersonCam：若曾加 --eval_kit_usd_fix_third_person，ClearXform 后可能整窗异常；"
        "去掉该参数并重开进程。\n"
        "  6) omni.physx.tensors / kinematic bodies 报错：一般不直接导致视口黑，但若物理 scene 异常可先去掉 "
        "--sim_cpu_physics 试 GPU 物理（显存允许时）。\n"
        "  7) 远程桌面 / Wayland / 多 GPU：偶发 Vulkan 合成问题，试本机直连显示器或指定 --active_gpu。\n"
        "  8) 区分「视口黑但菜单有」与「整窗无响应」：前者多为相机/RTX；后者多为卡死或 GPU reset。\n",
        flush=True,
    )


def _apply_eval_camera_resolution(env_cfg, width: int, height: int) -> None:
    """降低场景相机分辨率并去掉 depth，减轻 Hydra/Vulkan 显存（腕相机内参按 640×480 等比缩放）。"""
    import isaaclab.sim as sim_utils

    scene = env_cfg.scene
    sx = width / 640.0
    sy = height / 480.0
    for name in ("overhead_cam", "third_person_cam", "wrist_d435i_cam"):
        c = getattr(scene, name, None)
        if c is None:
            continue
        c.width = int(width)
        c.height = int(height)
        c.data_types = ["rgb"]
        if name == "wrist_d435i_cam":
            clip = (0.05, 2.0)
            sp = getattr(c, "spawn", None)
            if sp is not None and hasattr(sp, "clipping_range"):
                clip = tuple(sp.clipping_range)
            K = [380.0 * sx, 0.0, 320.0 * sx, 0.0, 380.0 * sy, 240.0 * sy, 0.0, 0.0, 1.0]
            c.spawn = sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
                intrinsic_matrix=K,
                width=int(width),
                height=int(height),
                clipping_range=clip,
            )


def _compose_record_bgr(
    frames: dict[str, np.ndarray], tile_h: int, tile_w: int, layout: str = "hstack"
) -> np.ndarray:
    """录像用 BGR 拼图：hstack=第三人称|腕；front / wrist=单路放大便于排错。"""
    import cv2

    lay = (layout or "hstack").strip().lower()

    def _rz(img: np.ndarray | None) -> np.ndarray:
        if img is None or img.size == 0:
            return np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        return cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)

    if lay == "front":
        raw = frames.get("front")
        if raw is None or raw.size == 0:
            raw = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        out = cv2.resize(raw, (max(1, tile_w * 2), tile_h), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(out)
    if lay == "wrist":
        raw = frames.get("wrist")
        if raw is None or raw.size == 0:
            raw = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        out = cv2.resize(raw, (max(1, tile_w * 2), tile_h), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(out)

    f = _rz(frames.get("front"))
    wri = _rz(frames.get("wrist"))
    return np.ascontiguousarray(np.concatenate([f, wri], axis=1))


def _save_cam_png_diagnostic(
    frames: dict[str, np.ndarray],
    out_dir: Path,
    *,
    ep: int,
    label: str,
) -> None:
    """不经 resize / hstack / VideoWriter：直接把 ``front`` / ``wrist`` BGR 写 PNG，并写 meta json。

    用于与 mp4 解耦：若此处 PNG 正常而 ``eval_ep*.mp4`` 仍异常，问题在编码、拼接或播放器；
    若 PNG 同样坏，问题在传感器缓冲、张量布局或渲染管线。
    """
    import cv2

    out_dir.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)
    stamp = f"ep{ep:03d}__{safe}"
    meta: dict = {"ep": ep, "label": label, "stamp": stamp, "panels": {}}
    for key in ("front", "wrist"):
        img = frames.get(key)
        p = out_dir / f"{key}_{stamp}.png"
        if img is None or img.size == 0:
            meta["panels"][key] = None
            continue
        meta["panels"][key] = {
            "shape": [int(s) for s in img.shape],
            "dtype": str(img.dtype),
            "mean": float(np.mean(img)),
            "min": int(np.min(img)),
            "max": int(np.max(img)),
        }
        cv2.imwrite(str(p), img)
    meta_path = out_dir / f"meta_{stamp}.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _read_ee(env, last_pos, last_q) -> tuple[np.ndarray, np.ndarray, float]:
    pos: np.ndarray | None = None
    quat: np.ndarray | None = None
    try:
        robot = env.scene["robot"]
        names = robot.body_names
        if "link_tcp" in names:
            bi = names.index("link_tcp")
            pos = wp.to_torch(robot.data.body_pos_w)[0, bi].cpu().numpy().astype(np.float32)
            quat = wp.to_torch(robot.data.body_quat_w)[0, bi].cpu().numpy().astype(np.float32)
    except (KeyError, Exception):
        pos, quat = None, None
    if pos is None or quat is None:
        try:
            ee = env.scene["ee_frame"]
            pos = ee.data.target_pos_w[0, 0].cpu().numpy().astype(np.float32)
            quat = ee.data.target_quat_w[0, 0].cpu().numpy().astype(np.float32)
        except (KeyError, Exception):
            pos, quat = last_pos.copy(), last_q.copy()
    g = 0.0
    try:
        robot = env.scene["robot"]
        if "drive_joint" in robot.joint_names:
            di = robot.joint_names.index("drive_joint")
            g = float(wp.to_torch(robot.data.joint_pos)[0, di].cpu())
    except (KeyError, Exception):
        pass
    g_norm = float(np.clip(g / 0.85, 0.0, 1.0))
    return pos, quat, g_norm


def _read_object_xyz(env) -> tuple[float, float, float]:
    """苹果（object）根位置世界系 (m)；读失败返回 nan。"""
    try:
        obj = env.scene["object"]
        p = wp.to_torch(obj.data.root_pos_w)[0].cpu().numpy().astype(np.float32).reshape(3)
        return float(p[0]), float(p[1]), float(p[2])
    except Exception:
        return float("nan"), float("nan"), float("nan")


def _build_action(
    device: torch.device, pos: np.ndarray, quat_wxyz: np.ndarray, gripper_cmd: float
) -> torch.Tensor:
    g = float(np.clip(gripper_cmd, 0.0, 1.0))
    gj = np.full((6,), 0.85 * (1.0 - g), dtype=np.float32)
    a = np.concatenate([pos, quat_wxyz, gj]).astype(np.float32, copy=False)
    return torch.tensor(a, device=device, dtype=torch.float32).unsqueeze(0)


def _resync_tcp_after_reset(
    env,
    device: torch.device,
    pos_hint: np.ndarray,
    quat_hint: np.ndarray,
    gripper_cmd: float,
) -> tuple[np.ndarray, np.ndarray]:
    pos, quat, _g = _read_ee(env, pos_hint, quat_hint)
    quat_fixed = quat.copy()
    env.step(_build_action(device, pos, quat_fixed, gripper_cmd))
    pos, quat, _g = _read_ee(env, pos, quat_fixed)
    quat_fixed = quat.copy()
    return pos, quat_fixed


def _get_contact_tactile(env, gripper_open_norm: float) -> tuple[np.ndarray, np.ndarray]:
    GRID = 16
    SIGMA = 4.0
    K = 5
    pressure = 0.0
    try:
        robot = env.scene["robot"]
        joint_pos_t = wp.to_torch(robot.data.joint_pos)[0]
        names = robot.joint_names
        if "drive_joint" in names:
            actual = float(joint_pos_t[names.index("drive_joint")].cpu())
            target = 0.85 * (1.0 - gripper_open_norm)
            resistance = max(0.0, target - actual)
            pressure = min(1.0, resistance / 0.85)
    except Exception:
        pressure = 0.0
    if pressure > 1e-3:
        cy = cx = GRID // 2
        gy, gx = np.mgrid[0:GRID, 0:GRID]
        dist2 = (gy - cy) ** 2 + (gx - cx) ** 2
        grid = pressure * np.exp(-dist2 / (2.0 * SIGMA**2))
        grid = np.clip(grid, 0.0, 1.0).astype(np.float32)
    else:
        grid = np.zeros((GRID, GRID), dtype=np.float32)
    tac = np.stack([grid] * K, axis=0)
    return tac, tac


def _tensor_to_numpy_rgb_hwc(x) -> np.ndarray | None:
    """将相机 ``rgb`` 输出转为 HWC uint8 RGB。

    注意：Isaac / Warp 可能是 ``(N,H,W,3)``、``(N,3,H,W)``、``(H,W,3)``、``(3,H,W)`` 等。
    若把 ``(..., 3, H, W)`` 误当成 HWC 并对最后一维取 ``[..., :3]``，会在「宽度」维只保留 3 个像素，
    resize 后呈「中间一条闪烁竖线」伪影。**必须先去掉 batch 维，再优先根据末维是否为 3/4 判定 HWC，
    否则再按 CHW 处理。**

    Isaac Lab ``Camera`` 预分配 ``rgba`` 为 ``(N, height, width, 4)``，``rgb`` 为其 ``[..., :3]`` 视图，
    即标准 **NHWC**；优先走快速路径避免与其他布局混淆。
    """
    if x is None:
        return None
    if torch.is_tensor(x):
        t = x
    else:
        try:
            t = wp.to_torch(x)
        except Exception:
            return None
    if not torch.is_tensor(t):
        return None
    t = t.detach().cpu()
    # 快速路径：Isaac Lab Camera (N, H, W, C)，C=3/4
    if (
        t.ndim == 4
        and int(t.shape[-1]) in (3, 4)
        and int(t.shape[-2]) >= 8
        and int(t.shape[-3]) >= 8
    ):
        t = t[0].contiguous()
    else:
        # 去掉任意 leading batch / env 维（多 env 时取 env_0）
        _guard = 0
        while t.ndim > 3 and _guard < 16:
            t = t[0]
            _guard += 1
    if t.ndim != 3:
        return None
    a, b, c = int(t.shape[0]), int(t.shape[1]), int(t.shape[2])
    # 1) 标准 HWC / HW α：末维为 3 或 4，且前两维像空间分辨率（防止把 CHW 当成「宽只有 3」）
    if c in (3, 4) and a >= 8 and b >= 8:
        t = t[..., :3].contiguous()
    # 2) CHW：首维通道 3/4，后两维为 H、W
    elif a in (3, 4) and b >= 8 and c >= 8:
        t = t[:3, :, :].permute(1, 2, 0).contiguous()
    # 3) 窄图退化（调试相机等）
    elif a in (3, 4) and b >= 2 and c >= 2:
        t = t[:3, :, :].permute(1, 2, 0).contiguous()
    else:
        return None
    if t.dtype in (torch.float16, torch.float32, torch.float64):
        mx = float(t.max().item()) if t.numel() else 0.0
        if mx <= 1.5:
            t = (t.clamp(0.0, 1.0) * 255.0).to(torch.uint8)
        else:
            t = t.clamp(0.0, 255.0).to(torch.uint8)
    else:
        t = t.to(torch.uint8)
    return np.ascontiguousarray(t.numpy())


def _warn_if_mostly_blank_panel(panel: np.ndarray, ctx: str) -> None:
    if panel is None or panel.size == 0 or float(panel.mean()) > 2.0:
        return
    if getattr(_warn_if_mostly_blank_panel, "_warned", False):
        return
    _warn_if_mostly_blank_panel._warned = True  # type: ignore[attr-defined]
    print(
        f"[eval][录像][{ctx}] 画面几乎全黑：多为 Hydra/Vulkan 未写入（显存不足时 RGB 缓冲保持 0），"
        "或 float RGB 未缩放（本脚本已做 [0,1]→255）。请腾 GPU / 停 vLLM，或再降低 --eval_cam_w/h。",
        flush=True,
    )


_CAM_DEBUG_ONCE: set[str] = set()


def _get_camera_frames(env, *, debug_cam: bool = False) -> dict[str, np.ndarray]:
    import cv2

    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass

    frames: dict[str, np.ndarray] = {}
    mapping = {"front": ["third_person_cam"], "wrist": ["wrist_d435i_cam"]}
    for key, cam_candidates in mapping.items():
        for cam_name in cam_candidates:
            try:
                cam = env.scene[cam_name]
                out = cam.data.output
                if out is None:
                    continue
                rgb = out.get("rgb")
                if debug_cam and cam_name not in _CAM_DEBUG_ONCE:
                    _CAM_DEBUG_ONCE.add(cam_name)
                    try:
                        if torch.is_tensor(rgb):
                            tt = rgb
                        else:
                            tt = wp.to_torch(rgb) if rgb is not None else None
                        if tt is not None and torch.is_tensor(tt):
                            td = tt.detach()
                            print(
                                f"[eval][debug_cam] {cam_name}: shape={tuple(td.shape)} dtype={td.dtype} "
                                f"device={td.device} min={float(td.min()):.4g} max={float(td.max()):.4g} "
                                f"mean={float(td.float().mean()):.4g}",
                                flush=True,
                            )
                        else:
                            print(f"[eval][debug_cam] {cam_name}: rgb missing or not tensor", flush=True)
                    except Exception as e:
                        print(f"[eval][debug_cam] {cam_name}: 打印失败: {e}", flush=True)
                np_rgb = _tensor_to_numpy_rgb_hwc(rgb)
                if np_rgb is None:
                    continue
                frames[key] = cv2.cvtColor(np_rgb, cv2.COLOR_RGB2BGR)
                break
            except Exception:
                continue
    return frames


def _bgr_to_dataset_rgb(bgr: np.ndarray | None, fallback_hw: tuple[int, int, int] = (480, 640, 3)) -> np.ndarray:
    import cv2

    if bgr is None or bgr.size == 0:
        return np.zeros(fallback_hw, dtype=np.uint8)
    if bgr.shape[0] != fallback_hw[0] or bgr.shape[1] != fallback_hw[1]:
        bgr = cv2.resize(bgr, (fallback_hw[1], fallback_hw[0]), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _clip_quat_wxyz(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    n = np.linalg.norm(q) + 1e-12
    q = (q / n).astype(np.float32)
    return q


def _extract_success(infos: list[dict]) -> bool | None:
    """尽力从 Isaac / Gym 向量 env 的 infos 里猜成功。"""
    if not infos:
        return None
    info0 = infos[0] if isinstance(infos, list) else infos
    if not isinstance(info0, dict):
        return None
    for k in ("success", "is_success", "task_success", "terminated_success"):
        if k in info0:
            v = info0[k]
            if hasattr(v, "item"):
                v = v.item()
            return bool(v)
    return None


def _ensure_lerobot_src() -> None:
    """Prefer pip-installed lerobot; else add vendored src or LEROBOT_SRC."""
    try:
        import lerobot.common.control_utils  # noqa: F401
    except ImportError:
        pass
    else:
        return
    repo_root = Path(__file__).resolve().parents[1]
    candidates: list[Path] = []
    env_src = os.environ.get("LEROBOT_SRC", "").strip()
    if env_src:
        p = Path(env_src)
        if (p / "src" / "lerobot").is_dir():
            candidates.append(p / "src")
        elif (p / "lerobot").is_dir():
            candidates.append(p)
    candidates.append(repo_root / "third_party" / "lerobot" / "src")

    last_err: Exception | None = None
    for _src in candidates:
        if not _src.is_dir():
            continue
        sys.path.insert(0, str(_src))
        try:
            import lerobot.common.control_utils  # noqa: F401
            return
        except ImportError as e:
            last_err = e
            try:
                sys.path.remove(str(_src))
            except ValueError:
                pass
            continue
    detail = f"\n上次导入错误: {last_err}" if last_err else ""
    raise SystemExit(
        "未找到可用的 LeRobot 源码树：请将 huggingface/lerobot 克隆到本仓库 third_party/lerobot，"
        "或设置 LEROBOT_SRC 指向 lerobot 仓库根目录（脚本会尝试 <根>/src）。"
        "\n\nIsaac 环境请勿 pip install -e lerobot（易与 isaacsim-kernel 钉死的 numpy/click 冲突）。"
        "\n若依赖不全，可尝试: pip install \"transformers==5.3.0\" --no-deps && pip install \"click==8.1.7\""
        + detail
    )


def main() -> None:
    try:
        import isaaclab_u850  # noqa: F401
    except ImportError:
        print("请先: pip install -e .../isaaclab_u850", flush=True)
        simulation_app.close()
        return

    _ensure_lerobot_src()

    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    from lerobot.common.control_utils import predict_action
    from lerobot.configs import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from lerobot.utils.import_utils import register_third_party_plugins

    register_third_party_plugins()

    policy_dir = Path(args.policy_path).resolve()
    dataset_root = Path(args.dataset_root).resolve()
    if not policy_dir.is_dir():
        raise SystemExit(f"policy_path 不是目录: {policy_dir}")
    if not (dataset_root / "meta" / "info.json").is_file():
        raise SystemExit(f"dataset_root 缺少 meta/info.json: {dataset_root}")

    repo_id = dataset_root.name
    print(f"[eval] 加载数据集元数据: repo_id={repo_id!r} root={dataset_root}", flush=True)
    dataset = LeRobotDataset(repo_id=repo_id, root=str(dataset_root), download_videos=False)

    cfg = PreTrainedConfig.from_pretrained(str(policy_dir))
    cfg.pretrained_path = str(policy_dir)

    # Kit 主视窗与本进程 Isaac/Vulkan 会先占满 GPU；再在 cuda 上加载 safetensors 易 OOM。
    # 故：未显式指定 device 时，Kit 模式或与 --record_video_dir 一样默认用 CPU 策略。
    viz0 = None
    _v = getattr(args, "visualizer", None)
    if isinstance(_v, (list, tuple)) and len(_v) > 0:
        viz0 = str(_v[0]).lower()
    kit_main_window = viz0 == "kit"

    if args.policy_device is not None:
        cfg.device = args.policy_device
    elif getattr(args, "record_video_dir", None) or kit_main_window:
        cfg.device = "cpu"
        reason = []
        if getattr(args, "record_video_dir", None):
            reason.append("--record_video_dir")
        if kit_main_window:
            reason.append("Omni Kit 主视窗(visualizer=kit)")
        print(
            "[eval] 未传 --policy_device：策略在 CPU 上加载与推理（原因: "
            + ", ".join(reason)
            + "）。与同进程仿真抢占 GPU 时避免加载权重 CUDA OOM。"
            " 若确有剩余显存且需要 GPU 推理，请显式传入 --policy_device cuda:0。",
            flush=True,
        )

    print(f"[eval] 构建策略 type={cfg.type} device={cfg.device}", flush=True)
    policy = make_policy(cfg, ds_meta=dataset.meta)
    policy.eval()

    dev = torch.device(cfg.device if isinstance(cfg.device, str) else "cuda")
    preprocessor_overrides = {"device_processor": {"device": str(dev)}}
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=str(policy_dir),
        dataset_stats=dataset.meta.stats,
        preprocessor_overrides=preprocessor_overrides,
    )

    if args.sim_cpu_physics:
        os.environ["U850_SIM_DEVICE"] = "cpu"
        print(
            "[eval] U850_SIM_DEVICE=cpu（--sim_cpu_physics）：物理在 CPU，避免 PhysX GPU 分配失败导致无 scene。",
            flush=True,
        )

    print("[eval] 创建 Isaac 环境…", flush=True)
    # parse_env_cfg 会强制 cfg.sim.device = device，覆盖 PickPlaceEnvCfg.__post_init__ 里对 U850_SIM_DEVICE 的读取；
    # 因此 CPU 物理时必须把 device 传为 cpu，否则会仍用 cuda:0 建 PhysX 并 OOM。
    sim_parse_device = "cpu" if args.sim_cpu_physics else args.device
    env_cfg = parse_env_cfg(args.task, device=sim_parse_device, num_envs=1)
    env_cfg.scene.num_envs = 1
    if hasattr(env_cfg, "observations") and hasattr(env_cfg.observations, "policy"):
        env_cfg.observations.policy.enable_corruption = False
    try:
        rrj = getattr(getattr(env_cfg, "events", None), "reset_robot_joints", None)
        if rrj is not None and hasattr(rrj, "params") and isinstance(rrj.params, dict):
            rrj.params["position_range"] = (0.0, 0.0)
    except Exception:
        pass
    env_cfg.episode_length_s = 3600.0

    if getattr(args, "eval_seed", None) is not None:
        env_cfg.seed = int(args.eval_seed)
        print(
            f"[eval] env_cfg.seed={env_cfg.seed}（Isaac Lab：初始化时 configure_seed；"
            "各 episode 仍由 reset(seed=eval_seed+ep) 覆盖）",
            flush=True,
        )

    if args.eval_cam_w > 0 and args.eval_cam_h > 0:
        _apply_eval_camera_resolution(env_cfg, args.eval_cam_w, args.eval_cam_h)
        print(
            f"[eval] 场景相机改为 {args.eval_cam_w}x{args.eval_cam_h}（仅 rgb；overhead / third_person / wrist）",
            flush=True,
        )

    if torch.cuda.is_available():
        try:
            free_b, total_b = torch.cuda.mem_get_info()
            print(
                f"[eval] 创建 env 前 CUDA 空闲显存: {free_b / (1024**3):.2f} / "
                f"{total_b / (1024**3):.2f} GiB",
                flush=True,
            )
        except Exception:
            pass

    if kit_main_window and not args.sim_cpu_physics:
        try:
            free_b, _ = torch.cuda.mem_get_info()
            if free_b < 768 * 1024 * 1024:
                print(
                    "[eval] ⚠ 空闲显存 < ~768 MiB，且当前为 Omni Kit 主视窗 + GPU 仿真："
                    "Isaac/Vulkan 已占绝大部分显存，后续 Warp 在 cuda:0 上为机械臂创建缓冲极易 "
                    "报「Warp CUDA out of memory」或「Failed to allocate … bytes」（失败体积可极小）。\n"
                    "  建议（择一或组合）：\n"
                    "    --sim_cpu_physics      物理与 articulation 走 CPU，最省 GPU\n"
                    "    --gfx_headless         关闭 Kit 主视窗，释放大量 Vulkan 显存\n"
                    "    export U850_PHYSX_LOW_VRAM=1   缩小 PhysX GPU 缓冲（见 pick_place_env_cfg 文档）\n"
                    "  若既要窗口又要 GPU 仿真，需更大显存或减少场景/相机负载。",
                    flush=True,
                )
        except Exception:
            pass

    env = gym.make(args.task, cfg=env_cfg).unwrapped
    device = env.device
    use_amp = bool(getattr(cfg, "use_amp", False))
    if kit_main_window:
        _print_kit_black_screen_checklist()

    # 勿在首次 env.reset() 之前对 ThirdPersonCam 做 USD ClearXformOpOrder：
    # 会与 Kit/Hydra 初始化顺序冲突导致主视口黑屏（与 teleop 一致：reset 后再 _fix）。

    successes = 0
    dt = 1.0 / max(args.step_hz, 1e-6)

    import cv2

    record_root: Path | None = None
    if getattr(args, "record_video_dir", None):
        record_root = Path(str(args.record_video_dir)).expanduser().resolve()
        record_root.mkdir(parents=True, exist_ok=True)
        print(f"[eval] 录像输出目录: {record_root}", flush=True)

    png_root: Path | None = None
    if getattr(args, "save_cam_png_dir", None):
        png_root = Path(str(args.save_cam_png_dir)).expanduser().resolve()
        png_root.mkdir(parents=True, exist_ok=True)
        print(
            f"[eval] --save_cam_png_dir → {png_root}\n"
            "  写入 front_*.png / wrist_*.png（与 mp4 无关）。PNG 正常而 mp4 异常 → 查 VideoWriter/并排缩放；"
            "PNG 也异常 → 查渲染/传感器张量。",
            flush=True,
        )

    for ep in range(args.n_episodes):
        vid_path = (record_root / f"eval_ep{ep:03d}.mp4") if record_root is not None else None
        video_writer: cv2.VideoWriter | None = None
        trace_fp = None
        trace_writer = None
        trace_outp: Path | None = None
        if getattr(args, "trace_log", None):
            import csv

            pth = Path(args.trace_log).expanduser().resolve()
            stem, suf = pth.stem, pth.suffix or ".csv"
            trace_outp = pth.parent / f"{stem}_ep{ep:02d}{suf}"
            trace_fp = open(trace_outp, "w", newline="")
            trace_writer = csv.writer(trace_fp)
            trace_writer.writerow(
                [
                    "ep",
                    "step",
                    "ee_x",
                    "ee_y",
                    "ee_z",
                    "g_meas",
                    "a0",
                    "a1",
                    "a2",
                    "a3",
                    "a4",
                    "a5",
                    "a6",
                    "a7",
                    "cmd_x",
                    "cmd_y",
                    "cmd_z",
                    "g_cmd",
                    "obj_x",
                    "obj_y",
                    "obj_z",
                    "raw_cmd_x",
                    "raw_cmd_y",
                    "raw_cmd_z",
                    "dz_cmd_minus_ee",
                    "d_xy_obj",
                ]
            )
            print(f"[eval] 轨迹 CSV: {trace_outp}", flush=True)
        try:
            if getattr(args, "eval_seed", None) is not None:
                env.reset(seed=int(args.eval_seed) + ep)
            else:
                env.reset()
            n_env = int(getattr(env.scene, "num_envs", 1) or 1)
            # --trace_log 只做 CSV，与黑屏无关。无 USD 改写时：Persp+eye 比绑 ThirdPersonCam 更不易黑屏；
            # 若曾用 performance 渲染，易 DLSS+小缓冲警告。
            if kit_main_window:
                if getattr(args, "eval_kit_usd_fix_third_person", False):
                    _fix_third_person_cam_transform(num_envs=n_env)
                    _set_kit_main_viewport_persp_like_dataset_front()
                elif getattr(args, "eval_kit_viewport_bind_third_person", False):
                    _pump_kit_viewport_render(env, n=2)
                    _bind_kit_viewport_to_third_person_cam()
                    _pump_kit_viewport_render(env, n=2)
                else:
                    _pump_kit_viewport_render(env, n=2)
                    _set_kit_main_viewport_persp_like_dataset_front()
                    _pump_kit_viewport_render(env, n=2)
            else:
                _fix_third_person_cam_transform(num_envs=n_env)
            policy.reset()
            gripper_cmd = 1.0
            pos, quat_fixed = _resync_tcp_after_reset(
                env,
                device,
                np.array([0.4, 0.0, 0.2], dtype=np.float32),
                np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                gripper_cmd,
            )

            _dcam = bool(getattr(args, "debug_cam", False))
            if (vid_path is not None or _dcam or png_root is not None) and not kit_main_window:
                _pump_headless_rtx(env, n=6)

            if png_root is not None:
                _save_cam_png_diagnostic(
                    _get_camera_frames(env, debug_cam=_dcam),
                    png_root,
                    ep=ep,
                    label="init_after_reset",
                )

            tw = int(args.eval_cam_w) if args.eval_cam_w > 0 else 320
            th = int(args.eval_cam_h) if args.eval_cam_h > 0 else 240
            rec_lay = str(getattr(args, "record_layout", "hstack") or "hstack")

            def _vw_write(panel: np.ndarray) -> None:
                nonlocal video_writer
                panel = np.ascontiguousarray(panel)
                _warn_if_mostly_blank_panel(panel, "帧")
                ph, pw = panel.shape[:2]
                if video_writer is None:
                    fps_w = float(max(args.step_hz, 1.0))
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    video_writer = cv2.VideoWriter(str(vid_path), fourcc, fps_w, (pw, ph))
                    if not video_writer.isOpened():
                        raise RuntimeError(f"无法创建 VideoWriter: {vid_path}")
                video_writer.write(panel)

            if vid_path is not None:
                _vw_write(_compose_record_bgr(_get_camera_frames(env, debug_cam=_dcam), th, tw, rec_lay))

            ep_success: bool | None = None
            diag = _new_episode_exec_diag()
            exit_reason = "max_steps"

            for step_i in range(args.max_steps):
                t0 = time.monotonic()
                robot = env.scene["robot"]
                joint_pos_6 = wp.to_torch(robot.data.joint_pos)[0, :6].cpu().numpy().astype(np.float32)
                p_now, _, g_now = _read_ee(env, pos, quat_fixed)

                frames = _get_camera_frames(env, debug_cam=_dcam)
                wrist_rgb = _bgr_to_dataset_rgb(frames.get("wrist"))
                front_rgb = _bgr_to_dataset_rgb(frames.get("front"))
                fsr_left, fsr_right = _get_contact_tactile(env, gripper_cmd)

                state = build_state_16d(
                    joint_pos=joint_pos_6,
                    ee_pos=p_now,
                    ee_quat_wxyz=quat_fixed,
                    gripper_norm=g_now,
                )
                obs = {
                    "observation.state": state,
                    "observation.images.wrist": wrist_rgb,
                    "observation.images.front": front_rgb,
                    "observation.tactile.left": fsr_left.astype(np.float32),
                    "observation.tactile.right": fsr_right.astype(np.float32),
                }

                action_t = predict_action(
                    obs,
                    policy,
                    dev,
                    preprocessor,
                    postprocessor,
                    use_amp=use_amp,
                    task=args.task_desc,
                    robot_type="UF850",
                )
                a = action_t.squeeze(0).detach().cpu().numpy().astype(np.float32).reshape(-1)
                if a.shape[0] < 8:
                    raise RuntimeError(f"动作维数不足 8: shape={a.shape}")
                a_raw = a.copy()
                raw_xyz = a_raw[:3].astype(np.float32)
                rx, ry, rz = float(raw_xyz[0]), float(raw_xyz[1]), float(raw_xyz[2])
                if rx < WORKSPACE["x"][0]:
                    diag["clip_x_lo"] += 1
                if rx > WORKSPACE["x"][1]:
                    diag["clip_x_hi"] += 1
                if ry < WORKSPACE["y"][0]:
                    diag["clip_y_lo"] += 1
                if ry > WORKSPACE["y"][1]:
                    diag["clip_y_hi"] += 1
                if rz < WORKSPACE["z"][0]:
                    diag["clip_z_lo"] += 1
                if rz > WORKSPACE["z"][1]:
                    diag["clip_z_hi"] += 1

                pos = raw_xyz.copy()
                pos[0] = float(np.clip(pos[0], *WORKSPACE["x"]))
                pos[1] = float(np.clip(pos[1], *WORKSPACE["y"]))
                pos[2] = float(np.clip(pos[2], *WORKSPACE["z"]))
                quat_fixed = _clip_quat_wxyz(a[3:7])
                gripper_cmd = float(np.clip(1.0 - float(a[7]), 0.0, 1.0))

                ox, oy, oz = _read_object_xyz(env)
                dz_cmd_minus_ee = float(pos[2] - float(p_now[2]))
                if np.isnan(ox) or np.isnan(oy):
                    d_xy_obj = float("nan")
                else:
                    d_xy_obj = float(np.hypot(float(p_now[0]) - ox, float(p_now[1]) - oy))

                ns = int(diag["steps"]) + 1
                diag["steps"] = ns
                ez = float(p_now[2])
                cz = float(pos[2])
                diag["min_ee_z"] = min(diag["min_ee_z"], ez)
                diag["max_ee_z"] = max(diag["max_ee_z"], ez)
                diag["min_cmd_z"] = min(diag["min_cmd_z"], cz)
                diag["max_cmd_z"] = max(diag["max_cmd_z"], cz)
                diag["min_raw_z"] = min(diag["min_raw_z"], rz)
                diag["max_raw_z"] = max(diag["max_raw_z"], rz)
                diag["sum_dz_cmd_minus_ee"] += dz_cmd_minus_ee
                diag["sum_abs_dz"] += abs(dz_cmd_minus_ee)
                diag["min_dz_cmd_minus_ee"] = min(diag["min_dz_cmd_minus_ee"], dz_cmd_minus_ee)
                diag["max_dz_cmd_minus_ee"] = max(diag["max_dz_cmd_minus_ee"], dz_cmd_minus_ee)
                if rz < ez - 1e-5:
                    diag["steps_raw_below_ee_z"] += 1
                if not np.isnan(d_xy_obj):
                    diag["min_dxy_obj"] = min(diag["min_dxy_obj"], d_xy_obj)
                diag["min_g_cmd"] = min(diag["min_g_cmd"], gripper_cmd)
                diag["max_g_meas"] = max(diag["max_g_meas"], float(g_now))

                if trace_writer is not None:
                    trace_writer.writerow(
                        [
                            ep,
                            step_i,
                            float(p_now[0]),
                            float(p_now[1]),
                            float(p_now[2]),
                            float(g_now),
                            *[float(x) for x in a_raw[:8]],
                            float(pos[0]),
                            float(pos[1]),
                            float(pos[2]),
                            float(gripper_cmd),
                            ox,
                            oy,
                            oz,
                            float(raw_xyz[0]),
                            float(raw_xyz[1]),
                            float(raw_xyz[2]),
                            dz_cmd_minus_ee,
                            d_xy_obj,
                        ]
                    )
                te = int(getattr(args, "trace_print_every", 0) or 0)
                if te > 0 and step_i % te == 0:
                    ox, oy, oz = _read_object_xyz(env)
                    print(
                        f"[eval][trace] ep={ep} step={step_i} ee={np.round(p_now, 4).tolist()} "
                        f"g_meas={g_now:.3f} raw_a={np.round(a_raw[:8], 4).tolist()} "
                        f"cmd_xyz={np.round(pos, 4).tolist()} g_cmd={gripper_cmd:.3f} "
                        f"obj=({ox:.4f},{oy:.4f},{oz:.4f})",
                        flush=True,
                    )

                _obs, _rew, term, trunc, infos = env.step(_build_action(device, pos, quat_fixed, gripper_cmd))
                if vid_path is not None:
                    panel_post = _compose_record_bgr(_get_camera_frames(env, debug_cam=_dcam), th, tw, rec_lay)
                    _vw_write(panel_post)
                if png_root is not None:
                    se = int(getattr(args, "save_cam_png_every", 0) or 0)
                    lbl: str | None = None
                    if se == 0:
                        if step_i == 0:
                            lbl = "after_first_env_step"
                    elif (step_i + 1) % se == 0:
                        lbl = f"every{se}_step_{step_i + 1:04d}"
                    if lbl:
                        _save_cam_png_diagnostic(
                            _get_camera_frames(env, debug_cam=False),
                            png_root,
                            ep=ep,
                            label=lbl,
                        )
                ep_success = _extract_success(infos)
                if ep_success is True:
                    successes += 1
                    exit_reason = "success"
                    print(f"\n[eval] episode {ep + 1}: 成功 @ step {step_i + 1}", flush=True)
                    break
                if bool(term.item() if hasattr(term, "item") else term) or bool(
                    trunc.item() if hasattr(trunc, "item") else trunc
                ):
                    exit_reason = "terminated"
                    print(
                        f"\n[eval] episode {ep + 1}: 终止 @ step {step_i + 1} "
                        f"term={term} trunc={trunc} success_hint={ep_success}",
                        flush=True,
                    )
                    break

                rem = dt - (time.monotonic() - t0)
                if rem > 0:
                    time.sleep(rem)
            else:
                exit_reason = "max_steps"
                print(f"\n[eval] episode {ep + 1}: 达到 max_steps={args.max_steps} 未判成功", flush=True)

            _print_episode_exec_diagnostics(ep + 1, diag, exit_reason=exit_reason)
        finally:
            if video_writer is not None:
                video_writer.release()
                print(f"[eval] 录像已写入 {vid_path}", flush=True)
            if trace_fp is not None:
                trace_fp.close()
                print(f"[eval] 轨迹 CSV 已关闭: {trace_outp}", flush=True)

    print(
        f"\n[eval] 完成 episodes={args.n_episodes} 显式成功次数={successes} "
        f"（若无 success 字段，请以视频/任务现象为准）\n",
        flush=True,
    )
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
