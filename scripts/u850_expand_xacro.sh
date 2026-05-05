#!/usr/bin/env bash
set -euo pipefail

# Expand UF850 xacro into plain URDF.
# Rewrites $(find xarm_description) into absolute paths inside _xarm_description_local.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${REPO_ROOT}/u850_importer_workspace"
OUT_URDF="${WORK_DIR}/uf850.urdf"
TMP_DESC="${WORK_DIR}/_xarm_description_local"
SRC_XACRO="${TMP_DESC}/urdf/xarm_device.urdf.xacro"
KIN="${TMP_DESC}/config/kinematics/default/uf850_default_kinematics.yaml"
SRC_VENDOR="${REPO_ROOT}/xarm_ros2/xarm_description"

if command -v xacro >/dev/null 2>&1; then
  XACRO_CMD=(xacro)
elif command -v ros2 >/dev/null 2>&1; then
  XACRO_CMD=(ros2 run xacro xacro)
else
  echo "ERROR: xacro not found. Install ROS2 xacro first." >&2
  exit 1
fi

mkdir -p "${WORK_DIR}"

if [[ -d "${SRC_VENDOR}" ]]; then
  echo "Refreshing _xarm_description_local from ${SRC_VENDOR}"
  rm -rf "${TMP_DESC}"
  cp -rf "${SRC_VENDOR}" "${TMP_DESC}"
elif [[ -d "${TMP_DESC}/urdf" ]]; then
  echo "Using bundled ${TMP_DESC} (no xarm_ros2/xarm_description in this repo)."
else
  echo "ERROR: Missing robot description. Either clone xarm_ros2 next to this repo as xarm_ros2/xarm_description," >&2
  echo "       or restore u850_importer_workspace/_xarm_description_local." >&2
  exit 1
fi

if [[ ! -f "${SRC_XACRO}" ]]; then
  echo "ERROR: Expected ${SRC_XACRO}" >&2
  exit 1
fi

# Rewrite ROS-style package substitutions to absolute paths so pip xacro can run
# without a full ROS/ament index.
TMP_DESC_ENV="${TMP_DESC}" python - <<'PY'
from pathlib import Path
import os

tmp_desc = Path(os.environ["TMP_DESC_ENV"])
for p in tmp_desc.rglob("*.xacro"):
    text = p.read_text(encoding="utf-8", errors="ignore")
    text = text.replace("$(find xarm_description)", str(tmp_desc))
    p.write_text(text, encoding="utf-8")
PY

"${XACRO_CMD[@]}" \
  "${SRC_XACRO}" \
  robot_type:=uf850 \
  dof:=6 \
  add_gripper:=false \
  add_vacuum_gripper:=false \
  add_bio_gripper:=false \
  add_realsense_d435i:=false \
  kinematics_params:="${KIN}" \
  > "${OUT_URDF}"

echo "Generated URDF: ${OUT_URDF}"
echo "Tip: run scripts/u850_check_urdf_paths.py --urdf ${OUT_URDF}"
