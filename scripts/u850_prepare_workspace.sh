#!/usr/bin/env bash
set -euo pipefail

# Prepare uf850 xacro slices under u850_importer_workspace/ from xarm_ros2 when available.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
XARM_DESC_DIR="${REPO_ROOT}/xarm_ros2/xarm_description"
WORK_DIR="${REPO_ROOT}/u850_importer_workspace"
URDF_DIR="${WORK_DIR}/urdf"
MESH_DIR="${WORK_DIR}/meshes"
CFG_DIR="${WORK_DIR}/config"

if [[ ! -d "${XARM_DESC_DIR}" ]]; then
  cat <<EOF
Skip: ${XARM_DESC_DIR} not found.

This standalone repo ships u850_importer_workspace/_xarm_description_local for URDF expansion.
To refresh from upstream, place vendor xarm_description at:
  ${XARM_DESC_DIR}
Then re-run this script.
EOF
  exit 0
fi

mkdir -p "${URDF_DIR}" "${MESH_DIR}" "${CFG_DIR}"

cp -f "${XARM_DESC_DIR}/urdf/uf850/uf850.urdf.xacro" "${URDF_DIR}/"
cp -f "${XARM_DESC_DIR}/urdf/uf850/uf850_robot_macro.xacro" "${URDF_DIR}/"
cp -f "${XARM_DESC_DIR}/urdf/uf850/uf850.transmission.xacro" "${URDF_DIR}/"
cp -f "${XARM_DESC_DIR}/urdf/uf850/uf850.ros2_control.xacro" "${URDF_DIR}/"
cp -f "${XARM_DESC_DIR}/urdf/common/common.link.xacro" "${URDF_DIR}/"
cp -f "${XARM_DESC_DIR}/urdf/xarm_device_macro.xacro" "${URDF_DIR}/"

cp -rf "${XARM_DESC_DIR}/config/kinematics" "${CFG_DIR}/"
cp -rf "${XARM_DESC_DIR}/config/link_inertial" "${CFG_DIR}/"
cp -rf "${XARM_DESC_DIR}/meshes/uf850" "${MESH_DIR}/"

cat <<EOF
UF850 importer workspace prepared:
  ${WORK_DIR}

Next:
  1) Expand xacro to pure URDF (see scripts/u850_expand_xacro.sh)
  2) Validate mesh paths (see scripts/u850_check_urdf_paths.py)
  3) Import URDF in Isaac Sim URDF Importer and export USD
EOF
