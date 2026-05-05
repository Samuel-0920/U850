# Isaac Lab U850

Minimal assets and Python package to run **UF850 (+ optional xArm gripper)** in **Isaac Lab 3.x**.

This repository root should contain `isaaclab_u850/` and `u850_importer_workspace/` side by side.

## 1) Clone and patch absolute paths (first time)

Generated URDF/xacro files use the placeholder `__REPO_ROOT__`. After cloning, run:

```bash
bash scripts/patch_repo_paths.sh
```

## 2) Prepare importer workspace (optional if `_xarm_description_local` is already present)

If you have `xarm_ros2/xarm_description` from the vendor stack:

```bash
bash scripts/u850_prepare_workspace.sh
```

Otherwise use the bundled `u850_importer_workspace/_xarm_description_local` as-is.

## 3) Expand xacro to URDF

```bash
bash scripts/u850_expand_xacro.sh
```

## 4) Validate mesh paths

```bash
python scripts/u850_check_urdf_paths.py --urdf u850_importer_workspace/uf850.urdf
```

## 5) Import URDF in Isaac Sim

- **Isaac Utils → Workflows → URDF Importer**
- Input: `u850_importer_workspace/uf850.urdf`
- Output directory: `isaaclab_u850/usd/` (create if needed)
- Enable **Fix Base Link**, **Parse Kinematics**
- Save as `isaaclab_u850/usd/uf850.usd` if you use the template paths in `config/u850_scene_template.yaml`

## 6) Install this package (editable)

From the **repository root**:

```bash
pip install -e ./isaaclab_u850
```

Register the extension with your Isaac Lab install per NVIDIA docs (`ISAAC_PATH`, `PYTHONPATH`, or workspace extension layout).

## Scene template

See `isaaclab_u850/config/u850_scene_template.yaml` (generic placeholders; adjust class names to your Isaac Lab version).
