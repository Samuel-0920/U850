# U850 — UF850 for Isaac Lab

Standalone, **MIT-licensed** bundle for simulating the **UF850** arm (with optional xArm gripper) in **Isaac Lab 3.x**: importer workspace (URDF/xacro/meshes), pip-installable extension `isaaclab_u850`, and helper scripts.

## Quick start

```bash
git clone https://github.com/Samuel-0920/U850.git
cd U850
bash scripts/patch_repo_paths.sh    # expands __REPO_ROOT__ in vendored URDF/xacro
pip install -e ./isaaclab_u850
```

Then register the extension with your Isaac Lab / Isaac Sim workspace (see NVIDIA Isaac Lab docs).

Regenerate plain URDF if needed:

```bash
bash scripts/u850_expand_xacro.sh
python scripts/u850_check_urdf_paths.py --urdf u850_importer_workspace/uf850.urdf
```

Optional LeRobot eval (requires separate LeRobot checkout — see `third_party/README.md`):

```bash
export U850_EVAL_POLICY_PATH=/path/to/pretrained_model
export U850_EVAL_DATASET_ROOT=/path/to/dataset
# from Isaac Lab root:
./isaaclab.sh -p /path/to/U850/scripts/eval_lerobot_policy_isaac.py \
  --task Isaac-U850-PickPlace-IK-Abs-v0 ...
```

## Privacy / sharing

See [docs/PRIVACY_AND_SHARING.md](docs/PRIVACY_AND_SHARING.md) for what this repo intentionally excludes and what you should still verify before sharing forks.

## License

MIT — see [LICENSE](LICENSE).
