# Privacy and safe sharing (U850 repo)

This document summarizes **what this repository is designed *not* to contain**, and **what you should still check** before publishing a fork or tarball.

## Designed out (minimal leak surface)

| Area | Status |
|------|--------|
| **Unix username / home directory** | URDF/xacro use the placeholder `__REPO_ROOT__`. Run `scripts/patch_repo_paths.sh` after clone so paths match your machine — nothing in git should hard-code `/home/...`. |
| **Training checkpoints / datasets** | Not included. `eval_lerobot_policy_isaac.py` has **no default** `--policy_path` / `--dataset_root`; pass paths or `U850_EVAL_POLICY_PATH` / `U850_EVAL_DATASET_ROOT`. |
| **API keys, tokens, passwords** | Not part of this bundle. Do not commit `.env`, wandb secrets, or HF tokens. |
| **SSH / TLS private keys** | Not included. Never add `*.pem` / `id_rsa` under `scripts/` or elsewhere. |
| **Large personal logs / outputs** | Excluded via `.gitignore` patterns aligned with common ML repos (`outputs/`, `logs/`, etc.). |

## Third-party and license notes

- **`u850_importer_workspace/_xarm_description_local`** derives from vendor **xArm / UFACTORY** robot description packages (meshes, xacro). Redistribution is for **simulation interoperability**; verify vendor license terms for **your** use (research vs commercial). This repo does not grant rights beyond what those assets already allow.
- **LeRobot** is **not** vendored here; users clone upstream per `third_party/README.md`.

## Before you share a fork or zip

1. **Search for leftovers**: `rg '/home/'`, `rg 'BEGIN RSA'`, `rg 'api_key'`, `rg 'wandb'` on your tree.
2. **Do not** commit conda env names tied to identity if that matters to you (usually harmless).
3. **USD caches** under `/tmp/IsaacLab` are never committed; keep it that way.
4. If you **run `patch_repo_paths.sh` and then commit**, you would bake **your** absolute paths into URDF — **do not commit after patching**. Clone fresh; CI should patch at build time if needed.

## What sharing this repo *does* reveal

- **Repository metadata**: GitHub username/org, commit history, PRs (if public).
- **Robot / simulation intent**: That you work on UF850 + Isaac Lab (usually non-sensitive for academic/industry robotics).

If you need stricter anonymity, use a **sanitized archive** without git history and scrub commit messages.
