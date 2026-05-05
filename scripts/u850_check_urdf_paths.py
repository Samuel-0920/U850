#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Check mesh filename paths in UF850 URDF.")
    parser.add_argument("--urdf", type=Path, required=True, help="Path to generated URDF.")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=_REPO_ROOT / "u850_importer_workspace",
        help="Importer workspace root containing meshes/.",
    )
    args = parser.parse_args()

    if not args.urdf.exists():
        raise FileNotFoundError(f"URDF not found: {args.urdf}")
    if not args.workspace.exists():
        raise FileNotFoundError(f"Workspace not found: {args.workspace}")

    text = args.urdf.read_text(encoding="utf-8", errors="ignore")
    mesh_paths = re.findall(r'filename="([^"]+)"', text)
    mesh_paths = [p for p in mesh_paths if p.endswith(".stl") or p.endswith(".dae") or p.endswith(".obj")]

    if not mesh_paths:
        print("No mesh references found in URDF.")
        return 1

    missing = []
    print(f"Found {len(mesh_paths)} mesh references.")
    for ref in mesh_paths:
        if ref.startswith("package://xarm_description/"):
            candidate = args.workspace / ref.replace("package://xarm_description/", "")
        elif ref.startswith("./"):
            candidate = args.urdf.parent / ref[2:]
        else:
            candidate = args.urdf.parent / ref

        if not candidate.exists():
            missing.append((ref, candidate))

    if missing:
        print("Missing mesh files:")
        for ref, resolved in missing:
            print(f"  - {ref} -> {resolved}")
        return 2

    print("All mesh paths resolved successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
