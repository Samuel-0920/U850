# Copyright (c) 2026, UF850 pick-place extension.
# SPDX-License-Identifier: BSD-3-Clause

"""Spawn multi-purpose USD/USDZ props that ship without USD RigidBodyAPI (e.g. iOS/ARKit usdz)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pxr import Usd, UsdGeom

from isaaclab.sim import schemas
from isaaclab.sim.schemas import schemas_cfg
from isaaclab.sim.spawners.from_files.from_files import _spawn_from_usd_file
from isaaclab.sim.utils.prims import clone
from isaaclab.sim.utils.stage import get_current_stage

if TYPE_CHECKING:
    from isaaclab.sim.spawners.from_files import from_files_cfg


@clone
def spawn_usd_fruit_with_rigid(
    prim_path: str,
    cfg: "from_files_cfg.UsdFileCfg",
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Like :func:`isaaclab.sim.spawners.from_files.spawn_from_usd`, but authors physics if missing.

    iOS/ARKit ``.usdz`` and many downloaded props are only visuals: no ``RigidBodyAPI``. The stock spawner
    only *modifies* rigid bodies, so it never calls ``Apply`` and PhysX has no body to track.

    This spawner reuses the internal :func:`_spawn_from_usd_file`, then:

    1. ``define_rigid_body_properties`` / ``define_mass_properties`` on the spawn root
    2. For every ``UsdGeom.Mesh`` under the root: convex-hull ``MeshCollisionAPI`` + ``CollisionAPI``
    """
    # Step 1: import USD as the built-in spawner
    _spawn_from_usd_file(prim_path, cfg.usd_path, cfg, translation, orientation, **kwargs)

    stage = get_current_stage()
    root = stage.GetPrimAtPath(prim_path)
    if not root.IsValid():
        return root  # should not happen

    # Step 2: create rigid body + mass on the root (same order as built-in mesh spawners)
    if cfg.mass_props is not None:
        schemas.define_mass_properties(prim_path, cfg.mass_props, stage=stage)
    if cfg.rigid_props is not None:
        schemas.define_rigid_body_properties(prim_path, cfg.rigid_props, stage=stage)

    # Step 3: mesh colliders (visual-only usdz has no colliders; PhysX needs at least one)
    if cfg.collision_props is not None:
        mesh_hull_cfg = schemas_cfg.ConvexHullPropertiesCfg()
        for prim in Usd.PrimRange(root):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            m = UsdGeom.Mesh(prim)
            if not m.GetPointsAttr().Get():
                continue
            mp = prim.GetPath().pathString
            schemas.define_mesh_collision_properties(mp, mesh_hull_cfg, stage=stage)
            schemas.define_collision_properties(mp, cfg.collision_props, stage=stage)

    return root
