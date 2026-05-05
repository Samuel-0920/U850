#!/usr/bin/env python3
"""汇总 eval `--trace_log` 产出的 CSV（支持多 seed 批量）。

读取列：ee_*、obj_*、g_cmd；输出 min 水平距离、min 3D 距离、末步指标等。
用法::

    python summarize_eval_trace_csv.py /tmp/u850_seed_sweep/*_ep00.csv
    python summarize_eval_trace_csv.py --glob '/tmp/u850_seed_sweep/*_ep00.csv'
"""

from __future__ import annotations

import argparse
import csv
import glob
from pathlib import Path


def summarize_one(path: Path) -> dict[str, float | int | str]:
    rows: list[dict[str, float]] = []
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append({k: float(row[k]) for k in row})
    if not rows:
        return {"path": str(path), "steps": 0}

    import numpy as np

    ee = np.array([[x["ee_x"], x["ee_y"], x["ee_z"]] for x in rows])
    obj = np.array([[x["obj_x"], x["obj_y"], x["obj_z"]] for x in rows])
    dxy = np.sqrt((ee[:, 0] - obj[:, 0]) ** 2 + (ee[:, 1] - obj[:, 1]) ** 2)
    d3 = np.sqrt(np.sum((ee - obj) ** 2, axis=1))
    gcmd = np.array([x["g_cmd"] for x in rows])

    imin = int(np.argmin(dxy))
    return {
        "path": str(path),
        "steps": len(rows),
        "min_dxy": float(dxy.min()),
        "min_d3": float(d3.min()),
        "argmin_dxy_step": imin,
        "final_dxy": float(dxy[-1]),
        "min_g_cmd": float(gcmd.min()),
        "mean_g_cmd_last20": float(gcmd[-20:].mean()) if len(gcmd) >= 20 else float(gcmd.mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*", help="trace CSV 路径（*_ep00.csv）")
    ap.add_argument("--glob", dest="glob_pat", default=None, help="代替 paths，如 '/tmp/sweep/*_ep00.csv'")
    args = ap.parse_args()

    paths: list[Path] = []
    if args.glob_pat:
        paths = sorted(Path(p) for p in glob.glob(args.glob_pat))
    else:
        paths = [Path(p) for p in args.paths]
    if not paths:
        raise SystemExit("请提供路径或 --glob")

    rows_out = []
    for p in paths:
        if not p.is_file():
            print(f"[skip] missing: {p}")
            continue
        rows_out.append(summarize_one(p))

    # 表格打印
    keys = ["path", "steps", "min_dxy", "min_d3", "argmin_dxy_step", "final_dxy", "min_g_cmd", "mean_g_cmd_last20"]
    print("\t".join(keys))
    for row in rows_out:
        print("\t".join(str(row.get(k, "")) for k in keys))

    if len(rows_out) >= 2:
        mdxy = [float(r["min_dxy"]) for r in rows_out if "min_dxy" in r]
        if mdxy:
            print(f"\n[summary] min_dxy best (smallest): {min(mdxy):.6f}  worst: {max(mdxy):.6f}")


if __name__ == "__main__":
    main()
