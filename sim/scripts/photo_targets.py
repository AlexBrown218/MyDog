"""从照片测量表算出幼崽参考身体的目标比例（#3）。

输入：docs/results/issue-3-reference-body/photo_measurements.csv
  每张照片一行，比例都相对肩高（withers）。只用 authenticity=real 的照片；
  侧面照用于长度和高度，正面照只用于宽度。

做法：
  - 有周龄的数据覆盖了目标周龄（最小周龄 ≤ 目标 ≤ 最大周龄）的指标：对周龄做线性回归，取目标周龄（默认 13 周）的值；
  - 其余指标：取所有可用数据的平均值（不外推）；
  - low_confidence 列里列出的指标，这张照片的数据不参与。

用法（在 sim/ 目录下）：
    uv run python scripts/photo_targets.py
    uv run python scripts/photo_targets.py --age 13
输出的数字抄进 configs/puppy_body.toml 的 [photo_targets]。
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

CSV = Path(__file__).resolve().parents[2] / "docs" / "results" / "issue-3-reference-body" / "photo_measurements.csv"
SIDE_METRICS = [
    "chest_bottom_height", "body_length", "carpus_height", "hock_height",
    "head_length", "nose_to_eye", "head_depth", "ear_length", "tail_length", "front_leg_width",
    "belly_height", "head_top_height", "rear_pastern_angle_deg", "rear_paw_offset", "paw_length",
]
FRONT_METRICS = ["head_width", "chest_width"]


def compute_targets(age: float = 13.0, path: Path = CSV) -> dict[str, dict]:
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8")) if r["authenticity"] == "real"]
    out = {}
    for metric in SIDE_METRICS + FRONT_METRICS + ["head_depth"]:
        if metric in out:
            continue
        pts = []
        for r in rows:
            side = r["view"].startswith("side")
            if metric in SIDE_METRICS and not side and metric != "head_depth":
                continue
            if not r[metric]:
                continue
            if metric in r["low_confidence"].split(";"):
                continue
            pts.append((float(r["age_weeks"]) if r["age_weeks"] else None, float(r[metric]), r["id"]))
        aged = [(a, v) for a, v, _ in pts if a is not None]
        ages = [a for a, _ in aged]
        if not pts:
            out[metric] = {"value": None, "n": 0, "how": "no reliable data", "ids": []}
            continue
        if ages and min(ages) <= age <= max(ages) and len(set(ages)) >= 2:
            a, v = np.array(aged).T
            slope, icpt = np.polyfit(a, v, 1)
            value, how = icpt + slope * age, f"linear fit vs age at {age:g} weeks"
        else:
            value, how = float(np.mean([v for _, v, _ in pts])), "mean"
        out[metric] = {"value": round(float(value), 3), "n": len(pts), "how": how, "ids": [i for _, _, i in pts]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--age", type=float, default=13.0, help="目标周龄")
    args = ap.parse_args()
    for k, t in compute_targets(args.age).items():
        v = "  -   " if t["value"] is None else f"{t['value']:6.3f}"
        print(f"{k:20s} {v}  n={t['n']}  {t['how']:32s} {','.join(t['ids'])}")


if __name__ == "__main__":
    main()
