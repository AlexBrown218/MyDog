"""拟合幼崽参考身体的形状系数（#3）。

在 dm_control 犬模型上调各部位的缩放系数（mydog_sim.puppy.SHAPE_KEYS），
使按照片量法量出的比例（mydog_sim.puppy.metrics）等于配置 [photo_targets] 里的目标。
另加一个约束 back_level：背线高低（臀部最高点 / 肩高）保持 dm_control 犬的比例（照片里背线大致水平）。

结果写回 configs/puppy_body.toml 的 [shape] 生成区。

用法（在 sim/ 目录下）：
    uv run python scripts/fit_puppy_shape.py            # 拟合并写回配置
    uv run python scripts/fit_puppy_shape.py --dry-run  # 只打印，不写回
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from scipy.optimize import least_squares

from mydog_sim.puppy import (
    METRICS, REPORT_METRICS, SHAPE_KEYS, compute_shape, load_base, load_config, model_metrics, shape_metrics, write_shape,
)


def targets_for(base, cfg) -> dict[str, float]:
    t = dict(cfg["photo_targets"])
    t["back_level"] = model_metrics(base, base.adult)["ratios"]["back_level"]
    missing = [k for k in REPORT_METRICS if k not in t]
    if missing:
        raise ValueError(f"missing targets: {missing}")
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    base = load_base()
    targets = targets_for(base, cfg)

    def params_of(x):
        return dict(zip(SHAPE_KEYS, np.exp(x)))

    def residuals(x):
        r = shape_metrics(base, compute_shape(base, params_of(x), cfg))["ratios"]
        return np.array([r[k] / targets[k] - 1 for k in METRICS])

    t0 = time.perf_counter()
    sol = least_squares(residuals, np.zeros(len(SHAPE_KEYS)), bounds=(np.log(0.2), np.log(5.0)), x_scale=0.3)
    params = params_of(sol.x)
    final = shape_metrics(base, compute_shape(base, params, cfg))["ratios"]
    adult = model_metrics(base, base.adult)["ratios"]
    print(f"fit: {sol.nfev} evaluations, {time.perf_counter() - t0:.1f} s, status {sol.status}: {sol.message}")
    print(f"\n{'metric':22s} {'dm_control':>10s} {'target':>8s} {'fitted':>8s} {'error':>7s}")
    for k in REPORT_METRICS:
        note = "" if k in METRICS else "  (report only)"
        print(f"{k:22s} {adult[k]:10.3f} {targets[k]:8.3f} {final[k]:8.3f} {final[k] / targets[k] - 1:+7.1%}{note}")
    print("\nshape parameters:")
    for k in SHAPE_KEYS:
        print(f"  {k:16s} {params[k]:.4f}")
    if not args.dry_run:
        write_shape(params)
        print("\nwritten to configs/puppy_body.toml [shape]")


if __name__ == "__main__":
    main()
