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
    ABS_RESIDUAL_SCALE, METRICS, POSE_KEYS, POSE_PENALTY_DEG, REPORT_METRICS, SHAPE_KEYS, compute_shape, shape_params, load_base, load_config, model_metrics, shape_metrics, write_shape,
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

    ns = len(SHAPE_KEYS)

    def params_of(x):
        # 形状系数在对数空间里拟合（保证为正）；站姿角度以 30° 为单位线性拟合
        p = dict(zip(SHAPE_KEYS, np.exp(x[:ns])))
        p.update(zip(POSE_KEYS, 30.0 * x[ns:]))
        return p

    def residual(k, got):
        if k in ABS_RESIDUAL_SCALE:
            return (got - targets[k]) / ABS_RESIDUAL_SCALE[k]
        return got / targets[k] - 1

    def residuals(x):
        p = params_of(x)
        r = shape_metrics(base, compute_shape(base, p, cfg))["ratios"]
        fit = [residual(k, r[k]) for k in METRICS]
        penalty = [0.05 * p[k] / POSE_PENALTY_DEG for k in POSE_KEYS]  # 轻微偏好小转角
        return np.array(fit + penalty)

    t0 = time.perf_counter()
    lo = np.r_[np.full(ns, np.log(0.2)), np.full(len(POSE_KEYS), -2.0)]
    hi = np.r_[np.full(ns, np.log(5.0)), np.full(len(POSE_KEYS), 2.0)]
    # 从配置里已有的系数出发（第一次运行时是 1 和 0），收敛更稳
    p0 = shape_params(cfg)
    x0 = np.r_[np.log([p0[k] for k in SHAPE_KEYS]), np.array([p0[k] for k in POSE_KEYS]) / 30.0]
    x0 = np.clip(x0, lo + 1e-6, hi - 1e-6)
    # 指标里有取最大/最小值的量法，不完全光滑：数值求导步长取大一些（1e-3）
    sol = least_squares(residuals, x0, bounds=(lo, hi), x_scale="jac", diff_step=1e-3,
                        xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=400)
    params = params_of(sol.x)
    final = shape_metrics(base, compute_shape(base, params, cfg))["ratios"]
    adult = model_metrics(base, base.adult)["ratios"]
    print(f"fit: {sol.nfev} evaluations, {time.perf_counter() - t0:.1f} s, status {sol.status}: {sol.message}")
    print(f"\n{'metric':22s} {'dm_control':>10s} {'target':>8s} {'fitted':>8s} {'error':>7s}")
    for k in REPORT_METRICS:
        note = "" if k in METRICS else "  (report only)"
        err = f"{final[k] - targets[k]:+7.3f}" if k in ABS_RESIDUAL_SCALE else f"{final[k] / targets[k] - 1:+7.1%}"
        print(f"{k:22s} {adult[k]:10.3f} {targets[k]:8.3f} {final[k]:8.3f} {err}{note}")
    print("\nshape parameters:")
    for k in SHAPE_KEYS + POSE_KEYS:
        print(f"  {k:16s} {params[k]:.4f}")
    if not args.dry_run:
        write_shape(params)
        print("\nwritten to configs/puppy_body.toml [shape]")


if __name__ == "__main__":
    main()
