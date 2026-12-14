"""环境自检：版本、计算设备、犬模型能否载入，以及 MuJoCo 与 MJX 的结果是否一致。

用法（在 sim/ 目录下）：
    uv run python scripts/check_env.py            # MJX jax 后端，只与地面碰撞
    uv run python scripts/check_env.py --impl warp --collision full

退出码非 0 表示环境有问题。
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import os
import platform
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from mujoco import mjx  # noqa: E402

from mydog_sim.bodies import BODIES, load_body  # noqa: E402
from mydog_sim.dog import COLLISION_MODES, model_summary, settled_data  # noqa: E402

PACKAGES = ["jax", "jaxlib", "jax-cuda13-plugin", "mujoco", "mujoco-mjx", "dm-control", "warp-lang", "numpy"]


def versions() -> dict:
    out = {}
    for p in PACKAGES:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", choices=["jax", "warp"], default="jax")
    ap.add_argument("--body", choices=BODIES, default="dog")
    ap.add_argument("--collision", choices=COLLISION_MODES, default="floor", help="碰撞模式，见 mydog_sim.dog")
    ap.add_argument("--steps", type=int, default=200, help="MuJoCo 与 MJX 对比的步数")
    args = ap.parse_args()

    ok = True
    print(f"python   {sys.version.split()[0]} on {platform.platform()}")
    for k, v in versions().items():
        print(f"{k:18s} {v}")

    devices = jax.devices()
    print(f"jax backend {jax.default_backend()}: {[f'{d.platform}:{d.device_kind}' for d in devices]}")
    if sys.platform.startswith("linux") and jax.default_backend() != "gpu":
        print("FAIL: Linux 上 JAX 没有找到 GPU。检查 WSL 里的 nvidia-smi 和 jax-cuda13-plugin。")
        ok = False

    m = load_body(args.body, collision=args.collision)
    for k, v in model_summary(m).items():
        print(f"model.{k:14s} {v}")

    # MuJoCo C 版单线程速度，作为参照
    d = settled_data(m)
    n = 2000
    t0 = time.perf_counter()
    for _ in range(n):
        mujoco.mj_step(m, d)
    dt = time.perf_counter() - t0
    print(f"mujoco C single-thread: {n / dt:,.0f} steps/s")

    # MJX 与 C 版同起点各跑 args.steps 步，比较结果
    d_ref = settled_data(m)
    d_c = mujoco.MjData(m)
    mujoco.mj_copyData(d_c, m, d_ref)
    for _ in range(args.steps):
        mujoco.mj_step(m, d_c)

    kw = {}
    if args.impl == "warp":
        kw = {"naconmax": 256, "njmax": 1024}
    mx = mjx.put_model(m, impl=args.impl)
    dx = mjx.put_data(m, d_ref, impl=args.impl, **kw)
    step = jax.jit(mjx.step)
    t0 = time.perf_counter()
    dx = step(mx, dx)
    jax.block_until_ready(dx.qpos)
    print(f"mjx[{args.impl}] compile + first step: {time.perf_counter() - t0:.1f} s")
    for _ in range(args.steps - 1):
        dx = step(mx, dx)
    qpos_mjx = np.asarray(dx.qpos)
    if not np.all(np.isfinite(qpos_mjx)):
        print(f"FAIL: mjx[{args.impl}] 产生了非有限值")
        ok = False
    else:
        err = float(np.max(np.abs(qpos_mjx - d_c.qpos)))
        print(f"mjx[{args.impl}] vs C after {args.steps} steps: max |dqpos| = {err:.2e}")
        # 两者浮点精度不同（MJX 默认 float32），这里只拦明显错误
        if err > 1e-1:
            print("FAIL: MJX 与 MuJoCo C 版结果差异过大")
            ok = False

    print("OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
