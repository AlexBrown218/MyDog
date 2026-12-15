"""重定向管线的恒等测试（#4）：确认管线本身不引入误差。

1. 旋转迁移恒等（成年犬 → 成年犬）：把动捕骨骼迁移到它自己身上（目标站姿 = 动捕的参考站姿），
   结果应与原数据完全一致（只差地面高度的平移）。
2. 逆运动学恒等：让目标身体自己做一段平滑的动作（各铰链关节在默认站姿附近按正弦摆动，身体向前走并转弯，
   整段抬到不穿地），取出关键点，再用逆运动学解回去。
   - solver：关掉姿态正则和地面项、每帧迭代 60 次，只检查求解器，残差应接近 0；
   - default：和正式重定向相同的设置（有姿态正则和地面项，每帧 15 次），残差是这些正则项带来的偏差。
   成年犬（dm_control dog）和幼崽各做一次。

用法（在 sim/ 目录下，先运行 scripts/download_ai4animation.py）：
    uv run python scripts/retarget_identity.py
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np

from mydog_sim.bodies import load_body
from mydog_sim.bvh import parse
from mydog_sim.retarget import (
    KEYPOINTS, Retargeter, floor_clearance, floor_height, load_reference, model_keypoints, source_keypoints,
    transfer_keypoints,
)

DATA = Path(__file__).resolve().parents[1] / "data" / "ai4animation" / "MotionCapture"


def transfer_identity(bvh_path: Path) -> float:
    """动捕迁移到它自己身上，与原关键点的最大偏差（米）。"""
    ref = load_reference(DATA)
    motion = parse(bvh_path)
    out = transfer_keypoints(motion, ref, ref.points)
    src = source_keypoints(motion)
    src[:, :, 2] -= floor_height(src)
    return float(np.abs(out - src).max())


def synthetic_motion(m: mujoco.MjModel, seconds: float = 3.0, fps: float = 60.0, amp: float = 0.25,
                     seed: int = 0) -> np.ndarray:
    """目标身体的一段平滑动作 qpos (F, nq)：铰链关节在默认站姿附近按正弦摆动（幅度为关节范围的 amp 倍）。"""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * fps)) / fps
    Q = np.tile(m.qpos0, (len(t), 1))
    for j in range(m.njnt):
        if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        a = m.jnt_qposadr[j]
        lo, hi = m.jnt_range[j] if m.jnt_limited[j] else (-0.5, 0.5)
        A = amp * (hi - lo) / 2
        Q[:, a] = np.clip(m.qpos0[a] + A * np.sin(2 * np.pi * rng.uniform(0.3, 1.5) * t + rng.uniform(0, 2 * np.pi)), lo, hi)
    # 身体：以 0.3 m/s 向前走，同时慢慢转弯
    yaw = 0.4 * t
    Q[:, 0] += 0.3 * np.cumsum(np.cos(yaw)) / fps
    Q[:, 1] += 0.3 * np.cumsum(np.sin(yaw)) / fps
    for f, y in enumerate(yaw):
        qz = np.array([np.cos(y / 2), 0, 0, np.sin(y / 2)])
        mujoco.mju_mulQuat(Q[f, 3:7], qz, m.qpos0[3:7])
    # 整段抬高到不穿地（幼崽的 qpos0 本身脚趾陷进地面约 9 mm）
    d = mujoco.MjData(m)
    lowest = np.inf
    for q in Q:
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        lowest = min(lowest, floor_clearance(m, d))
    Q[:, 2] += max(0.0, -lowest) + 1e-3
    return Q


def ik_identity(m: mujoco.MjModel, Q: np.ndarray, rt: Retargeter, iters: int) -> dict:
    d = mujoco.MjData(m)
    targets = np.zeros((len(Q), len(KEYPOINTS), 3))
    for f, q in enumerate(Q):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        targets[f] = model_keypoints(m, d)
    t0 = time.perf_counter()
    _, res = rt.run(targets, iters=iters)
    dt = time.perf_counter() - t0
    err = np.linalg.norm(res, axis=2) * 1000  # mm
    return {"frames": len(Q), "mean_mm": float(err.mean()), "p95_mm": float(np.percentile(err, 95)),
            "max_mm": float(err.max()), "ms_per_frame": 1000 * dt / len(Q)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bvh", default="D1_009_KAN01_002.bvh", help="做旋转迁移恒等的文件（在 MotionCapture/ 里）")
    ap.add_argument("--bodies", default="dog,puppy")
    ap.add_argument("--out", type=Path, help="把结果写成 JSON")
    args = ap.parse_args()
    out: dict = {"transfer_identity_max_abs_m": transfer_identity(DATA / args.bvh), "ik_identity": {}}
    for body in args.bodies.split(","):
        m = load_body(body, "full")
        Q = synthetic_motion(m)
        out["ik_identity"][body] = {
            "solver": ik_identity(m, Q, Retargeter(m, posture_weight=0.0, floor_weight=0.0), iters=60),
            "default": ik_identity(m, Q, Retargeter(m), iters=15),
        }
    text = json.dumps(out, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
