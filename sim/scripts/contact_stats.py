"""统计犬模型的接触数和约束行数，用来设定 warp 后端的预留上限。

用 MuJoCo C 版从落地状态开始仿真，分别在零控制和随机控制下记录
每步的接触数（ncon）和约束行数（nefc）。随机控制跑多个种子，报告所有种子合起来的平均值和最大值。
bench_parallel.py 的 --nacon-per-world 和 --njmax 默认值，就是按这里的最大值留余量定的。

用法（在 sim/ 目录下）：
    uv run python scripts/contact_stats.py
    uv run python scripts/contact_stats.py --seconds 60 --seeds 10
"""

from __future__ import annotations

import argparse

import mujoco
import numpy as np

from mydog_sim.bodies import BODIES, load_body
from mydog_sim.dog import COLLISION_MODES, settled_data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", choices=BODIES, default="dog")
    ap.add_argument("--seconds", type=float, default=30.0, help="每个种子仿真的时长")
    ap.add_argument("--seeds", type=int, default=5, help="随机控制跑几个种子")
    ap.add_argument("--hold", type=int, default=20, help="随机控制每隔多少步换一次")
    args = ap.parse_args()

    for mode in COLLISION_MODES:
        m = load_body(args.body, collision=mode)
        lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
        n = int(round(args.seconds / m.opt.timestep))

        def rollout(rng: np.random.Generator | None) -> tuple[np.ndarray, np.ndarray]:
            d = settled_data(m)
            ncon, nefc = np.empty(n, int), np.empty(n, int)
            for i in range(n):
                if rng is not None and i % args.hold == 0:
                    d.ctrl[:] = rng.uniform(lo, hi)
                mujoco.mj_step(m, d)
                ncon[i], nefc[i] = d.ncon, d.nefc
            return ncon, nefc

        cases = {"zero ctrl": [rollout(None)]}
        # 每个模式、每个种子各用独立的随机数流，结果与运行顺序无关
        cases[f"random x{args.seeds}"] = [rollout(np.random.default_rng(s)) for s in range(args.seeds)]
        for label, runs in cases.items():
            ncon = np.concatenate([r[0] for r in runs])
            nefc = np.concatenate([r[1] for r in runs])
            print(
                f"{mode:5s} {label:11s}  ncon mean {ncon.mean():5.1f} max {ncon.max():4d} | "
                f"nefc mean {nefc.mean():6.1f} max {nefc.max():4d}"
            )


if __name__ == "__main__":
    main()
