"""并行基准：GPU 上能同时跑多少个犬模型环境、每秒多少步。

对每个并行数 B，在独立子进程里：
  1. 载入 dm_control 犬模型，零控制落地 1 s 得到带接触的状态；
  2. 复制成 B 份并给关节角加一点随机扰动；
  3. jit(vmap(scan(mjx.step))) 一次跑 --steps 步，重复 --repeats 次计时；
  4. 记录吞吐量、编译时间、显存峰值、发散（NaN）的环境比例。
每个 B 用独立子进程，是为了让显存峰值互不影响，也让显存不足（OOM）不会拖垮整个测试。

用法（在 sim/ 目录下）：
    uv run python scripts/bench_parallel.py --impl jax  --collision floor
    uv run python scripts/bench_parallel.py --impl warp --collision floor
    uv run python scripts/bench_parallel.py --impl warp --collision full
    uv run python scripts/bench_parallel.py --batch-sizes 1,4,16 --steps 10   # 快速冒烟测试

结果写到 sim/outputs/bench/，并在终端打印一张 Markdown 表。
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from mydog_sim.bodies import BODIES
from mydog_sim.dog import COLLISION_MODES

DEFAULT_BATCHES = "1,16,64,256,1024,2048,4096,8192,16384,32768"
SIM_DIR = Path(__file__).resolve().parents[1]

# warp 后端每个环境预留的（接触数, 约束行数），按（身体, 碰撞模式）分别设定。
# 来自 scripts/contact_stats.py 的实测最大值（随机控制，5 个种子各 30 s），留约两倍余量：
#   dog   floor：27 / 130    full：64 / 365   （#2）
#   puppy floor：30 / 156    full：105 / 522  （#3）
# 改了身体模型后要重新统计。预留过多会白占显存，过少会丢接触。
# puppy full 取 128 / 768，余量只有 1.2 / 1.5 倍：更大的预留在 4096 个环境时会触发 CUDA graph 错误 600。
# 训练前要加溢出检查（#18）。
WARP_LIMITS = {
    ("dog", "floor"): (64, 320),
    ("dog", "full"): (128, 768),
    ("puppy", "floor"): (64, 320),
    ("puppy", "full"): (128, 768),
}


def run_single(args: argparse.Namespace) -> dict:
    """在当前进程里测一个并行数，返回一条结果。"""
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax
    import numpy as np
    from mujoco import mjx

    from mydog_sim.bodies import load_body
    from mydog_sim.dog import settled_data

    b = args.single
    m = load_body(args.body, collision=args.collision)
    if args.iterations is not None:
        m.opt.iterations = args.iterations
    if args.ls_iterations is not None:
        m.opt.ls_iterations = args.ls_iterations
    d = settled_data(m)

    kw = {}
    if args.impl == "warp":
        kw = {"naconmax": b * args.nacon_per_world, "njmax": args.njmax}
    mkw = {}
    if args.impl == "warp" and args.graph_mode is not None:
        from warp import JaxCallableGraphMode

        mkw["graph_mode"] = JaxCallableGraphMode[args.graph_mode.upper()]
    mx = mjx.put_model(m, impl=args.impl, **mkw)
    dx = mjx.put_data(m, d, impl=args.impl, **kw)

    # 复制成 b 份，铰链关节角加 ±0.02 rad 扰动（前 7 个是浮动基座的位置和四元数）
    noise = jax.random.uniform(jax.random.PRNGKey(0), (b, m.nq - 7), minval=-0.02, maxval=0.02)

    def init(n):
        return dx.replace(qpos=dx.qpos.at[7:].add(n))

    batch = jax.jit(jax.vmap(init))(noise)

    def rollout(mx, d):
        def body(d, _):
            return mjx.step(mx, d), None

        d, _ = jax.lax.scan(body, d, None, length=args.steps)
        return d

    fn = jax.jit(jax.vmap(rollout, in_axes=(None, 0)))

    t0 = time.perf_counter()
    batch = fn(mx, batch)
    jax.block_until_ready(batch.qpos)
    compile_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(args.repeats):
        batch = fn(mx, batch)
    jax.block_until_ready(batch.qpos)
    wall = time.perf_counter() - t0

    qpos = np.asarray(batch.qpos)
    diverged = float(np.mean(~np.all(np.isfinite(qpos), axis=1)))
    steps = b * args.steps * args.repeats
    sps = steps / wall

    dev = jax.devices()[0]
    stats = dev.memory_stats() or {}
    return {
        "batch": b,
        "ok": True,
        "steps_per_s": sps,
        "realtime_factor": sps * float(m.opt.timestep),
        "compile_s": compile_s,
        "wall_s": wall,
        "peak_mem_mb": stats.get("peak_bytes_in_use", 0) / 2**20 or None,
        "mem_limit_mb": stats.get("bytes_limit", 0) / 2**20 or None,
        "diverged_fraction": diverged,
    }


def environment_info(body: str, collision: str) -> dict:
    """在子进程里收集版本、设备和模型信息（父进程不导入 jax）。"""
    code = (
        "import json, importlib.metadata as md, jax, mujoco, time;"
        "from mydog_sim.bodies import load_body; from mydog_sim.dog import model_summary, settled_data;"
        "pk=['jax','jaxlib','jax-cuda13-plugin','mujoco','mujoco-mjx','dm-control','warp-lang'];"
        "v={};\n"
        "for p in pk:\n"
        "  try: v[p]=md.version(p)\n"
        "  except md.PackageNotFoundError: v[p]=None\n"
        "import sys; m=load_body(sys.argv[1], collision=sys.argv[2]); d=settled_data(m); n=2000; t=time.perf_counter()\n"
        "for _ in range(n): mujoco.mj_step(m,d)\n"
        "c=n/(time.perf_counter()-t)\n"
        "print(json.dumps({'versions':v,'backend':jax.default_backend(),"
        "'devices':[f'{x.platform}:{x.device_kind}' for x in jax.devices()],"
        "'model':model_summary(m),'mujoco_c_single_thread_steps_per_s':c}))"
    )
    out = subprocess.run([sys.executable, "-c", code, body, collision], capture_output=True, text=True, cwd=SIM_DIR)
    if out.returncode != 0:
        raise RuntimeError(out.stderr)
    info = json.loads(out.stdout.strip().splitlines()[-1])
    info["python"] = sys.version.split()[0]
    info["platform"] = platform.platform()
    info["cpu_count"] = os.cpu_count()
    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20,
        )
        info["nvidia_smi"] = smi.stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        info["nvidia_smi"] = None
    return info


def run_sweep(args: argparse.Namespace) -> int:
    batches = [int(x) for x in args.batch_sizes.split(",")]
    info = environment_info(args.body, args.collision)
    print(f"body={args.body} impl={args.impl} collision={args.collision} backend={info['backend']} devices={info['devices']} gpu={info['nvidia_smi']}")
    print(f"MuJoCo C single-thread: {info['mujoco_c_single_thread_steps_per_s']:,.0f} steps/s")

    results = []
    for b in batches:
        cmd = [
            sys.executable, __file__, "--single", str(b), "--impl", args.impl, "--body", args.body, "--collision", args.collision,
            "--steps", str(args.steps), "--repeats", str(args.repeats),
            "--nacon-per-world", str(args.nacon_per_world), "--njmax", str(args.njmax),
        ]
        if args.graph_mode is not None:
            cmd += ["--graph-mode", args.graph_mode]
        if args.iterations is not None:
            cmd += ["--iterations", str(args.iterations)]
        if args.ls_iterations is not None:
            cmd += ["--ls-iterations", str(args.ls_iterations)]
        t0 = time.perf_counter()
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=SIM_DIR, timeout=args.timeout)
        lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
        if p.returncode == 0 and lines:
            r = json.loads(lines[-1])
        else:
            tail = (p.stderr or p.stdout).strip().splitlines()[-3:]
            oom = any("RESOURCE_EXHAUSTED" in ln or "out of memory" in ln.lower() for ln in tail)
            r = {"batch": b, "ok": False, "error": "OOM" if oom else " | ".join(tail)}
        r["total_s"] = time.perf_counter() - t0
        results.append(r)
        if r["ok"]:
            print(
                f"B={b:>6}  {r['steps_per_s']:>14,.0f} steps/s  RTF {r['realtime_factor']:>8,.1f}x  "
                f"compile {r['compile_s']:6.1f}s  peak {r['peak_mem_mb'] or 0:>8,.0f} MB  "
                f"diverged {r['diverged_fraction']:.1%}"
            )
        else:
            print(f"B={b:>6}  FAILED: {r['error']}")
            if r["error"] == "OOM":
                break  # 更大的 B 只会更缺显存

    out_dir = SIM_DIR / "outputs" / "bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = out_dir / f"{args.body}-{args.impl}-{args.collision}-{stamp}.json"
    payload = {"args": vars(args), "env": info, "results": results}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nsaved {path}")
    print(markdown_table(results))
    return 0


def markdown_table(results: list[dict]) -> str:
    rows = ["| 并行数 | 步/秒 | 实时倍数 | 编译 (s) | 显存峰值 (MB) | 发散比例 |", "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in results:
        if r["ok"]:
            rows.append(
                f"| {r['batch']} | {r['steps_per_s']:,.0f} | {r['realtime_factor']:,.1f} | "
                f"{r['compile_s']:.1f} | {r['peak_mem_mb'] or 0:,.0f} | {r['diverged_fraction']:.1%} |"
            )
        else:
            rows.append(f"| {r['batch']} | 失败：{r['error']} | | | | |")
    return "\n".join(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--impl", choices=["jax", "warp"], default="jax")
    ap.add_argument("--body", choices=BODIES, default="dog", help="dog：dm_control 成年犬；puppy：#3 幼崽参考身体")
    ap.add_argument("--collision", choices=COLLISION_MODES, default="floor", help="碰撞模式，见 mydog_sim.dog")
    ap.add_argument("--batch-sizes", default=DEFAULT_BATCHES)
    ap.add_argument("--steps", type=int, default=100, help="每次调用连续仿真的步数")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--iterations", type=int, default=None, help="覆盖模型的求解器迭代次数")
    ap.add_argument("--ls-iterations", type=int, default=None, help="覆盖线搜索迭代次数")
    ap.add_argument("--nacon-per-world", type=int, default=None, help="warp：每个环境预留的接触数，默认见 WARP_LIMITS")
    ap.add_argument("--njmax", type=int, default=None, help="warp：每个环境预留的约束行数，默认见 WARP_LIMITS")
    ap.add_argument("--graph-mode", choices=["none", "jax", "warp", "warp_staged", "warp_staged_ex"], default=None,
                    help="warp：CUDA graph 的捕获方式，默认由 MJX 决定（GPU 上为 warp）")
    ap.add_argument("--timeout", type=int, default=1800, help="单个并行数的超时（秒）")
    ap.add_argument("--single", type=int, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    nacon, njmax = WARP_LIMITS[(args.body, args.collision)]
    if args.nacon_per_world is None:
        args.nacon_per_world = nacon
    if args.njmax is None:
        args.njmax = njmax

    if args.single is not None:
        print(json.dumps(run_single(args)))
        return 0
    return run_sweep(args)


if __name__ == "__main__":
    sys.exit(main())
