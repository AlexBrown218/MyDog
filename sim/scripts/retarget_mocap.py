"""把 AI4Animation 犬类动捕重定向到幼崽参考身体，并统计误差（#4）。

每类动作挑一段代表片段（mydog_sim.mocap_segments 的规则）：
  - walk / trot：该类最长的连续片段，最多取 5 s；
  - sit / lie：从静止姿态开始前 2 s（坐下、趴下的过程）到开始后 2 s；
  - stand_up：最长的一次起身，前后各多取 0.5 s。
分别重定向到幼崽（puppy）和 dm_control 成年犬（dog）。成年犬和动捕里的狗体型接近，用来区分
"体型差异"和"两套骨骼自由度不同"各自带来的误差。

统计：
  - 关键点残差（逆运动学贴合迁移后关键点的程度，按部位分组）；
  - 爪子：动捕里爪子着地（retarget.source_contacts）的帧，模型爪子的水平速度（打滑）
    和高度（相对贴地站姿的爪子高度，正为悬空）；动捕自身按同样比例缩放后的打滑速度作对照；
  - 穿地：所有碰撞体与地面的最大穿透深度，以及穿透超过 5 mm 的帧比例；
  - 关节限位：每帧顶到限位（1 mrad 以内）的铰链关节，按关节统计帧比例。

AI4Animation 犬类数据是 CC BY-NC 4.0：重定向结果只能用于研究阶段。

用法（在 sim/ 目录下，先运行 scripts/download_ai4animation.py）：
    uv run python scripts/retarget_mocap.py                    # 统计 + 幼崽分帧图
    uv run python scripts/retarget_mocap.py --find-reference   # 重新挑选参考站姿
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

from mydog_sim.bodies import load_body
from mydog_sim.bvh import parse
from mydog_sim.mocap_segments import features, label_frames, segments
from mydog_sim.retarget import (
    NAMES, PAW_IDX, PAWS, Retargeter, grounded_rest_keypoints, heading, load_reference, lock_contacts,
    model_keypoints, source_contacts, source_keypoints, standing_score, transfer_keypoints,
)

SIM_DIR = Path(__file__).resolve().parents[1]
DATA = SIM_DIR / "data" / "ai4animation" / "MotionCapture"
OUT = SIM_DIR / "outputs" / "retarget"
RESULTS = SIM_DIR.parent / "docs" / "results" / "issue-4-mocap-retarget"
CATEGORIES = ("walk", "trot", "sit", "lie", "stand_up")
GROUPS = {
    "paws": list(PAWS),
    "legs": [n for n in NAMES if n.split("_")[0] in ("shoulder", "elbow", "wrist", "hip", "knee", "hock")],
    "spine_head": ["hips", "chest", "neck", "head", "nose"],
    "scapula": ["scapula_L", "scapula_R"],
    "tail": ["tail_base", "tail_mid", "tail_tip"],
}


def find_reference() -> None:
    best = []
    for p in sorted(DATA.glob("*.bvh")):
        s = standing_score(parse(p))
        i = int(np.argmin(s))
        best.append((float(s[i]), p.name, i))
    best.sort()
    for b in best[:5]:
        print(f"score {b[0]:.3f}  {b[1]} frame {b[2]}")
    print(f"REFERENCE_POSE = {best[0][1:]!r}")


def pick_clips() -> dict[str, tuple[str, int, int]]:
    """每类动作的代表片段：(文件, 起始帧, 结束帧)。"""
    best: dict[str, tuple[float, str, int, int]] = {}
    for p in sorted(DATA.glob("*.bvh")):
        m = parse(p)
        lab = label_frames(features(m))
        fps = m.fps
        for cat, a, b in segments(lab, fps, 0.5):
            dur = (b - a) / fps
            if cat in ("walk", "trot"):
                b = min(b, a + int(5 * fps))
            elif cat in ("sit", "lie"):
                if a < int(2 * fps):
                    continue  # 片段开始前没有"坐下 / 趴下"的过程
                a, b = a - int(2 * fps), min(b, a + int(2 * fps))
            elif cat == "stand_up":
                a, b = max(0, a - int(0.5 * fps)), min(len(lab), b + int(0.5 * fps))
            if cat not in best or dur > best[cat][0]:
                best[cat] = (dur, p.name, a, b)
    return {c: best[c][1:] for c in CATEGORIES if c in best}


def evaluate(m: mujoco.MjModel, Q: np.ndarray, res: np.ndarray, contact: np.ndarray,
             src_paws: np.ndarray, scale: float, fps: float, withers: float) -> dict:
    err = np.linalg.norm(res, axis=2) * 1000  # mm
    out: dict = {"frames": len(Q), "seconds": len(Q) / fps}
    for g, ks in GROUPS.items():
        e = err[:, [NAMES.index(k) for k in ks]]
        out[f"{g}_mean_mm"] = float(e.mean())
        out[f"{g}_p95_mm"] = float(np.percentile(e, 95))
    out["all_mean_pct_withers"] = float(err.mean() / 1000 / withers * 100)
    out["per_keypoint_mean_mm"] = {n: round(float(v), 1) for n, v in zip(NAMES, err.mean(0))}

    d = mujoco.MjData(m)
    paw_rest = grounded_rest_keypoints(m)[PAW_IDX, 2]
    P = np.zeros((len(Q), 4, 3))
    pen = np.zeros(len(Q))
    lim: Counter = Counter()
    hinge = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and m.jnt_limited[j]]
    for f, q in enumerate(Q):
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        P[f] = model_keypoints(m, d)[PAW_IDX]
        floor_d = [d.contact[i].dist for i in range(d.ncon) if 0 in (d.contact[i].geom1, d.contact[i].geom2)]
        pen[f] = max(0.0, -min(floor_d)) if floor_d else 0.0
        for j in hinge:
            v = q[m.jnt_qposadr[j]]
            if min(v - m.jnt_range[j, 0], m.jnt_range[j, 1] - v) < 1e-3:
                lim[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)] += 1
    c = contact[1:-1]
    v_model = np.linalg.norm(P[2:, :, :2] - P[:-2, :, :2], axis=2) * fps / 2
    v_src = np.linalg.norm(src_paws[2:, :, :2] - src_paws[:-2, :, :2], axis=2) * fps / 2 * scale
    out["contact_frames_pct"] = float(100 * contact.mean())
    if c.any():
        out["paw_slip_mm_s"] = float(1000 * v_model[c].mean())
        out["paw_slip_source_scaled_mm_s"] = float(1000 * v_src[c].mean())
        out["paw_stance_height_mm"] = float(1000 * (P[:, :, 2] - paw_rest)[contact].mean())
        out["paw_stance_height_p95_abs_mm"] = float(1000 * np.percentile(np.abs(P[:, :, 2] - paw_rest)[contact], 95))
    out["floor_penetration_max_mm"] = float(1000 * pen.max())
    out["frames_penetration_over_5mm_pct"] = float(100 * (pen > 0.005).mean())
    out["joints_at_limit_pct"] = {k: round(100 * v / len(Q), 1) for k, v in lim.most_common(8)}
    return out


def render_strip(m: mujoco.MjModel, clips: dict[str, np.ndarray], out: Path, n: int = 5) -> None:
    from PIL import Image, ImageDraw

    W, H = 256, 200
    canvas = Image.new("RGB", (W * n, H * len(clips)), "white")
    dr = ImageDraw.Draw(canvas)
    d = mujoco.MjData(m)
    pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    with mujoco.Renderer(m, H, W) as r:
        for row, (cat, Q) in enumerate(clips.items()):
            # 每格机位都在身体正左侧
            for c, f in enumerate(np.linspace(0, len(Q) - 1, n).astype(int)):
                d.qpos[:] = Q[f]
                mujoco.mj_forward(m, d)
                yaw = np.degrees(heading(model_keypoints(m, d)))  # 髋 → 颈根；坐下时骨盆朝上，不能用骨盆朝向
                cam = mujoco.MjvCamera()
                cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                cam.lookat[:] = [d.xpos[pelvis, 0], d.xpos[pelvis, 1], 0.17]
                cam.azimuth, cam.elevation, cam.distance = yaw + 90, -12, 0.95
                r.update_scene(d, camera=cam)
                canvas.paste(Image.fromarray(r.render()), (c * W, row * H))
                dr.text((c * W + 4, row * H + 4), f"{cat} {f / 60:.1f}s", fill="white")
    canvas.quantize(colors=256, method=Image.Quantize.MEDIANCUT).save(out, optimize=True)  # 调色板 PNG，约小 4 倍


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bodies", default="puppy,dog")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--find-reference", action="store_true")
    ap.add_argument("--render-only", action="store_true", help="只用 outputs/retarget/puppy/ 里已有的结果重画分帧图")
    args = ap.parse_args()
    if args.find_reference:
        find_reference()
        return
    if args.render_only:
        Qs = {c: np.load(OUT / "puppy" / f"{c}.npz")["qpos"] for c in CATEGORIES}
        render_strip(load_body("puppy", "full"), Qs, RESULTS / "filmstrip.png")
        return

    from mydog_sim.puppy import load_base, model_metrics

    ref = load_reference(DATA)
    clips = pick_clips()
    print("clips:", json.dumps({c: [f, a, b] for c, (f, a, b) in clips.items()}))
    stats = {"reference_hips_height_m": ref.hips_height,
             "clips": {c: {"file": f, "start_frame": a, "end_frame": b} for c, (f, a, b) in clips.items()},
             "bodies": {}}
    puppy_Q = {}
    for body in args.bodies.split(","):
        m = load_body(body, "full")
        withers = model_metrics(load_base(), m)["abs"]["withers_height"]
        rest = grounded_rest_keypoints(m)
        scale = rest[0, 2] / ref.hips_height
        rt = Retargeter(m)
        stats["bodies"][body] = {"withers_m": withers, "root_scale": scale, "segments": {}}
        for cat, (fname, a, b) in clips.items():
            motion = parse(DATA / fname)
            src = source_keypoints(motion)
            contact = source_contacts(src, motion.fps)[a:b]
            targets = lock_contacts(transfer_keypoints(motion, ref, rest)[a:b], contact, rest[PAW_IDX, 2])
            t0 = time.perf_counter()
            Q, res = rt.run(targets, contact)
            ms = 1000 * (time.perf_counter() - t0) / len(Q)
            s = evaluate(m, Q, res, contact, src[a:b][:, PAW_IDX], scale, motion.fps, withers)
            s["ik_ms_per_frame"] = ms
            stats["bodies"][body]["segments"][cat] = s
            (OUT / body).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(OUT / body / f"{cat}.npz", qpos=Q, targets=targets, fps=motion.fps, source=fname, start=a)
            print(f"{body:6s} {cat:9s} {s['seconds']:4.1f}s paws {s['paws_mean_mm']:5.1f} legs {s['legs_mean_mm']:5.1f} "
                  f"spine {s['spine_head_mean_mm']:5.1f} scap {s['scapula_mean_mm']:5.1f} tail {s['tail_mean_mm']:5.1f} mm | "
                  f"slip {s.get('paw_slip_mm_s', 0):5.1f} (src {s.get('paw_slip_source_scaled_mm_s', 0):5.1f}) mm/s "
                  f"stance h {s.get('paw_stance_height_mm', 0):+5.1f} mm | pen {s['floor_penetration_max_mm']:4.1f} mm "
                  f"({s['frames_penetration_over_5mm_pct']:4.1f}%) | {ms:.1f} ms/f")
            print(f"         limits: {s['joints_at_limit_pct']}")
            if body == "puppy":
                puppy_Q[cat] = Q
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "retarget_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    if puppy_Q and not args.no_render:
        render_strip(load_body("puppy", "full"), puppy_Q, RESULTS / "filmstrip.png")
        print(f"rendered {RESULTS / 'filmstrip.png'}")


if __name__ == "__main__":
    main()
