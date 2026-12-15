"""给 AI4Animation 犬类动捕数据逐帧打动作标签，并挑出各类动作的代表片段（#4）。

数据本身没有标签。这里只用骨骼运动学特征判断，规则写在 CLASSIFY 里，阈值都按这只狗的
站立髋高 h（数据里自动估计）归一化，便于换数据时复用：

  - 速度 v：髋（Hips）的水平速度，0.25 s 滑动平均；用无量纲速度 v / sqrt(g·h)（弗劳德数的平方根）分档；
  - 姿态：髋高、胸高（Spine1）相对站立值的比例；身体侧倾角（左右髋关节、左右肩关节连线与水平面的夹角）；
  - 步态：小跑时对角两腿同步，用左前爪与右后爪高度的相关系数区分慢走和小跑。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mydog_sim.bvh import Motion, forward_kinematics

G = 9.81

# 规则阈值（无量纲）。速度档：犬类步态转换的弗劳德数文献值约在 0.3–0.5（慢走→小跑），
# 这里按本数据的实际分布确定（见 docs/results/issue-4-mocap-retarget.md）：
#   - 对角同步（小跑的特征）集中在 v/sqrt(gh) 0.55–1.15；更快时对角反相，是跑跳步；
#   - 静止时髋（腰荐部）低于站立高度的 35% 而背中段仍在 45% 以上 = 坐；背中段低于 45% 且身体没有侧倒
#     （侧倾 < 30°）= 趴（胸着地、四肢收在身下或前伸）；侧倒躺着不算"趴"。
CLASSIFY = {
    "walk_speed": (0.15, 0.50),  # v / sqrt(g h)
    "trot_speed": (0.55, 1.15),
    "trot_diag_corr": 0.4,  # 左前爪与右后爪高度相关系数，小跑时接近 1
    "sit_hips": 0.35,  # 坐：髋高 / 站立髋高 低于此值
    "sit_chest": 0.45,  # 坐：背中段高 / 站立值 高于此值（前腿撑着）
    "lie_chest": 0.45,  # 趴：背中段高 / 站立值 低于此值
    "lie_hips": 0.55,
    "lie_roll_deg": 30.0,  # 趴：侧倾角低于此值
    "still_speed": 0.05,  # 坐、趴时几乎不动（v / sqrt(g h)）
    "rise_from": 0.40,  # 起身：髋高从低于此值……
    "rise_to": 0.85,  # ……在 rise_window 秒内升到高于此值
    "rise_window": 3.0,
}


@dataclass
class Features:
    t: np.ndarray
    speed: np.ndarray  # m/s
    froude_speed: np.ndarray  # v / sqrt(g h)
    hips_rel: np.ndarray
    chest_rel: np.ndarray
    diag_corr: np.ndarray  # 滑动窗口内左前爪与右后爪高度的相关系数
    roll_deg: np.ndarray  # 身体侧倾角
    h_stand: float
    chest_stand: float


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return x
    k = np.ones(n) / n
    pad = np.pad(x, (n // 2, n - 1 - n // 2), mode="edge")
    return np.convolve(pad, k, mode="valid")


def _rolling_corr(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(a), np.nan)
    for i in range(len(a)):
        lo, hi = max(0, i - n // 2), min(len(a), i + n // 2)
        x, y = a[lo:hi], b[lo:hi]
        if x.std() > 1e-4 and y.std() > 1e-4:
            out[i] = np.corrcoef(x, y)[0, 1]
    return out


def features(m: Motion) -> Features:
    pos, _, end = forward_kinematics(m)
    idx = {n: i for i, n in enumerate(m.names)}
    fps = m.fps
    hips = pos[:, idx["Hips"]]
    chest = pos[:, idx["Spine1"]]
    v = np.linalg.norm(np.gradient(hips[:, :2], axis=0), axis=1) * fps
    v = _smooth(v, int(0.25 * fps))
    moving = v > 0.3
    h_stand = float(np.median(hips[moving, 2])) if moving.sum() > fps else float(np.percentile(hips[:, 2], 90))
    c_stand = float(np.median(chest[moving, 2])) if moving.sum() > fps else float(np.percentile(chest[:, 2], 90))
    axes = [pos[:, idx[f"Left{j}"]] - pos[:, idx[f"Right{j}"]] for j in ("Arm", "UpLeg")]
    roll = np.mean([np.degrees(np.arcsin(np.clip(np.abs(a[:, 2]) / np.linalg.norm(a, axis=1), 0, 1))) for a in axes], axis=0)
    lf = end[:, idx["LeftHand"], 2]
    rh = end[:, idx["RightFoot"], 2]
    return Features(
        t=np.arange(len(m.frames)) / fps,
        speed=v,
        froude_speed=v / np.sqrt(G * h_stand),
        hips_rel=hips[:, 2] / h_stand,
        chest_rel=chest[:, 2] / c_stand,
        diag_corr=_rolling_corr(lf, rh, int(1.0 * fps)),
        roll_deg=roll,
        h_stand=h_stand,
        chest_stand=c_stand,
    )


LABELS = ("walk", "trot", "sit", "lie", "stand_up", "other")


def label_frames(f: Features) -> np.ndarray:
    c = CLASSIFY
    fps = 1.0 / (f.t[1] - f.t[0])
    lab = np.full(len(f.t), "other", dtype=object)
    still = f.froude_speed < c["still_speed"]
    lab[still & (f.hips_rel < c["sit_hips"]) & (f.chest_rel >= c["sit_chest"])] = "sit"
    lab[still & (f.hips_rel < c["lie_hips"]) & (f.chest_rel < c["lie_chest"]) & (f.roll_deg < c["lie_roll_deg"])] = "lie"
    upright = f.hips_rel > c["rise_to"]
    fs = f.froude_speed
    lab[upright & (fs >= c["walk_speed"][0]) & (fs < c["walk_speed"][1])] = "walk"
    trot = upright & (fs >= c["trot_speed"][0]) & (fs < c["trot_speed"][1]) & (f.diag_corr > c["trot_diag_corr"])
    lab[trot] = "trot"
    # 起身：髋高从低于 rise_from 的最后一帧，到 rise_window 秒内第一次高于 rise_to 的帧
    win = int(c["rise_window"] * fps)
    i = 0
    while i < len(f.t):
        if f.hips_rel[i] < c["rise_from"] and (i + 1 == len(f.t) or f.hips_rel[i + 1] >= c["rise_from"]):
            up = np.flatnonzero(f.hips_rel[i:i + win] > c["rise_to"])
            if len(up):
                lab[i:i + up[0] + 1] = "stand_up"
                i += up[0]
        i += 1
    return lab


def segments(lab: np.ndarray, fps: float, min_s: float = 1.0) -> list[tuple[str, int, int]]:
    """连续同标签的片段 (标签, 起始帧, 结束帧)，短于 min_s 秒的丢掉。"""
    out = []
    start = 0
    for i in range(1, len(lab) + 1):
        if i == len(lab) or lab[i] != lab[start]:
            if lab[start] != "other" and (i - start) / fps >= min_s:
                out.append((str(lab[start]), start, i))
            start = i
    return out
