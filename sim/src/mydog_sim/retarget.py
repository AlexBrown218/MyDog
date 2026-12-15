"""把 BVH 动捕重定向到 MuJoCo 身体上（#4）。

两步：
  1. 旋转迁移（transfer_keypoints）：沿 KEYPOINTS 定义的树，目标身体的每段"骨头"
     （默认站姿下相邻两个关键点之间的向量）跟着动捕里带动这段骨头的关节转动：
         v_目标(t) = R_动捕(t) · R_动捕(参考站姿)ᵀ · v_目标(默认站姿)
     参考站姿是动捕里一帧四腿站直、静止的帧（REFERENCE_POSE）。这样在参考站姿时，目标身体正好是它自己的
     默认站姿；其他帧是在它自己的站姿上叠加动捕的关节转动。两套骨骼"关节点画在哪里"的差异（比如动捕的
     髋点在骨盆中心、MuJoCo 的在腰荐部背侧）不会带进来。
     根（髋）的轨迹按站立髋高之比缩放。
  2. 着地锁定（lock_contacts）：动捕里爪子着地的每一段，目标爪子固定在原地、贴着地面。
  3. 逆运动学（Retargeter）：逐帧用阻尼最小二乘求目标身体的 qpos，使模型上对应的点（body 原点、
     site 或 geom）贴合关键点。看不到的关节（脊柱中段、尾巴中段等）由一个弱的"回到默认站姿"项约束；
     穿进地面的碰撞体被一个单边的地面项推出来；超出范围的关节角会被夹回关节限位内。

AI4Animation 犬类数据是 CC BY-NC 4.0：由它重定向出的动作只能用于研究阶段。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from mydog_sim.bvh import Motion, forward_kinematics, parse


@dataclass(frozen=True)
class Keypoint:
    name: str
    parent: str | None  # 树里的父关键点
    bvh_joint: str
    bvh_end: bool  # 用 BVH 关节的 End Site
    kind: str  # MuJoCo 里的对象类型：body / site / geom
    target: str  # MuJoCo 里的名字
    weight: float


def _leg(side: str, lr: str) -> list[Keypoint]:
    s = side
    return [
        Keypoint(f"scapula_{lr}", "chest", f"{s}Shoulder", False, "body", f"scapula_{lr}", 0.3),
        Keypoint(f"shoulder_{lr}", f"scapula_{lr}", f"{s}Arm", False, "body", f"upper_arm_{lr}", 1.0),
        Keypoint(f"elbow_{lr}", f"shoulder_{lr}", f"{s}ForeArm", False, "body", f"lower_arm_{lr}", 1.0),
        Keypoint(f"wrist_{lr}", f"elbow_{lr}", f"{s}Hand", False, "body", f"hand_{lr}", 1.0),
        Keypoint(f"front_paw_{lr}", f"wrist_{lr}", f"{s}Hand", True, "site", f"palm_{lr}", 3.0),
        Keypoint(f"hip_{lr}", "hips", f"{s}UpLeg", False, "body", f"upper_leg_{lr}", 1.0),
        Keypoint(f"knee_{lr}", f"hip_{lr}", f"{s}Leg", False, "body", f"lower_leg_{lr}", 1.0),
        Keypoint(f"hock_{lr}", f"knee_{lr}", f"{s}Foot", False, "body", f"foot_{lr}", 1.0),
        Keypoint(f"hind_paw_{lr}", f"hock_{lr}", f"{s}Foot", True, "site", f"sole_{lr}", 3.0),
    ]


# 关键点：AI4Animation 犬骨骼 ↔ dm_control 犬（及其幼崽参考身体）。按树的顺序排列（父在前）；
# 树的父子关系和 BVH 一致（chest 的 BVH 父关节 Spine 与 Hips 重合，省略）。
KEYPOINTS: list[Keypoint] = [
    Keypoint("hips", None, "Hips", False, "body", "pelvis", 1.0),  # 腰荐部
    Keypoint("chest", "hips", "Spine1", False, "body", "L_1", 1.0),  # 胸腰交界
    Keypoint("neck", "chest", "Neck", False, "body", "C_7", 1.0),  # 颈根
    Keypoint("head", "neck", "Head", False, "body", "skull", 1.0),  # 寰枕关节
    Keypoint("nose", "head", "Head", True, "geom", "skull4_collision", 1.0),  # 吻部前端（成年犬模型没有 nose）
    *_leg("Left", "L"),
    *_leg("Right", "R"),
    Keypoint("tail_base", "hips", "Tail", False, "body", "Ca_1", 0.3),
    Keypoint("tail_mid", "tail_base", "Tail1", False, "body", "Ca_8", 0.2),
    Keypoint("tail_tip", "tail_mid", "Tail1", True, "site", "tail_tip", 0.2),
]
NAMES = [kp.name for kp in KEYPOINTS]
PAWS = ("front_paw_L", "front_paw_R", "hind_paw_L", "hind_paw_R")
PAW_IDX = [NAMES.index(n) for n in PAWS]

# 参考站姿：动捕里四腿站直、静止的一帧（由 scripts/retarget_mocap.py --find-reference 在全部 51 个文件里
# 按 standing_score 选出）。除根以外各文件骨骼偏移相同，所以一帧参考姿态对所有文件通用。
REFERENCE_POSE = ("D1_055_KAN01_001.bvh", 6379)


def source_keypoints(motion: Motion) -> np.ndarray:
    """动捕里各关键点的世界坐标 (F, K, 3)，米、z 朝上。"""
    pos, _, end = forward_kinematics(motion)
    return _gather(motion, pos, end)


def _gather(motion: Motion, pos: np.ndarray, end: np.ndarray) -> np.ndarray:
    idx = {n: i for i, n in enumerate(motion.names)}
    out = np.zeros((pos.shape[0], len(KEYPOINTS), 3))
    for k, kp in enumerate(KEYPOINTS):
        out[:, k] = (end if kp.bvh_end else pos)[:, idx[kp.bvh_joint]]
    return out


def owners(motion: Motion) -> list[int | None]:
    """每个关键点到父关键点那段骨头由哪个 BVH 关节带动：End Site 是关节自己，其他是 BVH 父关节。"""
    idx = {n: i for i, n in enumerate(motion.names)}
    out: list[int | None] = []
    for kp in KEYPOINTS:
        if kp.parent is None:
            out.append(None)
            continue
        j = idx[kp.bvh_joint]
        out.append(j if kp.bvh_end else motion.joints[j].parent)
    return out


def heading(points: np.ndarray) -> np.ndarray:
    """朝向角（髋 → 颈根的水平方向），points: (..., K, 3)。"""
    d = points[..., NAMES.index("neck"), :2] - points[..., NAMES.index("hips"), :2]
    return np.arctan2(d[..., 1], d[..., 0])


def _rz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def floor_height(points: np.ndarray) -> float:
    """动捕文件的地面高度：四个爪子末端高度的第 2 百分位。各次采集的地面标定不同。"""
    return float(np.percentile(points[:, PAW_IDX, 2], 2))


@dataclass
class Reference:
    rot: np.ndarray  # 参考站姿下各 BVH 关节的世界旋转 (J, 3, 3)，朝向已转到 +x
    hips_height: float  # 参考站姿髋高（相对该文件地面）
    points: np.ndarray  # 参考站姿关键点 (K, 3)，朝向 +x，髋在原点正上方，地面 z=0


def reference_from_frame(motion: Motion, frame: int) -> Reference:
    pos, rot, end = forward_kinematics(motion)
    pts = _gather(motion, pos, end)
    floor = floor_height(pts)
    Rz = _rz(-heading(pts[frame]))
    p = (Rz @ (pts[frame] - pts[frame, 0] * np.array([1, 1, 0])).T).T
    p[:, 2] -= floor
    return Reference(rot=Rz @ rot[frame], hips_height=float(p[0, 2]), points=p)


def load_reference(data_dir: str | Path) -> Reference:
    f, frame = REFERENCE_POSE
    return reference_from_frame(parse(Path(data_dir) / f), frame)


def standing_score(motion: Motion) -> np.ndarray:
    """每帧"像不像四腿站直静止"的分数（越小越像），不满足条件的帧为 inf。

    条件：髋水平速度 < 0.05 m/s，髋高在本文件站立髋高 ±3% 内，四个爪子都在地面 2 cm 以内。
    分数：四条腿的肢根（肩 / 髋关节）到爪子的水平距离之和 + 左右不对称量 + 前后 1 s 内朝向的变化，
    即腿越竖直、身体越正、越稳越好（幼崽的默认站姿就是这样）。
    """
    pts = source_keypoints(motion)
    fps = motion.fps
    floor = floor_height(pts)
    hips = pts[:, 0]
    v = np.linalg.norm(np.gradient(hips[:, :2], axis=0), axis=1) * fps
    moving = v > 0.3
    h_stand = np.median(hips[moving, 2]) if moving.sum() > fps else np.percentile(hips[:, 2], 90)
    paws_low = (pts[:, PAW_IDX, 2] - floor < 0.02).all(axis=1)
    ok = (v < 0.05) & (np.abs(hips[:, 2] / h_stand - 1) < 0.03) & paws_low
    roots = [NAMES.index(n) for n in ("shoulder_L", "shoulder_R", "hip_L", "hip_R")]
    tilt = np.linalg.norm(pts[:, roots, :2] - pts[:, PAW_IDX, :2], axis=2).sum(axis=1)
    yaw = np.unwrap(heading(pts))
    n = int(fps)
    wob = np.array([np.ptp(yaw[max(0, i - n): i + n]) for i in range(len(yaw))])
    # 左右对称：在"髋 → 颈根"坐标系里，每对左右点的中点偏离中线的距离
    c, s = np.cos(yaw), np.sin(yaw)
    rel = pts[:, :, :2] - hips[:, None, :2]
    lateral = -s[:, None] * rel[..., 0] + c[:, None] * rel[..., 1]
    asym = sum(np.abs(lateral[:, NAMES.index(f"{n}_L")] + lateral[:, NAMES.index(f"{n}_R")]) / 2
               for n in ("shoulder", "front_paw", "hip", "hind_paw"))
    return np.where(ok, tilt + asym + 0.1 * wob, np.inf)


def transfer_keypoints(motion: Motion, ref: Reference, target_rest: np.ndarray) -> np.ndarray:
    """旋转迁移：动捕 → 目标身体的关键点 (F, K, 3)。target_rest: 目标身体默认站姿关键点 (K, 3)，地面 z=0。"""
    pos, rot, end = forward_kinematics(motion)
    src = _gather(motion, pos, end)
    floor = floor_height(src)
    t = (_rz(-heading(target_rest)) @ target_rest.T).T  # 目标站姿转到朝 +x
    scale = t[0, 2] / ref.hips_height
    own = owners(motion)
    out = np.zeros_like(src)
    out[:, 0, :2] = src[:, 0, :2] * scale
    out[:, 0, 2] = (src[:, 0, 2] - floor) * scale
    for k, kp in enumerate(KEYPOINTS):
        if kp.parent is None:
            continue
        p = NAMES.index(kp.parent)
        j = own[k]
        local = ref.rot[j].T @ (t[k] - t[p])  # 目标骨头在动捕关节坐标系里的表示
        out[:, k] = out[:, p] + rot[:, j] @ local
    return out


def _obj(m: mujoco.MjModel, kp: Keypoint) -> int:
    t = {"body": mujoco.mjtObj.mjOBJ_BODY, "site": mujoco.mjtObj.mjOBJ_SITE, "geom": mujoco.mjtObj.mjOBJ_GEOM}[kp.kind]
    i = mujoco.mj_name2id(m, t, kp.target)
    if i < 0:
        raise KeyError(f"{kp.kind} {kp.target} not in model")
    return i


def model_keypoints(m: mujoco.MjModel, d: mujoco.MjData) -> np.ndarray:
    """模型当前姿态下各关键点的世界坐标 (K, 3)。需要先 mj_kinematics。"""
    out = np.zeros((len(KEYPOINTS), 3))
    for k, kp in enumerate(KEYPOINTS):
        i = _obj(m, kp)
        out[k] = {"body": d.xpos, "site": d.site_xpos, "geom": d.geom_xpos}[kp.kind][i]
    return out


def rest_keypoints(m: mujoco.MjModel) -> np.ndarray:
    """目标身体默认站姿（qpos0）下的关键点 (K, 3)。"""
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    return model_keypoints(m, d)


def floor_clearance(m: mujoco.MjModel, d: mujoco.MjData, floor: int = 0) -> float:
    """当前姿态下所有能和地面碰撞的 geom 到地面的最小距离（负数为穿地）。需要先 mj_kinematics。"""
    ft = np.zeros(6)
    return min(mujoco.mj_geomDistance(m, d, floor, g, 1.0, ft) for g in range(m.ngeom)
               if g != floor and ((m.geom_contype[g] & m.geom_conaffinity[floor]) or (m.geom_conaffinity[g] & m.geom_contype[floor])))


def grounded_rest_keypoints(m: mujoco.MjModel) -> np.ndarray:
    """默认站姿关键点，整体上下平移到"最低的碰撞体正好碰到地面"（幼崽的 qpos0 脚趾陷进地面约 9 mm）。"""
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    x = model_keypoints(m, d)
    x[:, 2] -= floor_clearance(m, d)
    return x


def source_contacts(src: np.ndarray, fps: float, height: float = 0.015, speed: float = 0.15) -> np.ndarray:
    """动捕里各爪子是否着地 (F, 4)：离这只爪子自己的着地高度（全文件第 5 百分位）不到 height，
    且水平速度低于 speed。各爪子的 End Site 离地高度不同（前爪约 2 cm、后爪约 0.5 cm），所以分开算。"""
    paws = src[:, PAW_IDX]
    h = paws[:, :, 2] - np.percentile(paws[:, :, 2], 5, axis=0)
    v = np.linalg.norm(np.gradient(paws[:, :, :2], axis=0), axis=2) * fps
    return (h < height) & (v < speed)


def lock_contacts(targets: np.ndarray, contact: np.ndarray, paw_z: np.ndarray, blend: int = 6,
                  min_frames: int = 3) -> np.ndarray:
    """着地锁定：动捕里爪子着地的每一段，目标爪子固定在这一段的平均水平位置、高度为站姿爪子高度 paw_z (4,)；
    段的前后各 blend 帧线性过渡。旋转迁移本身不保证着地的爪子不动、不离地。"""
    out = targets.copy()
    F = len(targets)
    for i, k in enumerate(PAW_IDX):
        c = contact[:, i]
        f = 0
        while f < F:
            if not c[f]:
                f += 1
                continue
            g = f
            while g < F and c[g]:
                g += 1
            if g - f >= min_frames:
                lock = np.r_[targets[f:g, k, :2].mean(axis=0), paw_z[i]]
                for t in range(max(0, f - blend), min(F, g + blend)):
                    a = 1.0 if f <= t < g else 1.0 - (f - t if t < f else t - g + 1) / (blend + 1)
                    out[t, k] = (1 - a) * targets[t, k] + a * lock
            f = g
    return out


class Retargeter:
    """逐帧逆运动学。"""

    def __init__(self, m: mujoco.MjModel, posture_weight: float = 2e-3, damping: float = 1e-4,
                 floor_weight: float = 100.0, floor: int = 0, floor_softness: float = 0.002, floor_margin: float = 0.01):
        m = copy.deepcopy(m)
        m.geom_margin[floor] = floor_margin  # 离地面 floor_margin 以内就生成接触，地面项不会忽有忽无
        self.m = m
        self.d = mujoco.MjData(m)
        self.objs = [(kp.kind, _obj(m, kp)) for kp in KEYPOINTS]
        self.w = np.repeat([kp.weight for kp in KEYPOINTS], 3)
        self.posture_weight = posture_weight
        self.damping = damping
        # 地面约束：碰撞体到地面的距离 dist 进入一个光滑的单边罚函数 r = s·log(1 + exp(-dist / s))，
        # 穿地时 r ≈ 穿透深度，离地几个 s 以上时 r ≈ 0。光滑是为了迭代时不在"有接触 / 没接触"之间来回跳。
        # floor_weight = 0 表示不加。
        self.floor_weight = floor_weight
        self.floor = floor
        self.floor_softness = floor_softness
        self._jr = np.zeros((3, m.nv))
        # 铰链关节：限位和姿态正则
        hinge = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        self.h_qadr = np.array([m.jnt_qposadr[j] for j in hinge])
        self.h_dadr = np.array([m.jnt_dofadr[j] for j in hinge])
        self.lim = np.array([m.jnt_limited[j] for j in hinge], bool)
        self.lo = np.array([m.jnt_range[j, 0] for j in hinge])
        self.hi = np.array([m.jnt_range[j, 1] for j in hinge])
        self.q0 = m.qpos0.copy()
        self._jp = np.zeros((3, m.nv))

    def _floor_rows(self) -> tuple[np.ndarray, np.ndarray]:
        """地面罚函数的残差对 qpos 的雅可比 (n, nv) 和期望的残差变化 -r (n,)。"""
        m, d = self.m, self.d
        s = self.floor_softness
        mujoco.mj_collision(m, d)
        rows, errs = [], []
        for c in d.contact[: d.ncon]:
            if self.floor not in (c.geom1, c.geom2):
                continue
            other = c.geom2 if c.geom1 == self.floor else c.geom1
            normal = c.frame[:3] if c.geom1 == self.floor else -c.frame[:3]  # 从地面指向身体
            mujoco.mj_jac(m, d, self._jr, None, c.pos, m.geom_bodyid[other])
            x = -c.dist / s
            r = s * np.logaddexp(0.0, x)
            a = 1.0 / (1.0 + np.exp(-x))  # -dr/d(dist)
            rows.append(-a * (normal @ self._jr))
            errs.append(-r)
        return np.array(rows).reshape(-1, m.nv), np.array(errs)

    def _jac(self, kind: str, i: int) -> np.ndarray:
        f = {"body": mujoco.mj_jacBody, "site": mujoco.mj_jacSite, "geom": mujoco.mj_jacGeom}[kind]
        f(self.m, self.d, self._jp, None, i)
        return self._jp.copy()

    def _step(self, q: np.ndarray, target: np.ndarray, w: np.ndarray) -> np.ndarray:
        """一步高斯-牛顿，返回新的 qpos。"""
        m, d = self.m, self.d
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        e = (target - model_keypoints(m, d)).ravel()
        J = np.vstack([self._jac(k, i) for k, i in self.objs])
        JW = J.T * w
        Hm = JW @ J + self.damping * np.eye(m.nv)
        Hm[self.h_dadr, self.h_dadr] += self.posture_weight
        g = JW @ e
        g[self.h_dadr] -= self.posture_weight * (q[self.h_qadr] - self.q0[self.h_qadr])
        if self.floor_weight > 0:
            Jf, ef = self._floor_rows()
            if len(ef):
                Hm += self.floor_weight * Jf.T @ Jf
                g += self.floor_weight * Jf.T @ ef
        # 关节限位：已经顶在限位上、这一步还要往外走的关节，锁住重解（否则夹回限位后这一步白走，
        # 其他关节也不会去补偿）。
        dv = np.linalg.solve(Hm, g)
        qa = q[self.h_qadr]
        for _ in range(3):
            push = self.lim & (((qa <= self.lo + 1e-6) & (dv[self.h_dadr] < 0)) | ((qa >= self.hi - 1e-6) & (dv[self.h_dadr] > 0)))
            if not push.any():
                break
            lock = self.h_dadr[push]
            Hm[lock, lock] += 1e8
            dv = np.linalg.solve(Hm, g)
        q = q.copy()
        mujoco.mj_integratePos(m, q, dv, 1.0)
        qa = q[self.h_qadr]
        q[self.h_qadr] = np.where(self.lim, np.clip(qa, self.lo, self.hi), qa)
        return q

    def solve(self, target: np.ndarray, q: np.ndarray, iters: int = 20,
              weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """返回 (qpos, 关键点残差 (K, 3))。target: (K, 3)；weights: 各关键点权重 (K,)，默认 KEYPOINTS 里的。"""
        w = self.w if weights is None else np.repeat(weights, 3)
        for _ in range(iters):
            q = self._step(q, target, w)
        d = self.d
        d.qpos[:] = q
        mujoco.mj_kinematics(self.m, d)
        return q, target - model_keypoints(self.m, d)

    def initial_qpos(self, target: np.ndarray) -> np.ndarray:
        """第一帧的初值：默认站姿，平移到髋关键点、朝向对齐髋→颈根的水平方向。"""
        q = self.q0.copy()
        x0 = rest_keypoints(self.m)
        yaw = heading(target) - heading(x0)
        qz = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        quat = np.zeros(4)
        mujoco.mju_mulQuat(quat, qz, q[3:7])
        q[:3] = target[0] - _rz(yaw) @ (x0[0] - q[:3])
        q[3:7] = quat
        return q

    def run(self, targets: np.ndarray, contact: np.ndarray | None = None, contact_boost: float = 3.0,
            first_iters: int = 300, iters: int = 15) -> tuple[np.ndarray, np.ndarray]:
        """整段重定向。返回 (qpos (F, nq), 残差 (F, K, 3))。contact (F, 4)：动捕里爪子着地的帧，
        这些帧里该爪子的权重乘 contact_boost（着地的爪子优先贴合，减少打滑）。"""
        F = len(targets)
        Q = np.zeros((F, self.m.nq))
        Res = np.zeros((F, len(KEYPOINTS), 3))
        base = np.array([kp.weight for kp in KEYPOINTS])
        q = self.initial_qpos(targets[0])
        for f in range(F):
            w = base.copy()
            if contact is not None:
                w[PAW_IDX] *= np.where(contact[f], contact_boost, 1.0)
            q, r = self.solve(targets[f], q, first_iters if f == 0 else iters, weights=w)
            Q[f], Res[f] = q, r
        return Q, Res
