"""三个月金毛幼崽的参考身体（#3）。

从 dm_control 成年犬模型出发，按照片量出的比例（docs/results/issue-3-reference-body/photo_measurements.csv）
分部位改造：

  1. 形状：前腿、后腿、躯干、头、口鼻、尾巴、耳朵分别缩放长度和粗细。系数由
     scripts/fit_puppy_shape.py 拟合 [photo_targets] 得到，写在配置的 [shape] 里（A16）；
  2. 整体等比缩放，使肩高等于 30 cm；
  3. 外观：竖耳翻成下垂耳，皮肤贴图改成金色，加黑鼻头；
  4. 质量按重量预算分配到各区域（A2、A8、A17），惯量、执行器力和被动参数按比例缩放。

所有参数在 sim/configs/puppy_body.toml，模型由代码按配置生成，配置是唯一的数据来源。

坐标约定：dm_control 犬的默认站姿（qpos0），x 向前、y 向左、z 向上，地面 z=0。
"""

from __future__ import annotations

import math
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from mydog_sim.dog import apply_collision_mode, dm_control_dog_spec

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "puppy_body.toml"

HEAD_BODIES = ("skull", "jaw")

REGIONS = (
    "head", "neck", "torso", "lumbar", "pelvis", "tail",
    "foreleg_prox", "foreleg_dist", "hindleg_prox", "hindleg_dist",
)

# 形状系数（相对 dm_control 犬的比例，1 = 不变）。trunk_length 固定为 1 作为基准：
# 所有目标都是相对肩高的比例，整体大小由最后的等比缩放决定。
SHAPE_KEYS = (
    "fore_upper", "fore_paw", "hind_upper", "hind_paw", "leg_thickness",
    "trunk_depth", "trunk_width", "neck_length", "head_scale", "head_width", "head_depth",
    "muzzle", "tail_length", "paw_scale",
)
# 站姿系数（度，0 = dm_control 的默认站姿）：后腿在髋、踝处转动，让后爪落在身体下方、后脚掌接近垂直
POSE_KEYS = ("hip_flex_deg", "knee_flex_deg", "ankle_flex_deg")
POSE_JOINTS = {
    "hip_flex_deg": ("hip_L_extend", "hip_R_extend"),
    "knee_flex_deg": ("knee_L", "knee_R"),
    "ankle_flex_deg": ("ankle_L", "ankle_R"),
}
# 拟合时对站姿转角的惩罚尺度（度）：转动分摊到几个关节上，每处转得小，皮肤变形更自然
POSE_PENALTY_DEG = 60.0

# 拟合用的指标，除注明外都相对肩高
METRICS = (
    "chest_bottom_height", "body_length", "carpus_height", "hock_height", "back_level",
    "head_length", "nose_to_eye", "head_depth", "head_width",
    "tail_length", "front_leg_width", "chest_width", "head_top_height",
    "rear_pastern_angle_deg", "rear_paw_offset", "paw_length",
)
ANGLE_METRICS = ("rear_pastern_angle_deg",)  # 单位是度，不除以肩高
# 拟合残差的尺度：这几项目标接近 0，用绝对误差 / 尺度；其余用相对误差
ABS_RESIDUAL_SCALE = {"rear_pastern_angle_deg": 20.0, "rear_paw_offset": 0.1}
# 只报告、不参与拟合的指标：腹部皮肤大多绑在胸骨和骨盆上，没有单独控制它的形状系数
# 耳长由耳片尺寸直接按目标设定，也只报告
REPORT_METRICS = METRICS + ("belly_height", "ear_length")


def region_of(body_name: str) -> str | None:
    """body 所属的质量分配区域；world 返回 None。"""
    if body_name in HEAD_BODIES:
        return "head"
    if body_name == "torso":
        return "torso"
    if body_name == "pelvis":
        return "pelvis"
    prefixes = {
        "C_": "neck", "L_": "lumbar", "Ca_": "tail",
        "scapula_": "foreleg_prox", "upper_arm_": "foreleg_prox",
        "lower_arm_": "foreleg_dist", "hand_": "foreleg_dist", "finger_": "foreleg_dist",
        "upper_leg_": "hindleg_prox",
        "lower_leg_": "hindleg_dist", "foot_": "hindleg_dist", "toe_": "hindleg_dist",
    }
    for p, r in prefixes.items():
        if body_name.startswith(p):
            return r
    return None


def part_of(body_name: str) -> str:
    """body 的形状缩放方式。"""
    if body_name in HEAD_BODIES:
        return "head"
    if body_name in ("torso", "pelvis") or body_name.startswith(("L_", "scapula_")):
        return "trunk"
    if body_name.startswith(("upper_arm_", "lower_arm_")):
        return "fore_upper"
    if body_name.startswith(("hand_", "finger_")):
        return "fore_paw"
    if body_name.startswith(("upper_leg_", "lower_leg_")):
        return "hind_upper"
    if body_name.startswith(("foot_", "toe_")):
        return "hind_paw"
    if body_name.startswith("C_"):
        return "neck"
    if body_name.startswith("Ca_"):
        return "tail"
    return "world"


def load_config(path: Path | None = None) -> dict:
    with open(path or CONFIG_PATH, "rb") as f:
        return tomllib.load(f)


def shape_params(cfg: dict) -> dict[str, float]:
    """配置里的形状和站姿系数；没有拟合结果时形状为 1、站姿为 0（即 dm_control 的比例和站姿）。"""
    shape = cfg.get("shape", {})
    p = {k: float(shape.get(k, 1.0)) for k in SHAPE_KEYS}
    p.update({k: float(shape.get(k, 0.0)) for k in POSE_KEYS})
    return p


# ================================================================ 成年犬基础数据


@dataclass
class Base:
    """从 dm_control 成年犬模型（默认站姿）取出的、改造需要的数据。"""

    adult: mujoco.MjModel
    names: list[str]
    parent: np.ndarray  # (nbody,)
    xpos: np.ndarray  # (nbody, 3) 世界坐标
    xmat: np.ndarray  # (nbody, 3, 3)
    axis: np.ndarray  # (nbody, 3) 链状部位的骨骼方向（世界坐标单位向量）
    skin_v: np.ndarray  # (nvert, 3)
    weights: np.ndarray  # (nvert, nbone)
    bone_body: np.ndarray  # (nbone,)
    masks: dict[str, np.ndarray]  # 顶点分组
    ear_pivot: dict[int, np.ndarray]  # 侧（+1 左 / -1 右）-> 耳根转轴上的点
    ear_height: np.ndarray  # (nvert,) 顶点在耳根以上的高度（成年犬坐标）
    meshes: dict[str, tuple[int, np.ndarray]]  # 几何体名 -> (body, 世界坐标顶点)
    eyes: np.ndarray  # (2, 3)
    eye_body: int
    joints: dict[str, tuple[int, np.ndarray, np.ndarray]]  # 关节名 -> (body, 世界坐标位置, 世界坐标轴)


def load_base() -> Base:
    spec = dm_control_dog_spec()
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(m.nbody)]
    parent = m.body_parentid.copy()
    xpos, xmat = d.xpos.copy(), d.xmat.reshape(-1, 3, 3).copy()

    # 链状部位的骨骼方向：指向同一条链上的子 body；没有子 body 或重合时沿用父 body 的方向
    chain = ("fore_upper", "fore_paw", "hind_upper", "hind_paw", "neck", "tail")
    axis = np.zeros((m.nbody, 3))
    for b in range(1, m.nbody):
        kids = [c for c in range(m.nbody) if parent[c] == b and part_of(names[c]) in chain + ("head",)]
        off = xpos[kids[0]] - xpos[b] if kids else np.zeros(3)
        n = np.linalg.norm(off)
        axis[b] = off / n if n > 1e-6 else axis[parent[b]]

    # 皮肤：绑定姿态就是 qpos0
    skin_v = m.skin_vert.reshape(-1, 3).astype(float)
    nbone = int(m.skin_bonenum[0])
    weights = np.zeros((len(skin_v), nbone))
    for k in range(nbone):
        a, n = m.skin_bonevertadr[k], m.skin_bonevertnum[k]
        weights[m.skin_bonevertid[a:a + n], k] = m.skin_bonevertweight[a:a + n]
    bone_body = m.skin_bonebodyid.copy()

    def w(pred) -> np.ndarray:
        cols = [k for k in range(nbone) if pred(names[bone_body[k]])]
        return weights[:, cols].sum(1)

    masks = {
        "head": w(lambda n: n in HEAD_BODIES) >= 0.5,
        "tail": w(lambda n: n.startswith("Ca_")) >= 0.5,
        "tail_tip": w(lambda n: n in ("Ca_20", "Ca_21")) >= 0.5,
        "torso": w(lambda n: n == "torso") >= 0.5,
        "pelvis": w(lambda n: n == "pelvis") >= 0.5,
        "front": w(lambda n: n == "torso" or n.startswith(("scapula_", "upper_arm_"))) >= 0.5,
        "rear": w(lambda n: n == "pelvis") >= 0.5,  # 臀端是骨盆最后面的点，不含大腿
        "lumbar": w(lambda n: n.startswith("L_")) >= 0.5,
        "lower_arm_L": w(lambda n: n == "lower_arm_L") >= 0.5,
        "lower_arm_R": w(lambda n: n == "lower_arm_R") >= 0.5,

    }
    masks["head_w"] = w(lambda n: n in HEAD_BODIES)
    # 前爪：绑在掌和指上、并且在成年犬模型里低于腕关节一半高度的顶点。顶点集合固定，量法连续
    for s in ("L", "R"):
        carpus_z = xpos[names.index(f"hand_{s}"), 2]
        masks[f"front_paw_{s}"] = (w(lambda n, s=s: n in (f"hand_{s}", f"finger_{s}")) >= 0.5) & (skin_v[:, 2] < 0.5 * carpus_z)

    # 耳朵：头部顶点里，眼睛之后、头顶以上、偏两侧的那两簇（dm_control 犬是竖耳）
    eye_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in ("eye_L", "eye_R")]
    eyes = d.geom_xpos[eye_ids].copy()
    z_base = 0.735
    ear = masks["head"] & (skin_v[:, 2] > z_base) & (np.abs(skin_v[:, 1]) > 0.035) & (skin_v[:, 0] < eyes[:, 0].mean())
    masks["ear_L"] = ear & (skin_v[:, 1] > 0)
    masks["ear_R"] = ear & (skin_v[:, 1] < 0)
    ear_pivot = {}
    for side, key in ((1, "ear_L"), (-1, "ear_R")):
        e = skin_v[masks[key]]
        low = e[e[:, 2] < z_base + 0.01]
        ear_pivot[side] = np.array([e[:, 0].mean(), low[:, 1].mean(), z_base])  # 耳根中心
    ear_height = np.clip(skin_v[:, 2] - z_base, 0, None)

    meshes = {}
    for g in ("Scapula_L", "Scapula_R", "MergedSkull"):
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g)
        mid = m.geom_dataid[gid]
        a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        meshes[g] = (int(m.geom_bodyid[gid]), d.geom_xpos[gid] + m.mesh_vert[a:a + n] @ d.geom_xmat[gid].reshape(3, 3).T)

    joints = {}
    for jn in ("mandible",) + sum(POSE_JOINTS.values(), ()):
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        jb = int(m.jnt_bodyid[j])
        joints[jn] = (jb, xpos[jb] + xmat[jb] @ m.jnt_pos[j], xmat[jb] @ m.jnt_axis[j])

    return Base(m, names, parent, xpos, xmat, axis, skin_v, weights, bone_body, masks,
                ear_pivot, ear_height, meshes, eyes, int(m.geom_bodyid[eye_ids[0]]), joints)


# ================================================================ 形状变换


def body_scales(base: Base, p: dict[str, float]) -> np.ndarray:
    """每个 body 在世界坐标下的形状缩放矩阵 S_b（3×3）。"""
    trunk = np.diag([1.0, p["trunk_width"], p["trunk_depth"]])  # trunk_length 固定为 1
    head = np.diag([p["head_scale"], p["head_scale"] * p["head_width"], p["head_scale"] * p["head_depth"]])
    neck_r = math.sqrt(p["trunk_width"] * p["trunk_depth"])  # 颈部粗细在躯干和头之间过渡（A16）
    chain = {
        "fore_upper": (p["fore_upper"], p["leg_thickness"]),
        "fore_paw": (p["fore_paw"], p["leg_thickness"]),
        "hind_upper": (p["hind_upper"], p["leg_thickness"]),
        "hind_paw": (p["hind_paw"], p["leg_thickness"]),
        "neck": (p["neck_length"], neck_r),
        "tail": (p["tail_length"], p["leg_thickness"]),
    }
    S = np.tile(np.eye(3), (len(base.names), 1, 1))
    for b, name in enumerate(base.names):
        part = part_of(name)
        if part == "trunk":
            S[b] = trunk
        elif part == "head":
            S[b] = head
        elif part in chain:
            f, r = chain[part]
            a = base.axis[b]
            S[b] = r * np.eye(3) + (f - r) * np.outer(a, a)
            if name.startswith(("finger_", "toe_")):  # 幼犬爪子大而圆：脚印放大，高度只放大平方根倍
                S[b] = np.diag([p["paw_scale"], p["paw_scale"], math.sqrt(p["paw_scale"])]) @ S[b]
    return S


@dataclass
class Shape:
    """一组形状系数作用后的几何（最终坐标：已贴地、已整体缩放）。"""

    S: np.ndarray  # (nbody, 3, 3) 形状缩放（不含整体缩放）
    M: np.ndarray  # (nbody, 3, 3) 完整线性变换 = 旋转 × 缩放（只有下颌带旋转）
    xmat: np.ndarray  # (nbody, 3, 3) 变换后 body 的世界朝向
    origins: np.ndarray  # (nbody, 3) 最终的 body 原点
    skin: np.ndarray  # (nvert, 3) 最终的皮肤顶点
    meshes: dict[str, np.ndarray]  # 最终的网格顶点
    eyes: np.ndarray
    scale: float  # 整体缩放倍数 s
    dz: float  # 贴地时下移的距离（变形后、整体缩放前）
    eye_x: float  # 口鼻压缩的基准 x（变形后、整体缩放前）
    muzzle: float

    def to_final(self, P: np.ndarray) -> np.ndarray:
        """变形后坐标 -> 最终坐标。"""
        return (np.asarray(P) - np.array([0.0, 0.0, self.dz])) * self.scale


def _muzzle_warp(P: np.ndarray, eye_x: float, m: float, w: np.ndarray | float = 1.0) -> np.ndarray:
    """眼睛以前的部分沿 x 压缩到 m 倍（w 是混合权重）。"""
    P = np.array(P, dtype=float)
    x = P[..., 0]
    xn = np.where(x > eye_x, eye_x + m * (x - eye_x), x)
    P[..., 0] = x + np.asarray(w) * (xn - x)
    return P


def _rot_x(angle: np.ndarray) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    R = np.zeros(np.shape(angle) + (3, 3))
    R[..., 0, 0] = 1
    R[..., 1, 1], R[..., 1, 2] = c, -s
    R[..., 2, 1], R[..., 2, 2] = s, c
    return R


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def compute_shape(base: Base, p: dict[str, float], cfg: dict) -> Shape:
    S = body_scales(base, p)
    n = len(base.names)
    # 关节转动（成年犬世界坐标下绕关节轴转），沿骨骼链往下传：子 body 的总转动 = 父 body 的总转动 × 自己的转动
    turns = {"mandible": -math.radians(cfg["appearance"]["jaw_close_deg"])}  # 合嘴
    for key, names in POSE_JOINTS.items():
        for jn in names:
            turns[jn] = math.radians(p[key])
    R_loc = np.tile(np.eye(3), (n, 1, 1))
    pivot = base.xpos.copy()
    for jn, angle in turns.items():
        jb, piv, ax = base.joints[jn]
        R_loc[jb] = _rotation(ax, angle) @ R_loc[jb]
        pivot[jb] = piv
    R = np.tile(np.eye(3), (n, 1, 1))
    M = np.zeros_like(S)
    O = np.zeros((n, 3))
    for b in range(1, n):
        pb = base.parent[b]
        R[b] = R[pb] @ R_loc[b]
        M[b] = R[b] @ S[b]
        piv = O[pb] + M[pb] @ (pivot[b] - base.xpos[pb])  # 关节点跟着父 body 走
        O[b] = piv + M[b] @ (base.xpos[b] - pivot[b])

    def move(P: np.ndarray, b: int) -> np.ndarray:
        return O[b] + (np.asarray(P) - base.xpos[b]) @ M[b].T

    # 皮肤：线性混合蒙皮（每根骨骼的变换按权重混合）
    V = np.zeros_like(base.skin_v)
    for k, b in enumerate(base.bone_body):
        wk = base.weights[:, k]
        nz = wk > 0
        V[nz] += wk[nz, None] * move(base.skin_v[nz], b)

    eyes = move(base.eyes, base.eye_body)
    eye_x = float(eyes[:, 0].mean())
    V = _muzzle_warp(V, eye_x, p["muzzle"], base.masks["head_w"])

    # 原来的竖耳压平成头顶的一小片；下垂的耳片另外加（见 _add_ears）
    app = cfg["appearance"]
    skull = base.names.index("skull")
    for side, key in ((1, "ear_L"), (-1, "ear_R")):
        idx = np.flatnonzero(base.masks[key])
        pivot = move(base.ear_pivot[side], skull)
        k = app["ear_stub_scale"]
        V[idx] = pivot + (V[idx] - pivot) * np.array([k, k, 0.0])

    meshes = {g: move(v, b) for g, (b, v) in base.meshes.items()}

    dz = float(V[:, 2].min())  # 贴地：最低的皮肤点落在 z=0
    shape = Shape(S, M, R @ base.xmat, O, V, meshes, eyes, 1.0, dz, eye_x, p["muzzle"])
    h = withers_height_from(shape.skin - [0, 0, dz], {g: v - [0, 0, dz] for g, v in meshes.items()})
    shape.scale = cfg["target"]["withers_height_m"] / h
    shape.origins = shape.to_final(O)
    shape.skin = shape.to_final(V)
    shape.meshes = {g: shape.to_final(v) for g, v in meshes.items()}
    shape.eyes = shape.to_final(eyes)
    return shape


# ================================================================ 测量


def withers_height_from(V: np.ndarray, meshes: dict[str, np.ndarray]) -> float:
    """肩高：肩胛骨最高点正上方的皮肤离地高度（左右平均）。

    对应实际测量时"摸到肩胛骨顶端、量它上方的皮肤"：以肩胛骨网格的最高点为准，
    在水平半径 1% 体长内、比该点高的皮肤顶点里取最低的一个。
    不用同一 x 处背中线的最高点：dm_control 犬的默认站姿抬着头，颈部正好盖在肩胛顶端上方，
    那样量会高约 4 cm（成年犬 59.8 cm 对 55.6 cm）。
    """
    r = 0.01 * np.ptp(V[:, 0])
    hs = []
    for g in ("Scapula_L", "Scapula_R"):
        x0, y0, z0 = meshes[g][np.argmax(meshes[g][:, 2])]
        above = (np.hypot(V[:, 0] - x0, V[:, 1] - y0) <= r) & (V[:, 2] > z0)
        if not above.any():
            raise RuntimeError(f"no skin found above {g}")
        hs.append(V[above, 2].min())
    return float(np.mean(hs))


def metrics(base: Base, V: np.ndarray, O: np.ndarray, meshes: dict[str, np.ndarray], eyes: np.ndarray,
            ear_length: float = float("nan")) -> dict[str, float]:
    """按照片的量法量模型（默认站姿，量在皮肤上）。长度单位米；ratios 里是相对肩高的比例。"""
    mk = base.masks
    idx = {n: i for i, n in enumerate(base.names)}
    ears = mk["ear_L"] | mk["ear_R"]
    head = mk["head"] & ~ears
    H = withers_height_from(V, meshes)
    chest = float(V[mk["torso"], 2].min())
    band = (V[:, 2] >= chest) & (V[:, 2] <= chest + 0.6 * (H - chest))
    front = float(V[mk["front"] & band & ~mk["head"], 0].max())
    rear = float(V[mk["rear"] & ~mk["tail"] & (V[:, 2] >= chest) & (V[:, 2] <= H), 0].min())
    nose = float(V[head, 0].max())
    occiput = float(meshes["MergedSkull"][:, 0].min())
    carpus = float(O[[idx["hand_L"], idx["hand_R"]], 2].mean())
    tail_ids = [idx[f"Ca_{i}"] for i in range(1, 22)]
    tail_path = float(np.linalg.norm(np.diff(O[tail_ids], axis=0), axis=1).sum())
    tail_tip = float(np.linalg.norm(V[mk["tail_tip"]] - O[tail_ids[-1]], axis=1).max())  # 最后一节之外的尾尖
    abs_ = {
        "withers_height": H,
        "chest_bottom_height": chest,
        "body_length": front - rear,
        "carpus_height": carpus,
        "hock_height": float(O[[idx["foot_L"], idx["foot_R"]], 2].mean()),
        "back_level": float(V[mk["pelvis"] & ~mk["tail"], 2].max()),
        "head_length": nose - occiput,
        "nose_to_eye": nose - float(eyes[:, 0].mean()),
        "head_depth": float(np.ptp(V[head, 2])),
        "head_width": float(np.ptp(V[head, 1])),
        "ear_length": ear_length,
        "tail_length": tail_path + tail_tip,
        "front_leg_width": float(np.mean([np.ptp(V[mk[k], 0]) for k in ("lower_arm_L", "lower_arm_R")])),
        "chest_width": float(np.ptp(V[mk["torso"], 1])),
        "belly_height": _belly_height(V, O[idx["L_4"]]),
        "rear_pastern_angle_deg": _rear_pastern_angle(O, idx),
        "rear_paw_offset": float(O[[idx["toe_L"], idx["toe_R"]], 0].mean()) - rear,
        "paw_length": float(np.mean([np.ptp(V[mk[k], 0]) for k in ("front_paw_L", "front_paw_R")])),
        "head_top_height": float(V[head, 2].max()),
    }
    ratios = {k: abs_[k] if k in ANGLE_METRICS else abs_[k] / H for k in REPORT_METRICS}
    return {"abs": abs_, "ratios": ratios}


def _rear_pastern_angle(O: np.ndarray, idx: dict) -> float:
    """后脚掌（跗关节到爪）与竖直方向的夹角（度），爪在跗关节前方为正。左右平均。"""
    a = []
    for s in ("L", "R"):
        d = O[idx[f"foot_anchor_{s}"]] - O[idx[f"foot_{s}"]]
        a.append(math.degrees(math.atan2(d[0], -d[2])))
    return float(np.mean(a))


def _belly_height(V: np.ndarray, loin: np.ndarray) -> float:
    """腰下高度：第 4 节腰椎正下方（前后 1.5% 体长内）、腹中线附近的皮肤最低点。"""
    band = (np.abs(V[:, 0] - loin[0]) <= 0.015 * np.ptp(V[:, 0])) & (np.abs(V[:, 1]) <= 0.3 * np.abs(V[:, 1]).max())
    return float(V[band, 2].min())


def shape_metrics(base: Base, shape: Shape) -> dict:
    return metrics(base, shape.skin, shape.origins, shape.meshes, shape.eyes)


def model_metrics(base: Base, m: mujoco.MjModel) -> dict:
    """在编译好的模型上量（用来核对生成结果与拟合时的计算一致）。"""
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    V = m.skin_vert.reshape(-1, 3)
    err = np.abs(m.skin_bonebindpos.reshape(-1, 3) - d.xpos[m.skin_bonebodyid]).max()
    if err > 1e-4:
        raise RuntimeError(f"skin bind pose differs from qpos0 by {err:.2e} m")
    meshes = {}
    for g in ("Scapula_L", "Scapula_R", "MergedSkull"):
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g)
        mid = m.geom_dataid[gid]
        a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        meshes[g] = d.geom_xpos[gid] + m.mesh_vert[a:a + n] @ d.geom_xmat[gid].reshape(3, 3).T
    eye_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in ("eye_L", "eye_R")]
    ear = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ear_flap_L")
    ear_len = 2 * float(m.geom_size[ear, 2]) if ear >= 0 else float("nan")
    return metrics(base, V, d.xpos, meshes, d.geom_xpos[eye_ids], ear_len)


def withers_height(m: mujoco.MjModel) -> float:
    """编译好的模型的肩高（米）。"""
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    meshes = {}
    for g in ("Scapula_L", "Scapula_R"):
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g)
        mid = m.geom_dataid[gid]
        a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        meshes[g] = d.geom_xpos[gid] + m.mesh_vert[a:a + n] @ d.geom_xmat[gid].reshape(3, 3).T
    return withers_height_from(m.skin_vert.reshape(-1, 3), meshes)


# ================================================================ 生成模型


@dataclass
class PuppyBuild:
    """build_puppy 的结果。"""

    model: mujoco.MjModel  # 幼崽参考身体（原版碰撞）
    spec: mujoco.MjSpec
    adult: mujoco.MjModel  # 作为起点的成年犬模型
    base: Base
    shape: Shape
    params: dict[str, float]  # 形状系数
    masses: dict[str, dict[str, float]]  # body 名称 -> 质量类别 -> kg
    config: dict

    @property
    def scale(self) -> float:
        return self.shape.scale


def build_puppy(config: dict | None = None, base: Base | None = None) -> PuppyBuild:
    cfg = config if config is not None else load_config()
    base = base or load_base()
    p = shape_params(cfg)
    shape = compute_shape(base, p, cfg)
    spec = dm_control_dog_spec()

    _apply_shape(spec, base, shape, cfg)
    _set_skin(spec, base, shape)
    _set_coat(spec, base, cfg)
    _add_nose(spec, base, shape, cfg)
    _add_ears(spec, base, shape, cfg)
    masses = allocate_masses(base.adult, cfg)
    _set_inertials(spec, base, shape, masses)
    total_new = sum(sum(c.values()) for c in masses.values())
    _scale_dynamics(spec, total_new / float(base.adult.body_mass.sum()), shape.scale)

    model = spec.compile()
    got = withers_height(model)
    if abs(got - cfg["target"]["withers_height_m"]) > 2e-3:
        raise RuntimeError(f"withers height {got:.4f} m does not match target")
    return PuppyBuild(model, spec, base.adult, base, shape, p, masses, cfg)


def load_puppy_reference(collision: str = "full", config: dict | None = None) -> mujoco.MjModel:
    """幼崽参考身体，碰撞模式同 mydog_sim.dog.load_dm_control_dog。"""
    m = build_puppy(config).model
    apply_collision_mode(m, collision)
    return m


def _quat_mat(q) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, dtype=float))
    return R.reshape(3, 3)


def _apply_shape(spec: mujoco.MjSpec, base: Base, shape: Shape, cfg: dict) -> None:
    """把形状变换写进 spec：body 位置和朝向、几何体位置和尺寸、网格缩放、site、关节、相机、眼睛颜色。"""
    idx = {n: i for i, n in enumerate(base.names)}
    s = shape.scale
    app = cfg["appearance"]
    O_pre = shape.origins / s + np.array([0.0, 0.0, shape.dz])  # 变形后、贴地和整体缩放前的原点

    def pre_point(P_adult_world: np.ndarray, b: int) -> np.ndarray:
        return O_pre[b] + shape.M[b] @ (P_adult_world - base.xpos[b])

    def final_point(P_adult_world: np.ndarray, b: int, warp: bool) -> np.ndarray:
        P = pre_point(P_adult_world, b)
        if warp:
            P = _muzzle_warp(P, shape.eye_x, shape.muzzle)
        return shape.to_final(P)

    def local(P_final: np.ndarray, b: int) -> np.ndarray:
        return shape.xmat[b].T @ (P_final - shape.origins[b])

    def axis_factors(b: int, Rg: np.ndarray, center_x: float, head: bool) -> np.ndarray:
        """几何体自身三个轴方向上的缩放倍数（旋转不改变长度，只看缩放部分）。"""
        axes_w = base.xmat[b] @ Rg  # 列向量：几何体各轴在世界坐标下的方向
        f = np.linalg.norm(shape.S[b] @ axes_w, axis=0) * s
        if head and center_x > shape.eye_x:
            f = f * (1 + (shape.muzzle - 1) * np.abs(axes_w[0]))
        return f

    mesh_scale: dict[str, list[np.ndarray]] = {}
    eyes: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}  # 侧 -> (成年犬眼心, 最终眼心, 缩放)
    for body in spec.bodies:
        name = body.name
        if name == "world":
            for cam in body.cameras:
                cam.pos = np.asarray(cam.pos) * s
            continue
        b = idx[name]
        pb = base.parent[b]
        head = name in HEAD_BODIES
        if pb:
            body.pos = local(shape.origins[b], pb)
        else:
            body.pos = shape.origins[b]
        if not np.allclose(shape.xmat[b], base.xmat[b]):  # 带旋转的 body（下颌）：更新相对朝向
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, (shape.xmat[pb].T @ shape.xmat[b]).ravel())
            body.quat = q
        Rb, Ob = base.xmat[b], base.xpos[b]
        for g in body.geoms:
            Rg = _quat_mat(g.quat)
            if g.type == mujoco.mjtGeom.mjGEOM_MESH:
                # 网格顶点常带着很大的偏移（顶点直接写在 body 坐标里）。编译时 MuJoCo 会把网格中心
                # 挪到质心，所以按质心定位：让编译后的网格质心落在变形后应在的位置。
                gid = mujoco.mj_name2id(base.adult, mujoco.mjtObj.mjOBJ_GEOM, g.name)
                c_body = base.adult.geom_pos[gid]  # 成年犬编译后的质心（body 坐标）
                c_mesh = Rg.T @ (c_body - np.asarray(g.pos))  # 质心在网格自身坐标里的位置
                C = Ob + Rb @ c_body
                f = axis_factors(b, Rg, pre_point(C, b)[0], head)
                if g.name.startswith("eye_"):
                    f = np.full(3, np.exp(np.log(f).mean()))  # 眼球保持圆形
                    eyes[g.name[-1]] = (C, final_point(C, b, False), float(f[0]))
                    g.rgba = app["eye_rgba"]
                g.pos = local(final_point(C, b, head), b) - Rg @ (f * c_mesh)
                mesh_scale.setdefault(g.meshname, []).append(f)
                continue
            P = Ob + Rb @ np.asarray(g.pos)
            if g.name.startswith(("iris_", "pupil_")):  # 虹膜、瞳孔跟着眼球走，等比缩放
                C, Cf, fe = eyes[g.name[-1]]
                g.pos = local(Cf + fe * (P - C), b)
                g.size = np.asarray(g.size) * fe
                if g.name.startswith("iris_"):
                    g.rgba = app["iris_rgba"]
                continue
            f = axis_factors(b, Rg, pre_point(P, b)[0], head)  # 口鼻压缩按变形后的位置判断
            g.pos = local(final_point(P, b, head), b)
            if g.type == mujoco.mjtGeom.mjGEOM_SPHERE:
                g.size = np.asarray(g.size) * np.r_[np.exp(np.log(f).mean()), 1, 1]
            elif g.type in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
                g.size = np.asarray(g.size) * np.r_[math.sqrt(f[0] * f[1]), f[2], 1]
            elif g.type != mujoco.mjtGeom.mjGEOM_PLANE:
                g.size = np.asarray(g.size) * f
        mean_f = float(np.exp(np.log(np.linalg.svd(shape.S[b], compute_uv=False)).mean())) * s
        for site in body.sites:
            P = Ob + Rb @ np.asarray(site.pos)
            site.pos = local(final_point(P, b, head), b)
            site.size = np.asarray(site.size) * mean_f
        for j in body.joints:
            P = Ob + Rb @ np.asarray(j.pos)
            j.pos = local(final_point(P, b, head), b)
        for cam in body.cameras:
            P = Ob + Rb @ np.asarray(cam.pos)
            cam.pos = local(final_point(P, b, head), b)
    for mesh in spec.meshes:
        if mesh.name in mesh_scale:
            fs = np.array(mesh_scale[mesh.name])
            mesh.scale = np.asarray(mesh.scale) * fs.mean(0)

def _set_skin(spec: mujoco.MjSpec, base: Base, shape: Shape) -> None:
    """皮肤改为内联数据：变形后的顶点，骨骼绑定位置 = 变形后的 body 原点（默认站姿）。"""
    m = base.adult
    sk = spec.skins[0]
    sk.file = ""
    sk.vert = shape.skin.ravel().tolist()
    sk.face = m.skin_face.ravel().tolist()
    sk.texcoord = m.skin_texcoord.ravel().tolist()
    sk.bodyname = [base.names[b] for b in base.bone_body]
    sk.bindpos = shape.origins[base.bone_body].ravel().tolist()
    bq = m.skin_bonebindquat.reshape(-1, 4).astype(np.float64)
    for k, b in enumerate(base.bone_body):  # 带旋转的骨骼（下颌）：绑定朝向 = 变换后的朝向
        if not np.allclose(shape.xmat[b], base.xmat[b]):
            mujoco.mju_mat2Quat(bq[k], shape.xmat[b].ravel())
    sk.bindquat = bq.ravel().tolist()
    vid, vw = [], []
    for k in range(int(m.skin_bonenum[0])):
        a, n = m.skin_bonevertadr[k], m.skin_bonevertnum[k]
        vid.append(m.skin_bonevertid[a:a + n].tolist())
        vw.append(m.skin_bonevertweight[a:a + n].tolist())
    sk.vertid = vid
    sk.vertweight = vw


def coat_texture(base: Base, cfg: dict) -> np.ndarray:
    """把原皮肤贴图按明暗映射到金色系，并叠加细的毛发纹理。"""
    m = base.adult
    t = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TEXTURE, "skin")
    h, w, c = m.tex_height[t], m.tex_width[t], m.tex_nchannel[t]
    img = m.tex_data[m.tex_adr[t]:m.tex_adr[t] + h * w * c].reshape(h, w, c).astype(float)
    lum = img @ np.array([0.299, 0.587, 0.114])
    lo, hi = np.percentile(lum, [2, 98])
    app = cfg["appearance"]
    x = np.clip((lum - lo) / (hi - lo), 0, 1)
    x = 0.5 + app["coat_contrast"] * (x - np.median(x))  # 压低对比度
    x = np.clip(x, 0, 1)
    dark, mid, light = (np.array(app[k], float) for k in ("coat_dark", "coat_mid", "coat_light"))
    a = np.clip(x / 0.6, 0, 1)[..., None]
    b = np.clip((x - 0.6) / 0.4, 0, 1)[..., None]
    out = np.where(x[..., None] < 0.6, dark + (mid - dark) * a, mid + (light - mid) * b)
    # 毛发纹理：沿一个方向拉长的随机条纹，亮度 ±8%
    rng = np.random.default_rng(0)
    noise = rng.normal(size=(h, w))
    k = 9
    streak = np.mean([np.roll(noise, i, axis=0) for i in range(-k, k + 1)], axis=0)
    streak = streak / (np.abs(streak).max() + 1e-9)
    out = out * (1 + 0.08 * streak[..., None])
    return np.clip(out, 0, 255).astype(np.uint8)


def _set_coat(spec: mujoco.MjSpec, base: Base, cfg: dict) -> None:
    tex = next(t for t in spec.textures if t.name == "skin")
    img = coat_texture(base, cfg)
    tex.file = ""
    tex.width, tex.height, tex.nchannel = img.shape[1], img.shape[0], img.shape[2]
    tex.data = img.tobytes()


def _add_nose(spec: mujoco.MjSpec, base: Base, shape: Shape, cfg: dict) -> None:
    """在鼻尖加一个黑色小球（只用于显示，不参与碰撞和质量）。"""
    head = base.masks["head"] & ~(base.masks["ear_L"] | base.masks["ear_R"])
    V = shape.skin[head]
    tip = V[np.argmax(V[:, 0])]
    r = cfg["appearance"]["nose_radius_m"]
    skull = base.names.index("skull")
    center = tip - np.array([0.6 * r, 0.0, 0.0])
    g = spec.body("skull").add_geom()
    g.name = "nose"
    g.type = mujoco.mjtGeom.mjGEOM_SPHERE
    g.size = [r, 0, 0]
    g.pos = base.xmat[skull].T @ (center - shape.origins[skull])
    g.rgba = [0.05, 0.04, 0.04, 1]
    g.contype = g.conaffinity = 0
    g.group = 1
    g.density = 0
    g.mass = 0


def _add_ears(spec: mujoco.MjSpec, base: Base, shape: Shape, cfg: dict) -> None:
    """在头骨两侧各挂一片下垂的耳朵（扁椭球，只用于显示）。

    长度 = 照片目标耳长 × 肩高；顶端在眼睛后上方，贴着头侧皮肤，耳尖略向后、向外。
    """
    app = cfg["appearance"]
    L = cfg["photo_targets"]["ear_length"] * cfg["target"]["withers_height_m"]
    half = np.array([app["ear_width_ratio"] * L, app["ear_thickness_m"], L]) / 2
    skull = base.names.index("skull")
    head = shape.skin[base.masks["head"] & ~(base.masks["ear_L"] | base.masks["ear_R"])]
    _add_fur_material(spec, "ear_fur", app["ear_rgba"])
    for side, tag, eye in ((1, "L", shape.eyes[0]), (-1, "R", shape.eyes[1])):
        x0, z0 = eye[0] - app["ear_behind_eye_m"], eye[2] + app["ear_top_above_eye_m"]
        near = head[(np.abs(head[:, 0] - x0) < 0.012) & (np.abs(head[:, 2] - z0) < 0.015)]
        surface_y = float((side * near[:, 1]).max())  # 这个位置头侧皮肤离中线多远
        R = _rotation([1, 0, 0], side * math.radians(app["ear_cant_out_deg"])) @ _rotation(
            [0, 1, 0], math.radians(app["ear_tilt_back_deg"]))
        top = np.array([x0, side * (surface_y + half[1]), z0])
        center = top + R @ np.array([0.0, 0.0, -half[2]])
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, (shape.xmat[skull].T @ R).ravel())
        g = spec.body("skull").add_geom()
        g.name = f"ear_flap_{tag}"
        g.type = mujoco.mjtGeom.mjGEOM_ELLIPSOID
        g.size = half
        g.pos = shape.xmat[skull].T @ (center - shape.origins[skull])
        g.quat = q
        g.material = "ear_fur"
        g.contype = g.conaffinity = 0
        g.group = 1
        g.density = 0
        g.mass = 0


def _add_fur_material(spec: mujoco.MjSpec, name: str, rgba) -> None:
    """一张小的毛发噪声贴图和对应材质，颜色在 rgba 附近浮动。"""
    rng = np.random.default_rng(1)
    n = 64
    noise = rng.normal(size=(n, n))
    streak = np.mean([np.roll(noise, i, axis=0) for i in range(-4, 5)], axis=0)
    streak /= np.abs(streak).max() + 1e-9
    base_rgb = np.array(rgba[:3]) * 255
    img = np.clip(base_rgb * (1 + 0.12 * streak[..., None]), 0, 255).astype(np.uint8)
    tex = spec.add_texture()
    tex.name = name
    tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    tex.width, tex.height, tex.nchannel = n, n, 3
    tex.data = img.tobytes()
    mat = spec.add_material()
    mat.name = name
    roles = list(mat.textures)
    roles[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = name
    mat.textures = roles
    mat.texrepeat = [2, 2]
    mat.specular = 0.1


# ================================================================ 质量分配


def allocate_masses(adult: mujoco.MjModel, cfg: dict) -> dict[str, dict[str, float]]:
    """按配置把每类质量分到各 body。返回 body 名称 -> 类别 -> kg。"""
    bodies = []
    for i in range(1, adult.nbody):
        name = mujoco.mj_id2name(adult, mujoco.mjtObj.mjOBJ_BODY, i)
        bodies.append((name, region_of(name), float(adult.body_mass[i])))
    out = {name: {} for name, _, _ in bodies}

    def spread(kg: float, weight: dict[str, float]) -> None:
        total = sum(weight.values())
        for name, w in weight.items():
            out[name][cat] = out[name].get(cat, 0.0) + kg * w / total

    def by_region(region_kg: dict[str, float]) -> None:
        for region, kg in region_kg.items():
            if region not in REGIONS:
                raise ValueError(f"{cat}: unknown region {region!r}")
            weight = {n: am for n, r, am in bodies if r == region and am > 0}
            if not weight:
                raise ValueError(f"{cat}: region {region!r} has no massive bodies")
            spread(kg, weight)

    for cat, budget in cfg["mass_budget"].items():
        alloc = cfg["allocation"][cat]
        rule = alloc["rule"]
        if rule == "adult_mass":
            spread(budget, {n: am for n, _, am in bodies if am > 0})
        elif rule == "surface":
            spread(budget, {n: am ** (2 / 3) for n, _, am in bodies if am > 0})
        elif rule == "regions":
            if not math.isclose(sum(alloc["regions"].values()), budget, abs_tol=1e-9):
                raise ValueError(f"{cat}: regions sum to {sum(alloc['regions'].values())}, budget is {budget}")
            by_region(alloc["regions"])
        elif rule == "motors":
            small_kg = alloc["small_motor_kg"]
            n_big = sum(alloc["big"].values())
            big_kg = (budget - small_kg * sum(alloc["small"].values())) / n_big
            if big_kg <= small_kg:
                raise ValueError(f"{cat}: big motor mass {big_kg:.3f} kg is not above small motor mass")
            region_kg: dict[str, float] = {}
            for r, n in alloc["big"].items():
                region_kg[r] = region_kg.get(r, 0.0) + n * big_kg
            for r, n in alloc["small"].items():
                region_kg[r] = region_kg.get(r, 0.0) + n * small_kg
            by_region(region_kg)
        else:
            raise ValueError(f"{cat}: unknown rule {rule!r}")
    return out


def motor_masses(cfg: dict) -> tuple[float, float]:
    """(大电机每个 kg, 小电机每个 kg)，含驱动板分摊。"""
    alloc = cfg["allocation"]["motors_drivers"]
    small = alloc["small_motor_kg"]
    big = (cfg["mass_budget"]["motors_drivers"] - small * sum(alloc["small"].values())) / sum(alloc["big"].values())
    return big, small


def _set_inertials(spec, base: Base, shape: Shape, masses) -> None:
    """质量按分配结果设定；质心随形状移动；惯量 ∝ 质量 × 尺寸²（尺寸取形状缩放的几何平均）。"""
    adult = base.adult
    for i in range(1, adult.nbody):
        name = base.names[i]
        am = float(adult.body_mass[i])
        if am == 0:
            continue  # 无质量的锚点 body
        new = sum(masses[name].values())
        f = float(np.exp(np.log(np.linalg.svd(shape.S[i], compute_uv=False)).mean())) * shape.scale
        P = base.xpos[i] + base.xmat[i] @ adult.body_ipos[i]
        O_pre = shape.origins[i] / shape.scale + np.array([0.0, 0.0, shape.dz])
        Pf = shape.to_final(O_pre + shape.M[i] @ (P - base.xpos[i]))
        b = spec.body(name)
        b.explicitinertial = True
        b.mass = new
        b.ipos = shape.xmat[i].T @ (Pf - shape.origins[i])
        b.iquat = adult.body_iquat[i]
        b.inertia = adult.body_inertia[i] * (new / am) * f**2
        b.fullinertia = [math.nan] * 6


def _scale_dynamics(spec, mass_ratio: float, s: float) -> None:
    """执行器力、被动刚度和阻尼按力矩比例 (质量比 × 整体缩放) 缩放，转子惯量按 (质量比 × 整体缩放²)。

    这些沿用 dm_control 犬模型的设定，只为让参考身体在仿真里能站能动。
    我们自己的执行器参数由 #6 决定。
    """
    f_tau = mass_ratio * s
    f_inertia = mass_ratio * s**2

    def mul(x, f):
        arr = np.asarray(x, dtype=float)
        return float(arr * f) if arr.ndim == 0 else arr * f

    for a in spec.actuators:
        gain = np.asarray(a.gainprm, dtype=float).copy()
        gain[0] *= f_tau
        a.gainprm = gain
        a.biasprm = mul(a.biasprm, f_tau)
        a.forcerange = mul(a.forcerange, f_tau)
    for j in spec.joints:
        j.stiffness = mul(j.stiffness, f_tau)
        j.damping = mul(j.damping, f_tau)
        j.frictionloss = mul(j.frictionloss, f_tau)
        j.armature = mul(j.armature, f_inertia)
    for t in spec.tendons:
        t.stiffness = mul(t.stiffness, f_tau)
        t.damping = mul(t.damping, f_tau)


# ================================================================ 导出表格


def body_dimensions(m: mujoco.MjModel, base: Base | None = None) -> dict[str, float]:
    """默认站姿下的主要外形尺寸（米）和相对肩高的比例，量法同照片。"""
    base = base or load_base()
    mt = model_metrics(base, m)
    out = {f"{k}_m": v for k, v in mt["abs"].items()}
    out.update({f"{k}_ratio": v for k, v in mt["ratios"].items()})
    out["total_mass_kg"] = float(mujoco.mj_getTotalmass(m))
    return out


def joint_table(m: mujoco.MjModel) -> list[dict]:
    """每个关节一行：类型、所在 body、父 body、区域、轴、范围、被动参数、驱动它的执行器。"""
    driven: dict[int, list[str]] = {}
    for a in range(m.nu):
        aname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
        tid = m.actuator_trnid[a, 0]
        if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT:
            driven.setdefault(int(tid), []).append(aname)
        elif m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_TENDON:
            adr, num = m.tendon_adr[tid], m.tendon_num[tid]
            for w in range(adr, adr + num):
                if m.wrap_type[w] == mujoco.mjtWrap.mjWRAP_JOINT:
                    driven.setdefault(int(m.wrap_objid[w]), []).append(aname)
    rows = []
    for j in range(m.njnt):
        b = m.jnt_bodyid[j]
        bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
        dof = m.jnt_dofadr[j]
        lim = bool(m.jnt_limited[j])
        rows.append({
            "joint": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j),
            "type": mujoco.mjtJoint(m.jnt_type[j]).name.removeprefix("mjJNT_").lower(),
            "body": bname,
            "parent_body": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.body_parentid[b]),
            "region": region_of(bname),
            "axis": " ".join(f"{x:.2f}" for x in m.jnt_axis[j]),
            "range_min_deg": round(math.degrees(m.jnt_range[j, 0]), 1) if lim else "",
            "range_max_deg": round(math.degrees(m.jnt_range[j, 1]), 1) if lim else "",
            "stiffness_Nm_per_rad": round(float(m.jnt_stiffness[j]), 4),
            "damping_Nms_per_rad": round(float(m.dof_damping[dof]), 4),
            "armature_kgm2": float(f"{m.dof_armature[dof]:.3g}"),
            "actuators": " ".join(driven.get(j, [])),
        })
    return rows


def mass_table(build: PuppyBuild) -> list[dict]:
    """每个有质量的 body 一行：成年犬质量、幼崽质量及其各类别构成。"""
    cats = list(build.config["mass_budget"])
    rows = []
    for i in range(1, build.adult.nbody):
        name = mujoco.mj_id2name(build.adult, mujoco.mjtObj.mjOBJ_BODY, i)
        if build.adult.body_mass[i] == 0:
            continue
        parts = build.masses[name]
        row = {
            "body": name,
            "region": region_of(name),
            "adult_kg": round(float(build.adult.body_mass[i]), 4),
            "puppy_kg": round(sum(parts.values()), 4),
        }
        row.update({c: round(parts.get(c, 0.0), 4) for c in cats})
        rows.append(row)
    return rows


# ================================================================ 配置读写


def write_shape(params: dict[str, float], path: Path | None = None) -> None:
    """把拟合得到的形状系数写回配置的 [shape] 生成区。"""
    path = path or CONFIG_PATH
    text = path.read_text(encoding="utf-8")
    body = "\n".join(f"{k} = {params[k]:.4f}" for k in SHAPE_KEYS + POSE_KEYS)
    new, n = re.subn(
        r"(# BEGIN generated by scripts/fit_puppy_shape.py[^\n]*\n)(.*?)(# END generated)",
        lambda mt: mt.group(1) + body + "\n" + mt.group(3),
        text,
        flags=re.S,
    )
    if n != 1:
        raise RuntimeError("generated [shape] block not found in config")
    path.write_text(new, encoding="utf-8", newline="\n")  # 仓库统一 LF