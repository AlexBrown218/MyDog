"""三个月金毛幼崽的参考身体（#3）。

从 dm_control 成年犬模型出发：
  1. 整体等比缩放，使肩高等于目标值；
  2. 头和下颌在此基础上再放大 head_scale 倍（A16），皮肤按绑定权重平滑过渡；
  3. 按重量预算把总质量分到各身体区域（A2、A17），转动惯量随质量和尺寸缩放；
  4. 执行器力、关节被动刚度和阻尼按力矩比例缩放，转子惯量按惯量比例缩放。

所有参数在 sim/configs/puppy_body.toml。模型由代码按配置生成，配置是唯一的数据来源。
"""

from __future__ import annotations

import math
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


def region_of(body_name: str) -> str | None:
    """body 所属的身体区域；world 返回 None。"""
    if body_name in HEAD_BODIES:
        return "head"
    if body_name == "torso":
        return "torso"
    if body_name == "pelvis":
        return "pelvis"
    prefixes = {
        "C_": "neck",
        "L_": "lumbar",
        "Ca_": "tail",
        "scapula_": "foreleg_prox",
        "upper_arm_": "foreleg_prox",
        "lower_arm_": "foreleg_dist",
        "hand_": "foreleg_dist",
        "finger_": "foreleg_dist",
        "upper_leg_": "hindleg_prox",
        "lower_leg_": "hindleg_dist",
        "foot_": "hindleg_dist",
        "toe_": "hindleg_dist",
    }
    for p, r in prefixes.items():
        if body_name.startswith(p):
            return r
    return None


def load_config(path: Path | None = None) -> dict:
    with open(path or CONFIG_PATH, "rb") as f:
        return tomllib.load(f)


@dataclass
class PuppyBuild:
    """build_puppy 的结果。"""

    model: mujoco.MjModel  # 幼崽参考身体（原版碰撞）
    spec: mujoco.MjSpec
    adult: mujoco.MjModel  # 作为起点的成年犬模型
    scale: float  # 整体缩放倍数
    head_scale: float  # 头部在整体缩放之上的额外倍数
    masses: dict[str, dict[str, float]]  # body 名称 -> 质量类别 -> kg
    config: dict


def build_puppy(config: dict | None = None) -> PuppyBuild:
    cfg = config if config is not None else load_config()
    spec = dm_control_dog_spec()
    adult = spec.compile()

    s = cfg["target"]["withers_height_m"] / withers_height(adult)
    k = float(cfg["target"]["head_scale"])

    _scale_geometry(spec, s, k)
    _set_skin(spec, adult, s, k)
    masses = allocate_masses(adult, cfg)
    _set_inertials(spec, adult, masses, s, k)
    total_new = sum(sum(c.values()) for c in masses.values())
    _scale_dynamics(spec, total_new / float(adult.body_mass.sum()), s)

    model = spec.compile()
    got = withers_height(model)
    if abs(got - cfg["target"]["withers_height_m"]) > 1e-3:
        raise RuntimeError(f"withers height {got:.4f} m does not match target")
    return PuppyBuild(model, spec, adult, s, k, masses, cfg)


def load_puppy_reference(collision: str = "full", config: dict | None = None) -> mujoco.MjModel:
    """幼崽参考身体，碰撞模式同 mydog_sim.dog.load_dm_control_dog。"""
    m = build_puppy(config).model
    apply_collision_mode(m, collision)
    return m


# ---------------------------------------------------------------- 几何缩放


def _scale_geometry(spec: mujoco.MjSpec, s: float, k: float) -> None:
    """头部（skull、jaw）的局部几何按 s*k 缩放，其余按 s。"""

    def factor(body) -> float:
        return s * k if body.name in HEAD_BODIES else s

    mesh_factor: dict[str, float] = {}
    for body in spec.bodies:
        if body.name == "world":
            for cam in body.cameras:
                cam.pos = np.asarray(cam.pos) * s
            continue
        f = factor(body)
        body.pos = np.asarray(body.pos) * factor(body.parent)
        for g in body.geoms:
            g.pos = np.asarray(g.pos) * f
            if g.type == mujoco.mjtGeom.mjGEOM_MESH:
                prev = mesh_factor.setdefault(g.meshname, f)
                if not math.isclose(prev, f):
                    raise RuntimeError(f"mesh {g.meshname} is shared between head and body")
            else:
                g.size = np.asarray(g.size) * f
        for site in body.sites:
            site.pos = np.asarray(site.pos) * f
            site.size = np.asarray(site.size) * f
        for j in body.joints:
            j.pos = np.asarray(j.pos) * f
        for cam in body.cameras:
            cam.pos = np.asarray(cam.pos) * f
    for mesh in spec.meshes:
        if mesh.name in mesh_factor:
            mesh.scale = np.asarray(mesh.scale) * mesh_factor[mesh.name]


def _bone_weight(m: mujoco.MjModel, bodies: tuple[str, ...]) -> np.ndarray:
    """每个皮肤顶点绑定到给定骨骼的权重之和。"""
    ids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in bodies}
    w = np.zeros(int(m.skin_vertnum[0]))
    for bone in range(int(m.skin_bonenum[0])):
        if m.skin_bonebodyid[bone] in ids:
            a, n = m.skin_bonevertadr[bone], m.skin_bonevertnum[bone]
            np.add.at(w, m.skin_bonevertid[a:a + n], m.skin_bonevertweight[a:a + n])
    return w


def _set_skin(spec: mujoco.MjSpec, adult: mujoco.MjModel, s: float, k: float) -> None:
    """把皮肤数据从文件改为内联，并做同样的缩放。

    皮肤的绑定姿态就是默认站姿（qpos0）。整体缩放：顶点和骨骼绑定位置都乘 s。
    头部：以 skull 原点为中心，按头部骨骼的绑定权重 w 放大 1+(k-1)w 倍，脖子处平滑过渡。
    """
    v = adult.skin_vert.reshape(-1, 3) * s
    bind = adult.skin_bonebindpos.reshape(-1, 3) * s
    d = mujoco.MjData(adult)
    mujoco.mj_forward(adult, d)
    pivot = d.xpos[mujoco.mj_name2id(adult, mujoco.mjtObj.mjOBJ_BODY, "skull")] * s

    w = _bone_weight(adult, HEAD_BODIES)
    v = pivot + (1 + (k - 1) * w)[:, None] * (v - pivot)
    names = [mujoco.mj_id2name(adult, mujoco.mjtObj.mjOBJ_BODY, b) for b in adult.skin_bonebodyid]
    for i, name in enumerate(names):
        if name in HEAD_BODIES:
            bind[i] = pivot + k * (bind[i] - pivot)

    sk = spec.skins[0]
    sk.file = ""
    sk.vert = v.ravel().tolist()
    sk.face = adult.skin_face.ravel().tolist()
    sk.texcoord = adult.skin_texcoord.ravel().tolist()
    sk.bodyname = names
    sk.bindpos = bind.ravel().tolist()
    sk.bindquat = adult.skin_bonebindquat.ravel().tolist()
    vid, vw = [], []
    for bone in range(int(adult.skin_bonenum[0])):
        a, n = adult.skin_bonevertadr[bone], adult.skin_bonevertnum[bone]
        vid.append(adult.skin_bonevertid[a:a + n].tolist())
        vw.append(adult.skin_bonevertweight[a:a + n].tolist())
    sk.vertid = vid
    sk.vertweight = vw


# ---------------------------------------------------------------- 质量分配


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


def _set_inertials(spec, adult, masses, s: float, k: float) -> None:
    """质量按分配结果设定；质心位置随尺寸缩放；惯量 ∝ 质量 × 尺寸²。"""
    for i in range(1, adult.nbody):
        name = mujoco.mj_id2name(adult, mujoco.mjtObj.mjOBJ_BODY, i)
        am = float(adult.body_mass[i])
        if am == 0:
            continue  # 无质量的锚点 body
        new = sum(masses[name].values())
        f = s * k if name in HEAD_BODIES else s
        b = spec.body(name)
        b.explicitinertial = True
        b.mass = new
        b.ipos = adult.body_ipos[i] * f
        b.iquat = adult.body_iquat[i]
        b.inertia = adult.body_inertia[i] * (new / am) * f**2
        b.fullinertia = [math.nan] * 6


def _scale_dynamics(spec, mass_ratio: float, s: float) -> None:
    """执行器力、被动刚度和阻尼按力矩比例 (质量比 × 尺寸比) 缩放，转子惯量按 (质量比 × 尺寸比²)。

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


# ---------------------------------------------------------------- 测量


def _skin_at_qpos0(m: mujoco.MjModel) -> np.ndarray:
    """默认站姿下的皮肤顶点。要求皮肤绑定姿态就是 qpos0。"""
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    bind = m.skin_bonebindpos.reshape(-1, 3)
    err = np.abs(bind - d.xpos[m.skin_bonebodyid]).max()
    if err > 1e-4:
        raise RuntimeError(f"skin bind pose differs from qpos0 by {err:.2e} m")
    return m.skin_vert.reshape(-1, 3)


def _mesh_world_vertices(m: mujoco.MjModel, d: mujoco.MjData, geom: str) -> np.ndarray:
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, geom)
    mid = m.geom_dataid[g]
    a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
    return d.geom_xpos[g] + m.mesh_vert[a:a + n] @ d.geom_xmat[g].reshape(3, 3).T


def withers_height(m: mujoco.MjModel) -> float:
    """肩高：默认站姿下，肩胛骨最高点正上方的皮肤离地高度（地面 z=0）。

    对应实际测量时"摸到肩胛骨顶端、量它上方的皮肤"。左右各量一次取平均：
    以肩胛骨网格的最高点为准，在水平半径 1% 体长内、比该点高的皮肤顶点里取最低的一个。

    注意：不能用同一 x 处背中线的最高点。dm_control 犬的默认站姿抬着头，
    颈部正好盖在肩胛顶端上方，那样量会高约 4 cm（成年犬 59.8 cm 对 55.6 cm）。
    """
    v = _skin_at_qpos0(m)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    r = 0.01 * np.ptp(v[:, 0])
    heights = []
    for geom in ("Scapula_L", "Scapula_R"):
        sv = _mesh_world_vertices(m, d, geom)
        x0, y0, z0 = sv[np.argmax(sv[:, 2])]
        above = (np.hypot(v[:, 0] - x0, v[:, 1] - y0) <= r) & (v[:, 2] > z0)
        if not above.any():
            raise RuntimeError(f"no skin found above {geom}")
        heights.append(v[above, 2].min())
    return float(np.mean(heights))


def body_dimensions(m: mujoco.MjModel) -> dict[str, float]:
    """默认站姿下的主要外形尺寸（单位 m），全部量在皮肤上。"""
    v = _skin_at_qpos0(m)
    head = _bone_weight(m, HEAD_BODIES) >= 0.5
    tail = _bone_weight(m, tuple(f"Ca_{i}" for i in range(1, 22))) >= 0.5
    body = ~head & ~tail
    wh = withers_height(m)
    head_len = float(np.ptp(v[head, 0]))
    return {
        "withers_height": wh,
        "length_overall": float(np.ptp(v[:, 0])),
        "length_without_tail": float(v[~tail, 0].max() - v[~tail, 0].min()),
        "trunk_length": float(np.ptp(v[body, 0])),
        "head_length": head_len,
        "head_height": float(np.ptp(v[head, 2])),
        "head_width": float(np.ptp(v[head, 1])),
        "head_length_to_withers": head_len / wh,
        "total_mass_kg": float(mujoco.mj_getTotalmass(m)),
    }


# ---------------------------------------------------------------- 导出表格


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
