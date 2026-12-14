"""dm_control 犬模型的加载和概况工具。

这里只加载 dm_control 原版（成年犬）模型，供环境检查和基准测试使用。
缩放到三个月金毛幼崽的参考身体由 #3 完成。
"""

from __future__ import annotations

import mujoco
import numpy as np


COLLISION_MODES = ("full", "floor")

# dm_control 犬模型的牙齿碰撞体（为叼球任务准备），行走仿真用不到
_TEETH_PREFIXES = ("Canine", "Incisors", "Molars", "Premolars")


def load_dm_control_dog(
    collision: str = "full", floor_size: float = 10, remove_ball: bool = True
) -> mujoco.MjModel:
    """载入 dm_control suite 里的犬模型。

    collision:
      "full"  原版碰撞设置，含身体各部件之间的自碰撞（约 5,500 对候选）。
              MJX 的 jax 后端不支持其中的椭球—长方体组合，只能用 MuJoCo C 版或 warp 后端。
      "floor" 只保留身体与地面的碰撞，去掉自碰撞和牙齿碰撞体（约 80 对候选）。
              这是步态训练常用的简化；它是否足够，见 docs/assumptions.md 的 A15。
    """
    if collision not in COLLISION_MODES:
        raise ValueError(f"collision must be one of {COLLISION_MODES}, got {collision!r}")
    from dm_control.suite import dog  # 延迟导入：dm_control 导入较慢

    xml, assets = dog.get_model_and_assets(floor_size=floor_size, remove_ball=remove_ball)
    if isinstance(xml, bytes):
        xml = xml.decode()
    m = mujoco.MjModel.from_xml_string(xml, assets)
    if collision == "floor":
        _floor_only_collisions(m)
    return m


def _floor_only_collisions(m: mujoco.MjModel) -> None:
    """把碰撞改成只与地面发生。

    MuJoCo 的规则：两个几何体在 (contype1 & conaffinity2) 或 (contype2 & conaffinity1) 非零时碰撞。
    地面设为 contype=1、conaffinity=1，身体设为 contype=2、conaffinity=1：
    身体对地面 1&1=1 会碰撞，身体对身体 2&1=0 不碰撞。
    """
    plane = int(mujoco.mjtGeom.mjGEOM_PLANE)
    for i in range(m.ngeom):
        if not (m.geom_contype[i] or m.geom_conaffinity[i]):
            continue
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if m.geom_type[i] == plane:
            m.geom_contype[i], m.geom_conaffinity[i] = 1, 1
        elif name.startswith(_TEETH_PREFIXES):
            m.geom_contype[i], m.geom_conaffinity[i] = 0, 0
        else:
            m.geom_contype[i], m.geom_conaffinity[i] = 2, 1


def model_summary(m: mujoco.MjModel) -> dict:
    """模型规模和求解器设置，写进基准结果里便于对比。"""
    return {
        "nq": int(m.nq),
        "nv": int(m.nv),
        "nu": int(m.nu),
        "nbody": int(m.nbody),
        "njnt": int(m.njnt),
        "ngeom": int(m.ngeom),
        "ntendon": int(m.ntendon),
        "nmesh": int(m.nmesh),
        "timestep_s": float(m.opt.timestep),
        "total_mass_kg": float(mujoco.mj_getTotalmass(m)),
        "solver": mujoco.mjtSolver(m.opt.solver).name,
        "iterations": int(m.opt.iterations),
        "ls_iterations": int(m.opt.ls_iterations),
        "cone": mujoco.mjtCone(m.opt.cone).name,
        "integrator": mujoco.mjtIntegrator(m.opt.integrator).name,
    }


def settled_data(m: mujoco.MjModel, seconds: float = 1.0) -> mujoco.MjData:
    """从默认姿态零控制仿真一段时间，让狗落地，得到带接触的典型状态。"""
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    n = int(round(seconds / m.opt.timestep))
    for _ in range(n):
        mujoco.mj_step(m, d)
    if not np.all(np.isfinite(d.qpos)):
        raise RuntimeError("settled state contains non-finite qpos")
    return d
