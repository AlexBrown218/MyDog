import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from mujoco import mjx  # noqa: E402

from mydog_sim.dog import load_dm_control_dog, model_summary, settled_data  # noqa: E402


def test_dog_model_loads():
    m = load_dm_control_dog()
    s = model_summary(m)
    assert s["nu"] > 0
    assert s["nq"] > 7  # 浮动基座 + 关节
    assert s["total_mass_kg"] > 0


def test_settled_state_is_finite():
    m = load_dm_control_dog()
    d = settled_data(m, seconds=0.2)
    assert np.all(np.isfinite(d.qpos))


def test_floor_mode_only_contacts_floor():
    m = load_dm_control_dog(collision="floor")
    d = settled_data(m, seconds=1.0)
    plane = int(mujoco.mjtGeom.mjGEOM_PLANE)
    assert d.ncon > 0, "狗落地后应该和地面有接触"
    for c in d.contact[: d.ncon]:
        types = {int(m.geom_type[c.geom1]), int(m.geom_type[c.geom2])}
        assert plane in types, "floor 模式下不应出现身体部件之间的接触"


def test_mjx_jax_rejects_full_collisions():
    # 原版碰撞含椭球—长方体组合，MJX jax 后端不支持；这条测试记录这个限制
    m = load_dm_control_dog(collision="full")
    with pytest.raises(NotImplementedError):
        mjx.put_model(m, impl="jax")


def test_mjx_jax_step_is_finite():
    m = load_dm_control_dog(collision="floor")
    d = settled_data(m, seconds=0.2)
    mx = mjx.put_model(m, impl="jax")
    dx = mjx.put_data(m, d, impl="jax")
    dx = jax.jit(mjx.step)(mx, dx)
    assert np.all(np.isfinite(np.asarray(dx.qpos)))
