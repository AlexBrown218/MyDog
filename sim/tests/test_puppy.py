import math
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from mujoco import mjx  # noqa: E402

from mydog_sim.dog import settled_data  # noqa: E402
from mydog_sim.puppy import (  # noqa: E402
    REGIONS,
    body_dimensions,
    build_puppy,
    joint_table,
    load_config,
    load_puppy_reference,
    region_of,
    withers_height,
)


@pytest.fixture(scope="module")
def build():
    return build_puppy()


def test_withers_height_and_total_mass_match_targets(build):
    cfg = build.config
    assert withers_height(build.model) == pytest.approx(cfg["target"]["withers_height_m"], abs=1e-3)
    assert mujoco.mj_getTotalmass(build.model) == pytest.approx(sum(cfg["mass_budget"].values()), abs=1e-9)


def test_every_massive_body_has_a_region(build):
    for i in range(1, build.model.nbody):
        name = mujoco.mj_id2name(build.model, mujoco.mjtObj.mjOBJ_BODY, i)
        assert region_of(name) in REGIONS, name


def test_each_category_sums_to_its_budget(build):
    for cat, budget in build.config["mass_budget"].items():
        got = sum(parts.get(cat, 0.0) for parts in build.masses.values())
        assert got == pytest.approx(budget, abs=1e-9), cat


def test_region_allocations_follow_config(build):
    for cat, alloc in build.config["allocation"].items():
        if alloc["rule"] != "regions":
            continue
        for region, kg in alloc["regions"].items():
            got = sum(p.get(cat, 0.0) for n, p in build.masses.items() if region_of(n) == region)
            assert got == pytest.approx(kg, abs=1e-9), (cat, region)


def test_head_is_scaled_beyond_body(build):
    def size(m, geom):
        return m.geom_size[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, geom), 0]

    s, k = build.scale, build.head_scale
    assert size(build.model, "skull0_collision") / size(build.adult, "skull0_collision") == pytest.approx(s * k)
    assert size(build.model, "collision_torso") / size(build.adult, "collision_torso") == pytest.approx(s)


def test_head_is_relatively_larger_than_adult(build):
    adult, puppy = body_dimensions(build.adult), body_dimensions(build.model)
    assert puppy["head_length_to_withers"] > adult["head_length_to_withers"]


def test_feet_rest_on_ground_in_default_pose(build):
    v = build.model.skin_vert.reshape(-1, 3)
    assert abs(v[:, 2].min()) < 2e-3


def test_joint_table_covers_all_joints(build):
    rows = joint_table(build.model)
    assert len(rows) == build.model.njnt
    assert sum(1 for r in rows if r["actuators"]) > 0


@pytest.mark.parametrize("collision", ["full", "floor"])
def test_random_control_is_stable(collision):
    m = load_puppy_reference(collision=collision)
    d = mujoco.MjData(m)
    rng = np.random.default_rng(0)
    for i in range(1000):  # 5 s
        if i % 20 == 0:
            d.ctrl[:] = rng.uniform(-1, 1, m.nu)
        mujoco.mj_step(m, d)
    assert np.all(np.isfinite(d.qpos))
    assert np.abs(d.qvel).max() < 1e3


def test_mjx_jax_floor_step_is_finite():
    m = load_puppy_reference(collision="floor")
    d = settled_data(m, seconds=0.2)
    mx = mjx.put_model(m, impl="jax")
    dx = jax.jit(mjx.step)(mx, mjx.put_data(m, d, impl="jax"))
    assert np.all(np.isfinite(np.asarray(dx.qpos)))


def test_config_masses_sum_to_target():
    cfg = load_config()
    assert math.isclose(sum(cfg["mass_budget"].values()), 7.5)
