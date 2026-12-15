import math
import os
import sys
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from mujoco import mjx  # noqa: E402

from mydog_sim.dog import settled_data  # noqa: E402
from mydog_sim.puppy import (  # noqa: E402
    ABS_RESIDUAL_SCALE,
    ANGLE_METRICS,
    METRICS,
    REGIONS,
    build_puppy,
    joint_table,
    load_config,
    load_puppy_reference,
    model_metrics,
    region_of,
    shape_metrics,
    withers_height,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from photo_targets import compute_targets  # noqa: E402


@pytest.fixture(scope="module")
def build():
    return build_puppy()


def test_withers_height_and_total_mass_match_targets(build):
    cfg = build.config
    assert withers_height(build.model) == pytest.approx(cfg["target"]["withers_height_m"], abs=2e-3)
    assert mujoco.mj_getTotalmass(build.model) == pytest.approx(sum(cfg["mass_budget"].values()), abs=1e-9)


def test_proportions_match_photo_targets(build):
    """编译后的模型按照片量法量出的比例和照片目标的差距，小于照片测量本身的误差（约 5%）。

    比例相差不超过 3%；接近 0 的两项按绝对值：后脚掌角度 2°、后爪位置 0.02 倍肩高。
    """
    got = model_metrics(build.base, build.model)["ratios"]
    targets = build.config["photo_targets"]
    for k in METRICS:
        if k == "back_level":
            adult = model_metrics(build.base, build.adult)["ratios"]["back_level"]
            assert got[k] == pytest.approx(adult, rel=0.03)
        elif k in ABS_RESIDUAL_SCALE:
            assert got[k] == pytest.approx(targets[k], abs=0.1 * ABS_RESIDUAL_SCALE[k] * 2), k
        else:
            assert got[k] == pytest.approx(targets[k], rel=0.03), k


def test_fit_geometry_matches_compiled_model(build):
    """拟合时用的几何计算和编译出的模型一致。"""
    a = shape_metrics(build.base, build.shape)["ratios"]
    b = model_metrics(build.base, build.model)["ratios"]
    for k in METRICS:
        assert a[k] == pytest.approx(b[k], abs=0.05 if k in ANGLE_METRICS else 2e-3), k


def test_photo_targets_in_config_match_measurements():
    """配置里的目标比例就是 scripts/photo_targets.py 从测量表算出来的（胸宽除外，没有可靠数据）。"""
    cfg = load_config()["photo_targets"]
    for k, t in compute_targets().items():
        if t["value"] is None:
            continue
        assert cfg[k] == pytest.approx(t["value"], abs=1e-3), k


def test_puppy_head_is_relatively_larger_than_adult(build):
    adult = model_metrics(build.base, build.adult)["ratios"]
    puppy = model_metrics(build.base, build.model)["ratios"]
    assert puppy["head_length"] > adult["head_length"]
    assert puppy["chest_bottom_height"] < adult["chest_bottom_height"]  # 腿相对更短
    assert puppy["rear_paw_offset"] > adult["rear_paw_offset"]  # 后爪收到身体下方
    assert puppy["paw_length"] > adult["paw_length"]  # 爪子更大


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


def test_feet_rest_on_ground_in_default_pose(build):
    v = build.model.skin_vert.reshape(-1, 3)
    assert abs(v[:, 2].min()) < 2e-3


def test_visual_parts_do_not_collide_or_add_mass(build):
    m = build.model
    for name in ("nose", "ear_flap_L", "ear_flap_R"):
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
        assert g >= 0, name
        assert m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0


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
