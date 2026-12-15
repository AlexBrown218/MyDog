"""#4 动捕解析和重定向管线的测试。大部分不需要下载数据：用合成的 BVH 和模型自己生成的动作。"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest

from mydog_sim.bodies import load_body
from mydog_sim.bvh import forward_kinematics, parse
from mydog_sim.mocap_segments import Features, label_frames, segments
from mydog_sim.retarget import (
    KEYPOINTS, NAMES, PAW_IDX, REFERENCE_POSE, Retargeter, floor_clearance, floor_height, grounded_rest_keypoints,
    lock_contacts, model_keypoints, reference_from_frame, source_keypoints, standing_score, transfer_keypoints,
)

DATA = Path(__file__).resolve().parents[1] / "data" / "ai4animation" / "MotionCapture"

SIMPLE_BVH = """HIERARCHY
ROOT Hips
{
  OFFSET 0 0 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Leg
  {
    OFFSET 10 0 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    End Site
    {
      OFFSET 0 -20 0
    }
  }
}
MOTION
Frames: 2
Frame Time: 0.0166667
0 50 0 0 0 0 0 0 0
100 50 0 90 0 0 0 0 0
"""

# AI4Animation 犬骨骼的层级（名字、父关节、偏移 cm、End Site 偏移），与数据文件一致
SKELETON = [
    ("Hips", None, (0, 0, 0), None),
    ("Spine", "Hips", (0, 0, 0), None),
    ("Spine1", "Spine", (19, 0, 0), None),
    ("Neck", "Spine1", (22.5, 0.6, 0), None),
    ("Head", "Neck", (14, 0.03, 0), (17, 0, 0)),
    ("LeftShoulder", "Spine1", (19.8, 3.7, 4.3), None),
    ("LeftArm", "LeftShoulder", (8, 0, 0), None),
    ("LeftForeArm", "LeftArm", (15.2, 0, 0), None),
    ("LeftHand", "LeftForeArm", (17.8, 0, 0), (7.2, 0, 0)),
    ("RightShoulder", "Spine1", (19.8, 3.7, -4.3), None),
    ("RightArm", "RightShoulder", (8, 0, 0.15), None),
    ("RightForeArm", "RightArm", (15.2, 0, 0), None),
    ("RightHand", "RightForeArm", (17.8, 0, 0), (7.2, 0, 0)),
    ("LeftUpLeg", "Hips", (5.98, -7.67, 4.79), None),
    ("LeftLeg", "LeftUpLeg", (16, 0, 0), None),
    ("LeftFoot", "LeftLeg", (18, 0, 0), (0, -10.8, 0)),
    ("RightUpLeg", "Hips", (5.98, -7.67, -4.79), None),
    ("RightLeg", "RightUpLeg", (16, 0, 0), None),
    ("RightFoot", "RightLeg", (18, 0, 0), (0, -10.8, 0)),
    ("Tail", "Hips", (6.84, -0.72, 0), None),
    ("Tail1", "Tail", (12, 0, 0), (12, 0, 0)),
]


def _skeleton_bvh(frames: np.ndarray) -> str:
    """按 SKELETON 写一个 BVH 文本；frames 的列按 SKELETON 顺序（根 6 个通道，其他 3 个）。"""
    children = {n: [c for c, p, _, _ in SKELETON if p == n] for n, _, _, _ in SKELETON}
    info = {n: (o, e) for n, _, o, e in SKELETON}
    lines = ["HIERARCHY"]

    def emit(name: str, depth: int) -> None:
        pad = "  " * depth
        o, e = info[name]
        lines.append(f"{pad}{'ROOT' if depth == 0 else 'JOINT'} {name}")
        lines.append(f"{pad}{{")
        lines.append(f"{pad}  OFFSET {o[0]} {o[1]} {o[2]}")
        ch = "6 Xposition Yposition Zposition Zrotation Xrotation Yrotation" if depth == 0 else "3 Zrotation Xrotation Yrotation"
        lines.append(f"{pad}  CHANNELS {ch}")
        for c in children[name]:
            emit(c, depth + 1)
        if e is not None:
            lines.extend([f"{pad}  End Site", f"{pad}  {{", f"{pad}    OFFSET {e[0]} {e[1]} {e[2]}", f"{pad}  }}"])
        lines.append(f"{pad}}}")

    # BVH 里通道的顺序是深度优先；SKELETON 已按深度优先排好
    emit("Hips", 0)
    lines += ["MOTION", f"Frames: {len(frames)}", "Frame Time: 0.0166667"]
    lines += [" ".join(f"{v:.6f}" for v in row) for row in frames]
    return "\n".join(lines) + "\n"


def _random_dog_motion(tmp_path: Path, n: int = 30, seed: int = 0):
    rng = np.random.default_rng(seed)
    J = len(SKELETON)
    frames = np.zeros((n, 6 + 3 * (J - 1)))
    t = np.arange(n) / 60
    frames[:, 0] = 50 * t  # 沿 x 走
    frames[:, 1] = 47 + rng.normal(0, 1, n)
    frames[:, 3:] = rng.normal(0, 15, (n, frames.shape[1] - 3))  # 各关节随机转动，度
    p = tmp_path / "dog.bvh"
    p.write_text(_skeleton_bvh(frames), encoding="utf-8")
    return parse(p)


def test_parse_and_forward_kinematics(tmp_path):
    p = tmp_path / "simple.bvh"
    p.write_text(SIMPLE_BVH, encoding="utf-8")
    m = parse(p)
    assert m.names == ["Hips", "Leg"]
    assert m.frames.shape == (2, 9)
    assert m.fps == pytest.approx(60, rel=1e-4)
    pos, rot, end = forward_kinematics(m)
    # 厘米 → 米，y 朝上 → z 朝上：(x, y, z)_bvh → (x, -z, y)
    np.testing.assert_allclose(pos[0, 0], [0, 0, 0.5], atol=1e-12)
    np.testing.assert_allclose(pos[0, 1], [0.1, 0, 0.5], atol=1e-12)
    np.testing.assert_allclose(end[0, 1], [0.1, 0, 0.3], atol=1e-12)
    # 第 2 帧：根平移 1 m，绕 BVH 的 z 轴（MuJoCo 的 -y 轴）转 90°
    np.testing.assert_allclose(pos[1, 1], [1.0, 0, 0.6], atol=1e-12)
    np.testing.assert_allclose(end[1, 1], [1.2, 0, 0.6], atol=1e-12)
    assert np.isnan(end[0, 0]).all()
    np.testing.assert_allclose(rot[1, 0] @ rot[1, 0].T, np.eye(3), atol=1e-12)


def test_transfer_identity_on_own_skeleton(tmp_path):
    """成年犬 → 成年犬：迁移到动捕骨骼自己身上，应完全复原（只差地面平移）。"""
    m = _random_dog_motion(tmp_path)
    ref = reference_from_frame(m, 0)
    out = transfer_keypoints(m, ref, ref.points)
    src = source_keypoints(m)
    src[:, :, 2] -= floor_height(src)
    np.testing.assert_allclose(out, src, atol=1e-9)


def test_transfer_keeps_target_bone_lengths(tmp_path):
    m = _random_dog_motion(tmp_path, seed=1)
    ref = reference_from_frame(m, 0)
    target = grounded_rest_keypoints(load_body("puppy", "floor"))
    out = transfer_keypoints(m, ref, target)
    for k, kp in enumerate(KEYPOINTS):
        if kp.parent is None:
            continue
        p = NAMES.index(kp.parent)
        np.testing.assert_allclose(np.linalg.norm(out[:, k] - out[:, p], axis=1),
                                   np.linalg.norm(target[k] - target[p]), rtol=1e-9)


def _model_targets(m: mujoco.MjModel, Q: np.ndarray) -> np.ndarray:
    d = mujoco.MjData(m)
    out = np.zeros((len(Q), len(KEYPOINTS), 3))
    for f, q in enumerate(Q):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        out[f] = model_keypoints(m, d)
    return out


@pytest.mark.parametrize("body", ["puppy", "dog"])
def test_ik_identity(body):
    """模型自己的姿态 → 关键点 → 逆运动学（关掉正则）应解回同样的关键点。"""
    m = load_body(body, "full")
    rng = np.random.default_rng(0)
    Q = np.tile(m.qpos0, (4, 1))
    hinge = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    for j in hinge:
        a = m.jnt_qposadr[j]
        lo, hi = m.jnt_range[j]
        Q[:, a] = np.clip(m.qpos0[a] + 0.1 * np.cumsum(rng.normal(0, 1, 4)), lo, hi)
    Q[:, 0] += 0.01 * np.arange(4)
    _, res = Retargeter(m, posture_weight=0.0, floor_weight=0.0).run(_model_targets(m, Q), iters=60)
    assert np.linalg.norm(res, axis=2).max() < 5e-4  # 0.5 mm（正式重定向的误差是毫米级）


def test_floor_term_keeps_body_above_ground():
    m = load_body("puppy", "full")
    target = grounded_rest_keypoints(m)
    target[:, 2] -= 0.02  # 关键点整体压进地面 2 cm
    d = mujoco.MjData(m)
    for fw, ok in ((0.0, False), (100.0, True)):
        q, _ = Retargeter(m, floor_weight=fw).run(target[None], first_iters=100)
        d.qpos[:] = q[0]
        mujoco.mj_kinematics(m, d)
        assert (floor_clearance(m, d) > -1e-3) == ok


def test_lock_contacts():
    F = 40
    targets = np.zeros((F, len(KEYPOINTS), 3))
    paw = PAW_IDX[0]
    targets[:, paw, 0] = np.linspace(0, 0.2, F)  # 爪子一直往前滑
    targets[:, paw, 2] = 0.03
    contact = np.zeros((F, 4), bool)
    contact[10:30, 0] = True
    out = lock_contacts(targets, contact, paw_z=np.full(4, 0.005), blend=4)
    locked = out[10:30, paw]
    assert np.ptp(locked[:, 0]) == 0 and np.allclose(locked[:, 2], 0.005)
    assert locked[0, 0] == pytest.approx(targets[10:30, paw, 0].mean())
    np.testing.assert_array_equal(out[:6, paw], targets[:6, paw])  # 过渡段以外不动
    np.testing.assert_array_equal(out[34:, paw], targets[34:, paw])
    np.testing.assert_array_equal(np.delete(out, paw, axis=1), np.delete(targets, paw, axis=1))


def test_label_frames():
    n = 120  # 每段 2 s
    blocks = [  # (v/sqrt(gh), 髋高比, 背中段高比, 侧倾角, 期望标签)
        (0.3, 1.0, 1.0, 0.0, "walk"),
        (0.0, 0.3, 0.6, 0.0, "sit"),
        (0.0, 0.3, 0.3, 5.0, "lie"),
        (0.0, 0.3, 0.3, 80.0, "other"),  # 侧倒躺着不算趴
    ]
    col = lambda i: np.concatenate([np.full(n, b[i]) for b in blocks])  # noqa: E731
    h = 0.47
    f = Features(t=np.arange(n * len(blocks)) / 60, speed=col(0) * np.sqrt(9.81 * h), froude_speed=col(0),
                 hips_rel=col(1), chest_rel=col(2), diag_corr=np.zeros(n * len(blocks)), roll_deg=col(3),
                 h_stand=h, chest_stand=0.38)
    lab = label_frames(f)
    for i, b in enumerate(blocks):
        assert (lab[i * n + 5: (i + 1) * n - 5] == b[4]).all(), b
    segs = segments(lab, 60, 1.0)
    assert [s[0] for s in segs] == ["walk", "sit", "lie"]


@pytest.mark.skipif(not DATA.exists(), reason="先运行 scripts/download_ai4animation.py")
def test_reference_pose_is_standing():
    f, frame = REFERENCE_POSE
    m = parse(DATA / f)
    assert np.isfinite(standing_score(m)[frame])
    ref = reference_from_frame(m, frame)
    # 左侧关节在朝向的左边（+y）
    assert ref.points[NAMES.index("hip_L"), 1] > 0 > ref.points[NAMES.index("hip_R"), 1]
    assert ref.points[NAMES.index("shoulder_L"), 1] > 0 > ref.points[NAMES.index("shoulder_R"), 1]
