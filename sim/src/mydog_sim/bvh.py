"""BVH 动捕文件的解析和正向运动学（#4）。

只读取数据，不执行文件里的任何内容。坐标约定：
  - BVH 原始数据：厘米，y 轴朝上（AI4Animation 犬类数据如此）；
  - 返回的世界坐标：米，z 轴朝上（x_mj, y_mj, z_mj) = (x_bvh, -z_bvh, y_bvh) / 100，右手系不变。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Joint:
    name: str
    parent: int  # -1 表示根
    offset: np.ndarray  # 相对父关节的偏移（BVH 单位）
    channels: list[str] = field(default_factory=list)
    end_offset: np.ndarray | None = None  # End Site 的偏移（若有）


@dataclass
class Motion:
    joints: list[Joint]
    frames: np.ndarray  # (nframe, nchannel)
    frame_time: float

    @property
    def names(self) -> list[str]:
        return [j.name for j in self.joints]

    @property
    def fps(self) -> float:
        return 1.0 / self.frame_time


def parse(path: str | Path) -> Motion:
    tokens = Path(path).read_text(encoding="utf-8", errors="replace").split()
    i = 0
    joints: list[Joint] = []
    stack: list[int] = []
    in_end = False

    def take() -> str:
        nonlocal i
        t = tokens[i]
        i += 1
        return t

    if take() != "HIERARCHY":
        raise ValueError("not a BVH file")
    while i < len(tokens):
        t = take()
        if t in ("ROOT", "JOINT"):
            joints.append(Joint(take(), stack[-1] if stack else -1, np.zeros(3)))
        elif t == "End":
            take()  # "Site"
            in_end = True
        elif t == "{":
            stack.append(len(joints) - 1) if not in_end else None
        elif t == "}":
            if in_end:
                in_end = False
            else:
                stack.pop()
        elif t == "OFFSET":
            off = np.array([float(take()) for _ in range(3)])
            if in_end:
                joints[-1 if not stack else stack[-1]].end_offset = off
            else:
                joints[-1].offset = off
        elif t == "CHANNELS":
            n = int(take())
            joints[-1].channels = [take() for _ in range(n)]
        elif t == "MOTION":
            break
    if take() != "Frames:":
        raise ValueError("missing Frames")
    nframe = int(take())
    take(), take()  # "Frame" "Time:"
    frame_time = float(take())
    nch = sum(len(j.channels) for j in joints)
    data = np.array(tokens[i:i + nframe * nch], dtype=float).reshape(nframe, nch)
    return Motion(joints, data, frame_time)


def _axis_rot(axis: str, deg: np.ndarray) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    R = np.zeros(a.shape + (3, 3))
    if axis == "X":
        R[..., 0, 0] = 1
        R[..., 1, 1], R[..., 1, 2], R[..., 2, 1], R[..., 2, 2] = c, -s, s, c
    elif axis == "Y":
        R[..., 1, 1] = 1
        R[..., 0, 0], R[..., 0, 2], R[..., 2, 0], R[..., 2, 2] = c, s, -s, c
    else:
        R[..., 2, 2] = 1
        R[..., 0, 0], R[..., 0, 1], R[..., 1, 0], R[..., 1, 1] = c, -s, s, c
    return R


# BVH（y 朝上）到 MuJoCo（z 朝上）：x -> x，y -> z，z -> -y
TO_MJ = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])


def forward_kinematics(m: Motion, unit: float = 0.01) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (关节世界位置 (F, J, 3)，关节世界旋转 (F, J, 3, 3)，End Site 位置 (F, J, 3)，无 End Site 为 nan)。

    位置单位米、z 朝上。旋转按 BVH 通道顺序相乘（例如 Zrotation Xrotation Yrotation -> Rz·Rx·Ry）。
    """
    F, J = len(m.frames), len(m.joints)
    pos = np.zeros((F, J, 3))
    rot = np.zeros((F, J, 3, 3))
    end = np.full((F, J, 3), np.nan)
    col = 0
    for j, jt in enumerate(m.joints):
        R = np.tile(np.eye(3), (F, 1, 1))
        local_pos = np.tile(jt.offset, (F, 1))
        for ch in jt.channels:
            v = m.frames[:, col]
            col += 1
            if ch.endswith("position"):
                local_pos[:, "XYZ".index(ch[0])] = v
            else:
                R = R @ _axis_rot(ch[0], v)
        if jt.parent < 0:
            pos[:, j] = local_pos
            rot[:, j] = R
        else:
            p = jt.parent
            pos[:, j] = pos[:, p] + np.einsum("fij,fj->fi", rot[:, p], local_pos)
            rot[:, j] = rot[:, p] @ R
        if jt.end_offset is not None:
            end[:, j] = pos[:, j] + np.einsum("fij,j->fi", rot[:, j], jt.end_offset)
    conv = lambda P: (P @ TO_MJ.T) * unit  # noqa: E731
    return conv(pos), TO_MJ @ rot @ TO_MJ.T, conv(end)
