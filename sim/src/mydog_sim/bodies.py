"""按名字载入仿真用的身体模型，供脚本的 --body 参数使用。"""

from __future__ import annotations

import mujoco

BODIES = ("dog", "puppy")


def load_body(body: str = "dog", collision: str = "full") -> mujoco.MjModel:
    """dog：dm_control 成年犬原版；puppy：#3 的幼崽参考身体。"""
    if body == "dog":
        from mydog_sim.dog import load_dm_control_dog

        return load_dm_control_dog(collision=collision)
    if body == "puppy":
        from mydog_sim.puppy import load_puppy_reference

        return load_puppy_reference(collision=collision)
    raise ValueError(f"body must be one of {BODIES}, got {body!r}")
