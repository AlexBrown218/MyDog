"""生成幼崽参考身体（#3），导出关节表、质量表、尺寸和对比图。

用法（在 sim/ 目录下）：
    uv run python scripts/build_reference_body.py            # 导出表格和模型文件
    uv run python scripts/build_reference_body.py --render   # 另外渲染对比图（需要能离屏渲染）

输出：
    docs/results/issue-3-reference-body/joints.csv       关节表
    docs/results/issue-3-reference-body/masses.csv       各 body 质量及构成
    docs/results/issue-3-reference-body/dimensions.json  成年犬与幼崽的外形尺寸
    docs/results/issue-3-reference-body/compare.png      对比图（--render）
    sim/outputs/models/puppy_reference/puppy_reference.xml  可单独载入的模型文件（不提交）
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import mujoco
import numpy as np

from mydog_sim.puppy import body_dimensions, build_puppy, joint_table, mass_table, motor_masses

SIM_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = SIM_DIR.parent / "docs" / "results" / "issue-3-reference-body"
MODEL_DIR = SIM_DIR / "outputs" / "models" / "puppy_reference"


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def export_model(build) -> Path:
    """写出可单独载入的 XML，并复制 dm_control 的网格资源。"""
    import dm_control.suite

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    src = Path(dm_control.suite.__file__).parent / "dog_assets"
    shutil.copytree(src, MODEL_DIR / "dog_assets", dirs_exist_ok=True)
    path = MODEL_DIR / "puppy_reference.xml"
    path.write_text(build.spec.to_xml(), encoding="utf-8")
    # 确认能单独载入，且和直接构建的模型一致（XML 里的数字有舍入，按舍入精度比较）
    m, ref = mujoco.MjModel.from_xml_path(str(path)), build.model
    checks = {
        "total mass": abs(mujoco.mj_getTotalmass(m) - mujoco.mj_getTotalmass(ref)) < 1e-4,
        "geom pos": np.abs(m.geom_pos - ref.geom_pos).max() < 1e-5,
        "geom rbound": np.abs(m.geom_rbound - ref.geom_rbound).max() < 1e-5,
        "skin vert": np.abs(m.skin_vert - ref.skin_vert).max() < 1e-5,
    }
    if not all(checks.values()):
        raise RuntimeError(f"exported model differs from the built model: {checks}")
    return path


FOVY_DEG = 10.0  # 长焦：近似正交投影，透视变形很小


def render_side(m: mujoco.MjModel, lookat_z: float, extent_m: float, width: int, height: int) -> np.ndarray:
    """侧视图：extent_m 是画面中心所在竖直平面上的可见高度（米）。"""
    m.vis.global_.fovy = FOVY_DEG
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [-0.12 * extent_m, 0.0, lookat_z]
    cam.azimuth, cam.elevation = 90.0, 0.0
    cam.distance = extent_m / (2 * np.tan(np.radians(FOVY_DEG / 2)))
    with mujoco.Renderer(m, height, width) as r:
        r.update_scene(d, camera=cam)
        return r.render()


def render_compare(adult: mujoco.MjModel, puppy: mujoco.MjModel, scale: float, dims: dict, out: Path) -> None:
    from PIL import Image, ImageDraw

    w, h = 640, 480
    extent = 0.95  # 成年犬画面的竖直范围（米）
    panels = [
        (render_side(adult, extent / 2 - 0.02, extent, w, h), extent,
         f"adult dm_control dog, withers {dims['adult']['withers_height'] * 100:.1f} cm"),
        (render_side(puppy, extent / 2 - 0.02, extent, w, h), extent,
         f"puppy, same scale, withers {dims['puppy']['withers_height'] * 100:.1f} cm"),
        (render_side(puppy, (extent / 2 - 0.02) * scale, extent * scale, w, h), extent * scale,
         "puppy enlarged to adult withers height (proportions)"),
    ]
    canvas = Image.new("RGB", (w * len(panels), h), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (img, ext, label) in enumerate(panels):
        canvas.paste(Image.fromarray(img), (i * w, 0))
        lookat_z = ext / 2 - 0.02 * ext / extent
        who = "adult" if i == 0 else "puppy"
        z = dims[who]["withers_height"]
        y = int(h / 2 - (z - lookat_z) / ext * h)
        draw.line([(i * w, y), ((i + 1) * w - 1, y)], fill=(220, 40, 40), width=1)
        draw.rectangle([(i * w + 6, 6), (i * w + 8 + 7 * len(label), 24)], fill="white")
        draw.text((i * w + 8, 8), label, fill="black")
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--render", action="store_true", help="渲染对比图")
    args = ap.parse_args()

    b = build_puppy()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dims = {"adult": body_dimensions(b.adult), "puppy": body_dimensions(b.model)}
    big, small = motor_masses(b.config)
    summary = {
        "scale": b.scale,
        "head_scale": b.head_scale,
        "big_motor_kg": big,
        "small_motor_kg": small,
        **dims,
    }
    (RESULTS_DIR / "dimensions.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_csv(RESULTS_DIR / "joints.csv", joint_table(b.model))
    write_csv(RESULTS_DIR / "masses.csv", mass_table(b))
    path = export_model(b)

    print(f"scale {b.scale:.4f}, head scale {b.head_scale}")
    for k in dims["adult"]:
        print(f"{k:24s} adult {dims['adult'][k]:8.4f}  puppy {dims['puppy'][k]:8.4f}")
    print(f"wrote {RESULTS_DIR} and {path}")

    if args.render:
        out = RESULTS_DIR / "compare.png"
        render_compare(b.adult, b.model, b.scale, dims, out)
        print(f"rendered {out}")


if __name__ == "__main__":
    main()
