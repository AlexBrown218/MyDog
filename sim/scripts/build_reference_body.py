"""生成幼崽参考身体（#3），导出关节表、质量表、尺寸和渲染图。

形状系数先用 scripts/fit_puppy_shape.py 拟合照片比例并写进配置，再运行本脚本。

用法（在 sim/ 目录下）：
    uv run python scripts/build_reference_body.py            # 导出表格和模型文件
    uv run python scripts/build_reference_body.py --render   # 另外渲染图片（需要能离屏渲染）

输出：
    docs/results/issue-3-reference-body/joints.csv       关节表
    docs/results/issue-3-reference-body/masses.csv       各 body 质量及构成
    docs/results/issue-3-reference-body/dimensions.json  成年犬、幼崽和照片目标的比例
    docs/results/issue-3-reference-body/compare.png      侧面对比：成年犬 / 同比例幼崽 / 放大到同肩高的幼崽（--render）
    docs/results/issue-3-reference-body/views.png        幼崽三个角度：侧面、正面、斜前方（--render）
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

from mydog_sim.puppy import REPORT_METRICS, body_dimensions, build_puppy, joint_table, mass_table, motor_masses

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

    from PIL import Image

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    src = Path(dm_control.suite.__file__).parent / "dog_assets"
    shutil.copytree(src, MODEL_DIR / "dog_assets", dirs_exist_ok=True)
    # XML 不能内联贴图数据：把生成的贴图（金色毛皮、耳朵毛发）存成 PNG，XML 里按文件引用
    spec = build.spec.copy()
    extra = {}
    for tex in spec.textures:
        if not len(tex.data):
            continue
        w, h, c = tex.width, tex.height, tex.nchannel
        fname = f"puppy_{tex.name}.png"
        png = MODEL_DIR / "dog_assets" / fname
        Image.fromarray(np.frombuffer(bytes(tex.data), np.uint8).reshape(h, w, c)).save(png)
        tex.data = b""
        tex.width = tex.height = 0
        tex.file = fname
        extra[fname] = png.read_bytes()
    spec.assets = {**spec.assets, **extra}  # to_xml 会先编译校验
    path = MODEL_DIR / "puppy_reference.xml"
    path.write_text(spec.to_xml(), encoding="utf-8")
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


def render(m: mujoco.MjModel, lookat, azimuth: float, elevation: float, extent_m: float,
           width: int = 640, height: int = 480, fovy: float = 10.0) -> np.ndarray:
    """extent_m 是画面中心所在平面上的可见高度（米）。fovy 小时近似正交投影。"""
    m.vis.global_.fovy = fovy
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.azimuth, cam.elevation = azimuth, elevation
    cam.distance = extent_m / (2 * np.tan(np.radians(fovy / 2)))
    with mujoco.Renderer(m, height, width) as r:
        r.update_scene(d, camera=cam)
        return r.render()


def label(img: np.ndarray, text: str):
    from PIL import Image, ImageDraw

    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    dr.rectangle([(6, 6), (10 + 7 * len(text), 24)], fill="white")
    dr.text((8, 8), text, fill="black")
    return im


def render_compare(adult, puppy, scale: float, h_adult: float, out: Path) -> None:
    from PIL import Image, ImageDraw

    w, h, ext = 640, 480, 0.95
    z0 = ext / 2 - 0.02
    panels = [
        (render(adult, [-0.12 * ext, 0, z0], 90, 0, ext, w, h), ext, z0, h_adult, f"adult dm_control dog, withers {h_adult * 100:.1f} cm"),
        (render(puppy, [-0.12 * ext, 0, z0], 90, 0, ext, w, h), ext, z0, 0.30, "puppy, same scale, withers 30.0 cm"),
        (render(puppy, [-0.12 * ext * scale, 0, z0 * scale], 90, 0, ext * scale, w, h), ext * scale, z0 * scale, 0.30,
         "puppy enlarged to adult withers height (proportions)"),
    ]
    canvas = Image.new("RGB", (w * len(panels), h), "white")
    dr = ImageDraw.Draw(canvas)
    for i, (img, e, lz, wh, text) in enumerate(panels):
        canvas.paste(label(img, text), (i * w, 0))
        y = int(h / 2 - (wh - lz) / e * h)
        dr.line([(i * w, y), ((i + 1) * w - 1, y)], fill=(220, 40, 40), width=1)
    canvas.save(out)


def render_views(puppy, out: Path) -> None:
    from PIL import Image

    w, h = 640, 480
    views = [
        (render(puppy, [-0.02, 0, 0.20], 90, -5, 0.50, w, h, fovy=25), "side"),
        (render(puppy, [0.0, 0, 0.23], 180, -8, 0.48, w, h, fovy=25), "front"),
        (render(puppy, [0.08, 0, 0.24], 140, -22, 0.30, w, h, fovy=25), "three-quarter, head"),
    ]
    canvas = Image.new("RGB", (w * len(views), h), "white")
    for i, (img, text) in enumerate(views):
        canvas.paste(label(img, text), (i * w, 0))
    canvas.save(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--render", action="store_true", help="渲染对比图和多角度图")
    args = ap.parse_args()

    b = build_puppy()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dims = {"adult": body_dimensions(b.adult, b.base), "puppy": body_dimensions(b.model, b.base)}
    big, small = motor_masses(b.config)
    summary = {
        "scale": b.scale,
        "shape": b.params,
        "photo_targets": b.config["photo_targets"],
        "big_motor_kg": big,
        "small_motor_kg": small,
        **dims,
    }
    (RESULTS_DIR / "dimensions.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_csv(RESULTS_DIR / "joints.csv", joint_table(b.model))
    write_csv(RESULTS_DIR / "masses.csv", mass_table(b))
    path = export_model(b)

    print(f"overall scale {b.scale:.4f}")
    print(f"{'':22s} {'adult':>8s} {'puppy':>8s} {'target':>8s}")
    print(f"{'withers_height (m)':22s} {dims['adult']['withers_height_m']:8.3f} {dims['puppy']['withers_height_m']:8.3f}")
    for k in REPORT_METRICS:
        t = b.config["photo_targets"].get(k)
        print(f"{k:22s} {dims['adult'][k + '_ratio']:8.3f} {dims['puppy'][k + '_ratio']:8.3f} {'' if t is None else f'{t:8.3f}'}")
    print(f"{'total mass (kg)':22s} {dims['adult']['total_mass_kg']:8.3f} {dims['puppy']['total_mass_kg']:8.3f}")
    print(f"wrote {RESULTS_DIR} and {path}")

    if args.render:
        h_adult, h_puppy = dims["adult"]["withers_height_m"], dims["puppy"]["withers_height_m"]
        render_compare(b.adult, b.model, h_puppy / h_adult, h_adult, RESULTS_DIR / "compare.png")  # 第三格按肩高之比放大
        render_views(b.model, RESULTS_DIR / "views.png")
        print(f"rendered {RESULTS_DIR / 'compare.png'} and views.png")


if __name__ == "__main__":
    main()
