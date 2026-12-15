"""渲染模型的侧面轮廓（黑白剪影），用于和照片叠图对比比例（#3）。

相机近似正交、正侧面、水平视线；画面里地面在最底下一行，肩高固定为 PX_PER_WITHERS 像素。
输出 PNG 的元数据里记录肩隆的 x 像素位置，方便和照片按"地面 + 肩高 + 肩隆"对齐。

用法（在 sim/ 目录下）：
    uv run python scripts/silhouette.py --body puppy --out outputs/silhouette_puppy.png
    uv run python scripts/silhouette.py --body dog   --out outputs/silhouette_dog.png
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

import mujoco
import numpy as np

from mydog_sim.bodies import BODIES, load_body
from mydog_sim.puppy import load_base, model_metrics

PX_PER_WITHERS = 200  # 肩高对应的像素


def silhouette(m: mujoco.MjModel, base) -> tuple[np.ndarray, dict]:
    mt = model_metrics(base, m)
    H = mt["abs"]["withers_height"]
    # 隐藏地面，只剩狗：放进默认不显示的分组 5（改世界里静态几何体的位置不生效）
    for g in range(m.ngeom):
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
            m.geom_group[g] = 5
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    V = m.skin_vert.reshape(-1, 3)
    x0, x1 = V[:, 0].min(), V[:, 0].max()
    top = max(V[:, 2].max(), d.geom_xpos[:, 2].max())
    px = PX_PER_WITHERS / H  # 每米像素
    pad = 10
    W = int((x1 - x0) * px) + 2 * pad
    Hpx = int(top * px) + pad
    fovy = 2.0
    m.vis.global_.fovy = fovy
    m.vis.map.zfar = 1000
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    ext = Hpx / px  # 画面竖直范围（米）
    cam.lookat[:] = [(x0 + x1) / 2, 0.0, ext / 2]
    cam.azimuth, cam.elevation = 90.0, 0.0
    cam.distance = ext / (2 * np.tan(np.radians(fovy / 2)))
    with mujoco.Renderer(m, Hpx, W) as r:
        r.enable_depth_rendering()
        r.update_scene(d, camera=cam)
        depth = r.render()
    mask = depth < cam.distance * 3  # 有东西的地方
    meta = {"px_per_withers": PX_PER_WITHERS, "width": W, "height": Hpx,
            "withers_x_px": None, "ground_y_px": Hpx - 1}
    # 用模型自己的肩隆位置（肩胛骨最高点的 x）
    meshes = {}
    for g in ("Scapula_L", "Scapula_R"):
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g)
        mid = m.geom_dataid[gid]
        a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        meshes[g] = d.geom_xpos[gid] + m.mesh_vert[a:a + n] @ d.geom_xmat[gid].reshape(3, 3).T
    wx = float(np.mean([v[np.argmax(v[:, 2]), 0] for v in meshes.values()]))
    meta["withers_x_px"] = int(round((wx - (x0 + x1) / 2) * px + W / 2))
    return mask, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", choices=BODIES, default="puppy")
    ap.add_argument("--out", default="outputs/silhouette_puppy.png")
    ap.add_argument("--print-b64", action="store_true", help="打印 PNG 的 base64（贴进浏览器叠图用）")
    args = ap.parse_args()
    from PIL import Image

    base = load_base()
    m = load_body(args.body, "full")
    mask, meta = silhouette(m, base)
    img = Image.fromarray(np.where(mask, 0, 255).astype(np.uint8)).convert("1")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, optimize=True)
    out.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
    print(json.dumps(meta))
    if args.print_b64:
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        print(base64.b64encode(buf.getvalue()).decode())


if __name__ == "__main__":
    main()
