"""下载 AI4Animation 犬类动捕数据（#4）。

来源：Zhang, Starke, Komura, Saito. Mode-Adaptive Neural Networks for Quadruped Motion Control. SIGGRAPH 2018.
      https://github.com/sebastianstarke/AI4Animation/tree/master/AI4Animation/SIGGRAPH_2018
许可：CC BY-NC 4.0（https://creativecommons.org/licenses/by-nc/4.0/）。
      只能用于研究阶段，不能商用，也不能转发——数据不进仓库，由此重定向出的动作同样只用于研究。

下载到 sim/data/ai4animation/（已在 .gitignore 里），核对 SHA-256 后解压到同目录下的 MotionCapture/。
解压时拒绝任何会写到目标目录之外的路径。

用法（在 sim/ 目录下）：
    uv run python scripts/download_ai4animation.py
"""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
import zipfile
from pathlib import Path

URL = "https://starke-consult.de/AI4Animation/SIGGRAPH_2018/MotionCapture.zip"
SIZE = 33_422_409
SHA256 = "0ecd909b673cfca5e20c3f568376dcf27d7da3bd153957c2b034d95af366132a"  # 2026-12-15 下载时计算
DEST = Path(__file__).resolve().parents[1] / "data" / "ai4animation"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_extract(zf: zipfile.ZipFile, out: Path) -> int:
    out = out.resolve()
    n = 0
    for info in zf.infolist():
        target = (out / info.filename).resolve()
        if out not in target.parents and target != out:
            raise RuntimeError(f"refusing to extract outside {out}: {info.filename}")
        zf.extract(info, out)
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", type=Path, default=DEST)
    args = ap.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    zpath = args.dest / "MotionCapture.zip"

    if not zpath.exists():
        print(f"downloading {URL} ({SIZE / 1e6:.1f} MB) -> {zpath}")
        urllib.request.urlretrieve(URL, zpath)
    size = zpath.stat().st_size
    digest = sha256(zpath)
    print(f"size {size} bytes, sha256 {digest}")
    if size != SIZE:
        raise RuntimeError(f"unexpected size {size}, expected {SIZE}")
    if SHA256 is not None and digest != SHA256:
        raise RuntimeError(f"sha256 mismatch: {digest} != {SHA256}")

    out = args.dest / "MotionCapture"
    if not out.exists():
        out.mkdir()
        with zipfile.ZipFile(zpath) as zf:
            print(f"extracted {safe_extract(zf, out)} entries -> {out}")
    else:
        print(f"already extracted: {out}")


if __name__ == "__main__":
    main()
