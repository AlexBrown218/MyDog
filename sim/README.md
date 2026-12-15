# sim

仿真与训练：参考身体、动捕重定向、运动学前沿、执行器需求、步态训练、三脑行为模拟。

## 运行环境

| 用途 | 环境 | JAX 后端 |
| --- | --- | --- |
| 正式运行（训练、基准、GPU 仿真） | Windows 上的 WSL2 Ubuntu 24.04 + NVIDIA GPU | CUDA 13 |
| 快速检查代码能否跑通 | Windows 本机 | 仅 CPU |

依赖由 uv 管理，`pyproject.toml` 和 `uv.lock` 都提交。`uv.lock` 同时锁定了 Linux（含 CUDA 13 插件和 warp）和 Windows（CPU）两套依赖。

pyproject 里设置了 `python-preference = "only-managed"`，uv 只用它自己下载的 Python。原因是 Anaconda 自带的 Python 加载 mujoco 的 DLL 会失败（WinError 1114）。

## 首次搭建 WSL2 环境

### 1. 安装 WSL2 和 Ubuntu（Windows，需要管理员权限）

在**以管理员身份运行**的 PowerShell 里：

```powershell
wsl --install -d Ubuntu-24.04
```

装完重启电脑。重启后打开 Ubuntu，按提示创建 Linux 用户名和密码。

### 2. 确认 GPU 可用（Ubuntu 里）

```bash
nvidia-smi
```

能看到 RTX 4070 Ti 就说明 GPU 直通正常。**不要在 WSL 里安装 NVIDIA 驱动**：WSL 直接使用 Windows 的驱动。CUDA 运行库由 pip 包提供，也不用单独装 CUDA Toolkit。

### 3. 安装 uv，并把虚拟环境放在 WSL 自己的文件系统里（Ubuntu 里）

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
echo 'export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/mydog-sim"' >> ~/.bashrc
source ~/.bashrc
```

`UV_PROJECT_ENVIRONMENT` 很重要。代码在 Windows 盘上，WSL 里的路径是 `/mnt/e/...`；如果不设置，Linux 的虚拟环境会和 Windows 的 `sim/.venv` 抢同一个目录。放在 WSL 的家目录下，安装和导入也快得多。

### 4. 安装依赖并自检（Ubuntu 里）

```bash
cd /mnt/e/小金毛计划/issue-<编号>-<描述>/MyDog/sim
uv sync
uv run pytest
uv run python scripts/check_env.py                                 # jax 后端，只与地面碰撞
uv run python scripts/check_env.py --impl warp --collision full    # warp 后端，原版碰撞
```

最后一行输出 `OK` 就说明环境可用。

## Windows 本机快速检查

```powershell
cd E:\小金毛计划\issue-<编号>-<描述>\MyDog\sim
uv sync
uv run pytest
uv run python scripts/check_env.py
```

Windows 上 JAX 只有 CPU 版，MJX 很慢，只适合确认代码能跑通，不要用来看性能。

## 并行基准

```bash
uv run python scripts/bench_parallel.py --impl jax  --collision floor
uv run python scripts/bench_parallel.py --impl warp --collision floor
uv run python scripts/bench_parallel.py --impl warp --collision full
```

脚本逐个测试并行数（默认 1 到 32768），每个并行数在独立子进程里跑，遇到显存不足就停。结果写到 `outputs/bench/`，并在终端打印 Markdown 表。参数说明见 `--help`。

RTX 4070 Ti 上的结果和结论见 [docs/results/issue-2-sim-env.md](../docs/results/issue-2-sim-env.md)。简单说：用 warp 后端，4,096–8,192 个并行环境。

warp 后端要预先给每个环境分配接触和约束的空间（`--nacon-per-world`、`--njmax`）。默认值按（身体, 碰撞模式）分别设定，是 `contact_stats.py` 实测最大值的约两倍，见 `bench_parallel.py` 里的 `WARP_LIMITS`。改了身体模型后要重新统计。幼崽参考身体的基准见 [docs/results/issue-3-reference-body.md](../docs/results/issue-3-reference-body.md)。

## 身体模型

| 名字 | 内容 | 载入方式 |
| --- | --- | --- |
| `dog` | dm_control 成年犬原版：肩高 55.6 cm、10.24 kg | `mydog_sim.dog.load_dm_control_dog()` |
| `puppy` | 三个月金毛幼崽参考身体（#3）：按照片比例改造，肩高 30 cm、7.5 kg | `mydog_sim.puppy.load_puppy_reference()` |

`check_env.py`、`bench_parallel.py`、`contact_stats.py` 都有 `--body dog|puppy` 参数，默认 `dog`，这样 #2 报告里的命令照样能复现。

幼崽参考身体由 `configs/puppy_body.toml` 和 `src/mydog_sim/puppy.py` 生成，配置是唯一的数据来源。它是按真实幼犬照片量出的比例和站姿，把 dm_control 犬分部位改造得到的。生成流程：

```bash
uv run python scripts/photo_targets.py                   # 从照片测量表算出 13 周的目标比例（抄进配置 [photo_targets]）
uv run python scripts/fit_puppy_shape.py                 # 拟合形状系数，写回配置 [shape]
uv run python scripts/build_reference_body.py --render   # 生成模型，导出表格和渲染图
uv run python scripts/silhouette.py --body puppy         # 侧面剪影（肩高 200 像素），用来叠到照片上检查比例和站姿
```

照片测量表在 `docs/results/issue-3-reference-body/photo_measurements.csv`。最后一步会重新导出同目录下的关节表、质量表、尺寸和渲染图，并把可以单独载入的 XML 和贴图写到 `outputs/models/puppy_reference/`（不提交）。做法和结果见 [docs/results/issue-3-reference-body.md](../docs/results/issue-3-reference-body.md)。

## 动捕重定向

AI4Animation 犬类动捕（CC BY-NC 4.0，只能用于研究阶段，重定向结果也一样）重定向到身体模型上（#4）：

```bash
uv run python scripts/download_ai4animation.py   # 下载并校验 SHA-256，解压到 data/ai4animation/（不提交）
uv run python scripts/retarget_identity.py       # 恒等测试：管线本身不引入误差
uv run python scripts/retarget_mocap.py          # 每类动作选一段，重定向到 puppy 和 dog，统计误差，画分帧图
```

- 代码：`src/mydog_sim/bvh.py`（BVH 解析和正向运动学）、`mocap_segments.py`（动作分类）、`retarget.py`（旋转迁移、着地锁定、逆运动学）。
- 输出：`outputs/retarget/<body>/<类别>.npz`（不提交）。
- 统计和分帧图：`docs/results/issue-4-mocap-retarget/`。

做法和结果见 [docs/results/issue-4-mocap-retarget.md](../docs/results/issue-4-mocap-retarget.md)。

## 碰撞模式

dm_control 犬模型原版有约 5,500 对候选碰撞，大部分是身体部件之间的自碰撞，还有给叼球任务准备的牙齿碰撞体。两种身体模型的载入函数都有 `collision=...` 参数，提供两种模式：

| 模式 | 内容 | 可用的后端 |
| --- | --- | --- |
| `full` | 原版碰撞，含自碰撞 | MuJoCo C 版、MJX warp（MJX jax 不支持其中的椭球—长方体组合） |
| `floor` | 只保留身体与地面的碰撞，去掉牙齿 | 全部 |

`floor` 模式是步态训练的常用简化。它是否足够，登记为假设 A15，由 #18 验证。

## 目录结构

```
sim/
├── pyproject.toml
├── uv.lock
├── src/mydog_sim/   可复用的代码
├── scripts/         入口脚本：环境自检、基准测试、生成报告
├── configs/         参数配置；未验证的数字在这里集中管理并标注假设编号
├── tests/
├── data/            下载的数据集（不提交，只提交下载脚本和校验和）
└── outputs/         运行输出、检查点、视频（不提交）
```

## 约定

- 每个实验脚本都能用一条命令复现，结果报告里写明命令和配置。
- 未经验证的物理参数（质量、扭矩、效率……）不写死在代码里，放在 `configs/`，并注明对应的假设编号（见 `docs/assumptions.md`）。
- AI4Animation 动捕数据是 CC BY-NC 4.0，只能用于研究阶段。
