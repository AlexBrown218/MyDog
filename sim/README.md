# sim

仿真与训练：参考身体、动捕重定向、运动学前沿、执行器需求、步态训练、三脑行为模拟。

## 运行环境

- 在 Windows 主机的 WSL2 Ubuntu 中运行（JAX 的 GPU 版本需要 Linux）。
- 用 uv 管理 Python 依赖，`pyproject.toml` 和 `uv.lock` 都要提交。
- 具体搭建步骤和基准测试由 #2 完成，届时补充到本文件。

## 计划中的结构

```
sim/
├── pyproject.toml
├── uv.lock
├── src/mydog_sim/   可复用的代码（模型、重定向、动力学、执行器模型……）
├── scripts/         一次性实验和生成报告的入口脚本
├── configs/         参数配置；未验证的数字在这里集中管理并标注假设编号
├── tests/
├── data/            下载的数据集（不提交，只提交下载脚本和校验和）
└── outputs/         运行输出、检查点、视频（不提交）
```

## 约定

- 每个实验脚本都能单条命令复现，结果报告里写明命令和配置。
- 未经验证的物理参数（质量、扭矩、效率……）不写死在代码里，放在 `configs/`，并注明对应的假设编号（见 `docs/assumptions.md`）。
- AI4Animation 动捕数据是 CC BY-NC 4.0，只能用于研究阶段。
