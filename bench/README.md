# bench

台架小样试验：先用便宜的小样测出关键数字，再交给仿真和整机设计使用。

## 试验列表

| 目录 | 试验 | Issue |
| --- | --- | --- |
| `eye/` | 眼球 | #9 |
| `joint/` | 单关节绳轮驱动 | #10 |
| `breathing/` | 呼吸加体温躯干 | #11 |
| `lung/` | 蒸发"肺" | #12 |
| `charging/` | 隔毛无线充电 | #13 |
| `waterproof/` | 模块防水 | #14 |
| `skin/` | 外皮手感与泡棉厚度 | #15 |

目录在对应 issue 开工时创建。

## 每个试验目录的结构

```
bench/<name>/
├── plan.md        试验计划，从 docs/templates/bench-plan.md 复制
├── purchase.md    采购清单：型号、数量、单价、购买链接、到货日期
├── data/          原始数据（CSV 优先），每个文件注明日期和试验条件
└── analysis/      处理数据、画图的脚本（可选）
```

- 结论统一写在 `docs/results/issue-<编号>-<描述>.md`，并回写 `docs/assumptions.md`。
- 原始数据只增不改。测错了就重新测一份，在文件名或 `plan.md` 里说明作废原因。
- 照片和视频不进仓库，放外部存储，在 `plan.md` 或结果报告里放链接。
