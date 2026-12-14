# docs

这里存放项目的结论：哪些数字还是假设、做了哪些决定、每个任务得出了什么结果。

| 位置 | 内容 | 命名 |
| --- | --- | --- |
| [assumptions.md](assumptions.md) | 待验证假设和关键数字的当前状态 | 单个文件，按编号追加 |
| [decisions/](decisions/README.md) | 决策记录：选了什么、为什么、放弃了什么 | `NNNN-简短英文标题.md` |
| [results/](results/README.md) | 每个 issue 的结果报告 | `issue-<编号>-<简短英文描述>.md` |
| [templates/](templates/) | 上面几类文档和台架试验计划的模板 | — |

## 结果回写规则

一个 issue 完成时，在同一个 PR 里做三件事：

1. **写结果报告**：复制 [templates/result.md](templates/result.md) 到 `results/issue-<编号>-<描述>.md`，写清楚问题、方法、关键数字、结论和局限。
2. **更新假设表**：在 [assumptions.md](assumptions.md) 里把相关条目的状态改为"已验证""已推翻"或"已修改"，填上结论并链接到结果报告。新冒出来的假设也登记进去。
3. **记录决定**（如果这个结果导致了一个决定）：复制 [templates/decision.md](templates/decision.md) 到 `decisions/`，编号顺延。

已经写下的结论如果被新结果推翻，不要直接改掉旧文字：在旧报告或决策记录顶部注明"已被 XXX 取代"，并链接到新文档。

## 大文件

视频、渲染图集、原始数据集不进仓库。放到 GitHub Release 或外部存储，在报告里放链接，并写明生成它的脚本和参数。单张对比图（PNG，几百 KB 以内）可以放在 `results/` 下与报告同名的文件夹里。
