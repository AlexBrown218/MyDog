# 结果报告

每个 issue 完成时写一份结果报告，仿真任务和台架试验都放在这里。

- 文件名：`issue-<编号>-<简短英文描述>.md`，与分支名一致，例如 `issue-3-reference-body.md`。
- 模板：[../templates/result.md](../templates/result.md)。
- 配图放在与报告同名的文件夹里，例如 `issue-3-reference-body/compare.png`。视频和大文件放 GitHub Release 或外部存储，这里只放链接。

## 索引

| Issue | 报告 | 一句话结论 |
| --- | --- | --- |
| #2 | [issue-2-sim-env.md](issue-2-sim-env.md) | WSL2 + MJX 环境可用；用 warp 后端，4,096–8,192 个并行环境，每秒约 19–27 万步 |
| #3 | [issue-3-reference-body.md](issue-3-reference-body.md) | 幼崽参考身体按 6 张真实照片量出的比例和站姿改造：肩高 30 cm、7.5 kg、体长 39 cm；腿比 dm_control 短 20%、头大 25–30%、后腿收在身体下方 |
| #4 | [issue-4-mocap-retarget.md](issue-4-mocap-retarget.md) | AI4Animation 成年犬动捕（CC BY-NC，仅研究）的慢走、小跑、坐、趴、起身都重定向到了幼崽参考身体：关键点误差为肩高的 2.6–5.7%，不穿地；小跑数据只有 29 s；时间尺度待定（A18） |
