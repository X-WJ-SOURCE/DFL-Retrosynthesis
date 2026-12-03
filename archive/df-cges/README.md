# DF-CGES 历史归档（非 DFL 验证）

2026-12-03 仅将根目录旧稿件、对应清单与历史进展说明归档至此。当前仓库名为 **DFL-Retrosynthesis**，主线见[根入口](../../README.md)和[DFL 公开状态](../../dfl/research/current-status.md)。旧文件中的“当前”“下一步”或许可仅代表历史时点。

- 稿件：[Markdown](DF_CGES_initial_manuscript.md)、[HTML](DF_CGES_initial_manuscript.html)、[PDF](DF_CGES_initial_manuscript.pdf)。仅更新 Markdown/HTML 的相对导航，不修改历史结果；PDF 逐字保留，是缺少后来表 1 来源与局限警告的旧导出。
- [原始产物清单](DF_CGES_artifact_manifest.json)：保留原始路径及哈希作为历史身份，新增 relocation 段标明当前位置与归档文件哈希。原 paper/、README/index 记录不是当前文件完整性声明。
- [表 1 的 35/35 项来源](DF_CGES_table1_provenance.json)：JSON 中路径以**仓库根目录**为基准，内容与哈希不变。
- [2026-11-28 历史进展](项目最新进展汇总-20261125.md)：沿用原文件名，不覆盖当前主线；其中 DMS 后续收据缺口未由本次文档同步补齐。

## 原位证据与代码

为避免破坏执行路径，下列文件不移动：

- [240 格原始结果](../../results/raw/g1_simulator/testbed_a_confirmatory_phase_grid.json)
- [网格脚本](../../scripts/run_testbed_a_phase_grid.py)与[模拟器](../../src/df_cges/simulator.py)
- [协议](../../.scifn/protocols/EXP-001-df-cges-g1-simulator.yaml)与[历史收据](../../.scifn/receipts/REC-004-df-cges-testbed-a-confirmatory.yaml)

历史 gate 仍为 `G1 = CONDITIONAL_NO_GO`。策略和 oracle 共用 `budgeted_action_values`，首步 100% 一致不构成独立最优性验证；`0.008` 对应超额损失而非准确率/收益。greedy 选择不可负担动作即停的缺陷尚未修复重跑。240 格为合成模拟，不是化学实验，也不是当前 DFL 训练、评估或优势证据。本次不重跑模拟、不搬迁代码、不替换原始收据。
