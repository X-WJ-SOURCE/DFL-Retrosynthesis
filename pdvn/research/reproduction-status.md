# PDVN 独立复现：实测进展与未通过关口

核查日期：2026-12-05。PDVN 是独立论文复现工作线，不是 DFL 的反馈训练结果，也不是本仓库 Retro* 190 目标实验的续跑。下述“最新”仅指此次核查可读到的最后记录，不代表进程仍在运行。

## 论文与冻结来源

- 论文：[Retrosynthetic Planning with Dual Value Networks, ICML 2023](https://proceedings.mlr.press/v202/liu23as.html)；[官方 PDF](https://proceedings.mlr.press/v202/liu23as/liu23as.pdf)。这里发布的是该论文的最新本地复现进展，不称其为最新发表论文。
- 上游：[DiXue98/PDVN](https://github.com/DiXue98/PDVN)，冻结 commit [`5cdb5ff4ace9908850a7ccc668734596ea4c42d3`](https://github.com/DiXue98/PDVN/tree/5cdb5ff4ace9908850a7ccc668734596ea4c42d3)。未发现仓库整体许可证；局部 rdchiral MIT 不覆盖整个项目。
- 本页与[脱敏观测审计](../receipts/research-observation-20261205.json)是自写摘要；原始来源文件仅以逻辑角色及 SHA-256 指纹记录，未上传官方源码、数据集、库存、模型权重或大日志。

## 已做什么与可得结论

| 阶段 | 已观测证据 | 结论与局限 |
| --- | --- | --- |
| 数据/环境准入 | 九项资产本地取得，结构及规范目标校验通过；CPU Python 3.9.7 / torch 1.12.1 / RDKit 2021.09.4 | 工程准入，不是性能复现；采用 CPU serial，另有 GNU_STACK 兼容处理与 MKL 2024.0 固定 |
| 小样本 smoke | 前 8 个训练目标、三网络更新、独立进程严格重载；5 目标、每目标最多 20 次单步调用，SL 与 PDVN 均 1/5，各实际调用 87 次 | 工程验收 PASS；小样本不能证明提升，也不能替代正式训练与测试 |
| 正式训练尝试 | 最新 progress：6272 rollout，观测时间 **2026-12-03 17:10:54 +08:00**；timer 记录 1024、2048、3072、4096、5120 五批 rollout/优化耗时，plan 日志交叉支持已进入后续采样 | 不是全量训练完成。旧 execution-status 仅到 3792，且其 RUNNING 是历史状态，已被更晚 progress 超越 |
| 当前存活性核查 | **2026-12-05 11:05:32 +08:00**，WSL 中原启动 PID 33228 不存在；随后进程清单未见匹配训练入口。正式 runs 无完成/失败收据、无正式 checkpoint；仅 smoke 有三网络 checkpoint | 当前不能标为 RUNNING；记为 **未完成、未观测运行，终止原因未知**。锁文件或历史状态字段不构成存活证据 |
| 正式 SL baseline | targets 仅 76 条，其中 62 条报告 success；继续到 target_id=76 时出现 `Successful route is not stock-closed`，failure 收据为 FAILED | **FAILED / NOT ACCEPTED AS COMPLETE BASELINE**。62 是已记录成功，不是完整 190 目标指标，也不是全部路线已验收 |
| 路线缺陷核查 | 自有低内存合成例证实重复分子被 `self.mols.index(mol)` 定位到首个出现位置，可错连/覆盖节点 | 是已复现的一般缺陷；未做 target76 定点回放，**不能宣称已确认该失败根因**。该序列化问题也不直接证明在线训练无效 |

## 协议边界与下一步

正式配置计划为 299202 个目标 × 3 遍（897606 次目标访问）、batch 1024、minibatch 128，每批每个网络优化 8 epochs；正式入口 `use_value_fn=false`，与 smoke 的启用配置不同。累计训练采样成功数不是 held-out 测试成功率。官方保存间隔为 25000 个目标；未见正式 checkpoint，不能用 smoke 重载替代正式权重验证。CPU 串行与环境兼容调整均需随结果披露。

下一步先确认中断原因与可恢复性，冻结真实单步调用计数及严格 checkpoint 身份/装载检查，再完成训练与固定预算评估；baseline 需做 occurrence-aware 路线审计和 target76 定点复核后才能验收。官方入口未提供完整 optimizer/RNG 恢复，不能把部分训练无条件称作可无损续训。本次只核对并发布已有材料，不重启或干预进程、不加载模型。

**总状态：PARTIAL / 正式训练与论文指标复现未完成。** 不主张 PDVN 或 DFL 完整复现、性能提升、湿实验成功或与独立 Retro* 记录可直接横比。
