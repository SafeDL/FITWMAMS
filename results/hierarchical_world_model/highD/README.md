# highD 交通世界模型结果

[方法与代码入口](../../../hierarchical_world_model/README.md)说明默认控制器、四域移交实验与各自的适用范围。汇总对比见[跨数据集结果](../dataset_comparison/)。

| 位置 | 内容 |
| --- | --- |
| [模型资产](model_assets/) | IDM 人群参数、MOBIL、纵向修正、换道模型、经验误差库和发布选择。重新标定所用的[响应样本与划分](../../../natural_dataset/highD/prepared/README.md#文件结构)单独存放。 |
| [参考轨迹要求](../../../hierarchical_world_model/README.md) | 原场景重跑缺少 Val 和 Test 的 Diffusion 输出。实录邻车坐标不能替代模型参考。 |
| [仿真后端与历史移交基线](bridge/README.md) | 标定、自然 Test、受控干预、耗时及诊断报告。 |
| `npc_response/conditional_behavior/` | 高速公路 NPC 情境分层的行为统计。 |
| [历史评价](evidence/) | [图件源表](evidence/figures/README.md)与[绘图输入和源码摘要](evidence/figures/input_hashes.json)、情境交互、冻结回归与初始独立评价。 |
| [受控分叉](branches/response.csv) · [响应统计](response/responses.csv) | 同前缀干预、参考保持与响应时机。 |
| [配对可行性](paired_feasibility/validation.csv) · [历史移交对照](paired_handover/validation.csv) | 固定误差库下的配对与消融结果。 |
| [定向共形移交](conformal_handover/coverage.csv) | 自车预测器、校准分位数、净距覆盖与触发记录。 |
| [风格接管](style_takeover/benchmark_a_test.csv) · [接管连续性](style_takeover/benchmark_b_seams.csv) | 强制接管后的轨迹误差与自然首次接管的动作变化。 |
| [定向共形与两跳移交](handover_deepening/) | [收敛与覆盖率](handover_deepening/convergence/coverage.csv) · [四域闭环结果](../dataset_comparison/handover_deepening/integrated/benchmark_b.csv) |

[历史图件源表](evidence/figures/README.md) · [情境交互](evidence/interaction/README.md) · [冻结回归](evidence/regression/README.md) · [初始独立评价](evidence/reference/README.md) · [后端审计](bridge/README.md)

历史机动承接回归与真实条件行为评分使用 `ObservedManeuverTakeover` 和 `ObservedManeuverAutonomous`。ADS 的 `FrozenWorldFactory` 加载发布的 `TakeoverController`。两者共享参考保持、移交和动力学机制，换道率与行为评分须按实际执行的策略分别报告。[真实条件行为与时序](evidence/interaction/behavior_validation/README.md)

主要评价约 6 s 窗内的参考保持、情境移交和可执行响应。长期自主层只用于辅助诊断。

## 冻结基线与诊断证据

| 问题 | 原始报告与范围 |
| --- | --- |
| 经验轨迹是否充分利用数据 | [误差库标定](bridge/calibration.json)：42 段 Train 原录像、26,687,683 个物理历史—未来窗口；跟踪误差覆盖 72,771 个 Train 片段。 |
| NPC 输入修正是否拟合完成 | [纵向标定](bridge/npc_calibration.json)：4,837,720 个 Train 状态拟合、919,154 个 Val 状态选择；IDM 人群及 MOBIL 主体冻结。 |
| 门限如何确定 | [自然数据选择](bridge/selection.json)：完整 Train／Val；后续跟驰候选收紧沿用原门限，不按 ADS 事故数调节。 |
| 自然回放是否基本保持 | [Test 报告](bridge/test_report.json)和[接管记录](bridge/test_admissions.json)：代表全部 10,151 个场景，三组随机实现均有 7 个场景接管。当前结果由全量运行及后续 98 场景回归合成，其余 10,053 场景因候选只减少而复用。 |
| 外部控制改变时是否响应 | [干预报告](bridge/interventions.json)、[选样协议](bridge/intervention_cases.json)：51 个预选案例、204 个回合；脚本改变主车实际控制，桥接看不到未来脚本。 |
| 参考移交能否重放 | [定向移交对照](bridge/reference_handover_audit/summary.json)的 `replay` 字段记录 50 次同环境重放，轨迹数组逐位一致。范围限于这些机制案例。 |
| 是否可实时执行 | [CPU 耗时](bridge/latency.json)：七车世界步 P99 8.59 ms，8,493 步无 40 ms 超时，不含 ADS 计算。 |
| 跟踪器为何这样选择 | [跟踪标定与事实重建](bridge/tracking.json)，保留完整候选比较。 |

自然 NPC ADE 是执行位置与同物理时刻日志位置的平均欧氏距离，不含主车；无 NPC 的场景不按零误差加入均值。接管后的运动可以合理偏离日志，干预和生成场景的偏差不当作事实真值误差。接管理由、NPC 响应与 ADS 失效分别评价，事故不是桥接优化目标。

[诊断记录](bridge/diagnostics.json)合并保留原 12 条事故的配对记录、既有生成场景行为复核、历史未通过的 95% 时机门槛及跟驰规则修订依据。这里是开发证据，不能当作最新版本的完整生成场景 ADS 矩阵。自然 Test 已参与诊断，也不称为全新盲测。

## 文件与复现

本地 `bridge/natural_records.json.gz` 按回合保存自然评测记录，`bridge/intervention_traces.npz` 含 204 个回合的逐帧干预轨迹。[来源记录](bridge/provenance.json)保存历史协议、源码哈希和场景复用依据。[桥接验证结果](bridge/verification.json)记录当次校验范围。

早期实验保留[移交记录](bridge/reference_handover_audit/records.json)、[受控交互配对结果](evidence/interaction/controlled/paired_event_metrics.csv)、[行为验证队列](evidence/interaction/behavior_validation/cohort.csv)和[换道与干预逐例统计](evidence/reference/README.md)。旧协议中的文件摘要用于识别原批次。逐帧轨迹、行为验证场景副本和两组早期配对验证的逐步决策日志已清理，复查这些细节需要恢复原输入并重跑。

[开发证据](evidence/regression/development_evidence.json)保留候选训练记录。原机动识别的完整复核依赖外部轨迹和本地已清理的输入清单。长期自主层的[录像汇总](evidence/reference/long_summary.json)与[分布统计](evidence/reference/long_distribution_summary.csv)仅作辅助诊断。
