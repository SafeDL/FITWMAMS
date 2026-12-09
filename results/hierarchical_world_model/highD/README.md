# 交通世界模型结果

当前结果保留五个一级目录。论文取数从 `evidence/` 进入；模型与参考缓存维持运行路径，无用开发归档已直接删除。方法定义见[方法与入口](../../../hierarchical_world_model/README.md)。

| 位置 | 内容 |
| --- | --- |
| `model_assets/` | 当前 IDM 人群、MOBIL／纵向修正、换道模型、经验误差库和发布选择；本目录的执行参数统一从这里读取。 |
| `diffusion_plans/` | 冻结 Diffusion 的 Train／Val／Test 计划缓存，保留物理场景身份及顺序。 |
| `bridge/` | 当前桥接的标定、自然 Test、干预、耗时及诊断报告。 |
| `npc_response/conditional_behavior/` | 高速公路 NPC 情境分层的行为统计。 |
| `evidence/` | 当前论文证据：`figures/` 图件索引与源表，`interaction/` 情境交互，`regression/` 冻结回归，`reference/` 初始独立评价。 |

主要入口为[图件证据与正文取图](evidence/figures/README.md)、[情境交互](evidence/interaction/README.md)、[冻结回归](evidence/regression/README.md)和[初始独立评价](evidence/reference/README.md)。`regression/` 内保留 `factual/`、`response/`、`road/`、`checks/` 及独立的 `maneuver_completion/` 评价修正；汇总 CSV／JSON 直接放在该目录，不再按开发阶段建文件夹。[后端审计](bridge/README.md)并入 `bridge/`，七个受控干预 GIF 与相应逐帧数组通过同一清单定位。[干预回放](../../../figures/hierarchical_world_model/highD/bridge/intervention_playbacks/) · [回放清单](bridge/intervention_playbacks/manifest.json)

写作与代码归属说明：历史机动承接回归与真实条件行为评分使用 `ObservedManeuverTakeover`／`ObservedManeuverAutonomous`，ADS 的 `FrozenWorldFactory` 加载发布的 `TakeoverController`。承接后的换道率与新增行为评分支撑对应评测变体，不能直接记为 ADS 所用发布策略的成绩；二者共享参考保持、交接与动力学机制，但不完全等同。[真实条件行为与时序](evidence/interaction/behavior_validation/README.md) · [机动评价修正](evidence/regression/maneuver_completion/README.md)

当前正式模型以约 6 s 窗内参考保持、情境交接和可执行响应为核心，长期自主层仅作辅助诊断，不追加长时平稳性及扩散／经验路径独立增益实验。机动复核入口已通过 19,659 条事实记录、576 次道路运行及 26 张图的数值与哈希检查。

## 当前方法证据

| 问题 | 原始报告与范围 |
| --- | --- |
| 经验轨迹是否充分利用数据 | [误差库标定](bridge/calibration.json)：42 段 Train 原录像、26,687,683 个物理历史—未来窗口；跟踪误差覆盖 72,771 个 Train 片段。 |
| NPC 输入修正是否拟合完成 | [纵向标定](bridge/npc_calibration.json)：4,837,720 个 Train 状态拟合、919,154 个 Val 状态选择；IDM 人群及 MOBIL 主体冻结。 |
| 门限如何确定 | [自然数据选择](bridge/selection.json)：完整 Train／Val；后续跟驰候选收紧沿用原门限，不按 ADS 事故数调节。 |
| 自然回放是否基本保持 | [Test 报告](bridge/test_report.json)和[接管记录](bridge/test_admissions.json)：代表全部 10,151 个场景，三组随机实现均有 7 个场景接管。当前结果由全量运行及后续 98 场景回归合成，其余 10,053 场景因候选只减少而复用。 |
| 外部控制改变时是否响应 | [干预报告](bridge/interventions.json)、[选样协议](bridge/intervention_cases.json)：51 个预选案例、204 个回合；脚本改变主车实际控制，桥接看不到未来脚本。 |
| 是否可实时执行 | [CPU 耗时](bridge/latency.json)：七车世界步 P99 8.59 ms，8,493 步无 40 ms 超时，不含 ADS 计算。 |
| 跟踪器为何这样选择 | [跟踪标定与事实重建](bridge/tracking.json)，保留完整候选比较。 |

自然 NPC ADE 是执行位置与同物理时刻日志位置的平均欧氏距离，不含主车；无 NPC 的场景不按零误差加入均值。接管后的运动可以合理偏离日志，干预和生成场景的偏差不当作事实真值误差。接管理由、NPC 响应与 ADS 失效分别评价，事故不是桥接优化目标。

[诊断记录](bridge/diagnostics.json)合并保留原 12 条事故的配对记录、既有生成场景行为复核、历史未通过的 95% 时机门槛及跟驰规则修订依据。这里是开发证据，不能当作最新版本的完整生成场景 ADS 矩阵。自然 Test 已参与诊断，也不称为全新盲测。

## 文件与复现

`natural_records.json.gz` 保存完整自然评测的逐回合记录；`intervention_traces.npz` 将 204 个回合的逐帧数组合并为一个文件，GIF 从它生成。[来源记录](bridge/provenance.json)保存整理前的协议、源码哈希和场景复用依据；其中旧路径是历史标识，不是当前运行依赖。当前验证状态见 [verification.json](bridge/verification.json)。

标定和评测入口将临时缓存写入 `bridge/.cache/`；自然评测结束后合并逐回合记录并清理该阶段缓存。保留的报告、发布参数、计划缓存与轨迹支持现有结果复核和回放。

旧开发阶段、重复重放、过时计划及候选模型文件已清理，`archive/` 与已结束训练权重不再保留。开发摘要与候选训练记录保存在[开发证据](evidence/regression/development_evidence.json)；当前事实指标通过[输入清单](evidence/regression/maneuver_completion/input_files.json)读取必要轨迹及条件，旧身份清单中的路径与哈希仅记录当时执行。

576次道路运行的原始轨迹保存在`evidence/regression/road/`下的工程实体目录；机动核查输入位于`evidence/regression/maneuver_completion/raw/`。冻结清单中的旧路径由`tools/artifact_paths.py`按`results/storage_migration.json`解析，不保留外盘兼容链接。重复的逐运行JSON和已被修正标签替代的旧机动CSV归档已删除，原汇总表继续保留。当前机动标签见`evidence/regression/maneuver_completion/road_maneuver_events.csv`，全部图的路径与哈希统一见`evidence/figures/figure_manifest.json`。
