# 分层交通世界模型：论文图件与证据

图稿库共 **26 张 300 dpi PNG**，分为自然与事实交通 7 张、交互响应 11 张、支持诊断 8 张。本文组件服务于约 6 s 的长尾测试：保持仍适用的参考、依据实际交互选择性交接、连续且可重复地执行。120 s 自主交通是辅助证据，严格平稳性不作为要求。

2026-11-14 [机动识别与计量修正](../regression/maneuver_completion/README.md)已独立保留。下面的机动计数采用修正口径；原始轨迹和模型不变。可选响应学习未获接纳，其计划及试验分支已按用户要求清理，未加入正式成绩图。

[必要补充评测](../interaction/behavior_validation/README.md)已完成：270 个 Test 真实事件的冻结策略评分与短时展开、既有交接时序复核，以及一张新增行为图和一张时序更新图。[实际结果报告](../interaction/behavior_validation/README.md)保留分母、覆盖与不利结果。

## 1. 正文保留五图一表

| 图 | 作用与解释 |
| --- | --- |
| [真实条件行为](../../../../../figures/hierarchical_world_model/highD/natural_traffic/real_conditioned_short_horizon_behavior.png) | 当前冻结策略的动作分布、分情境 CRPS 与短时条件展开；不是人类反事实预测 |
| [事实与机动保持](../../../../../figures/hierarchical_world_model/highD/natural_traffic/factual_and_maneuver_preservation.png) | 区分参考质量与执行误差；日志与扩散条件分列，保留生成参考的机动不足 |
| [制动与切入过程](../../../../../figures/hierarchical_world_model/highD/interactive_response/paired_braking_and_cut_in_trajectories.png) | 对照刺激、交接、车身净距和实际动作；个案说明机制，不代替总体频率 |
| [选择范围与进度](../../../../../figures/hierarchical_world_model/highD/interactive_response/selective_interaction_and_progress.png) | highD 来源配对的自主控制比例和进度变化；两者均非单独的优劣判据 |
| [情境与间距响应](../../../../../figures/hierarchical_world_model/highD/interactive_response/contextual_response_by_spacing.png) | 保留全部 21 个受控格点，结合动作、机动、超调和接触解释选择性 |

综合表分为事实保持、真实来源干预、受控拓扑、执行一致性，长期自主层另列辅助块。压力组与已核查机会组分别报告，不合并为总体成功率。补充评测已新增一张真实条件行为图并更新现有时序图。[新增综合数值表](../interaction/behavior_validation/evidence_summary.csv)提供当前行为评分与过程统计，已有事实、拓扑和执行指标继续沿用原源表。

## 2. 能支持哪些结论

| 证据 | 主要数值 | 支持与限制 |
| --- | --- | --- |
| 175 个独立换道事件 | 完整／跟踪／自主 ADE 为 0.05222／0.05141／2.31976 m | 支持未来结点条件下的参考执行保持；完整可观察严格子集只有 4 个 |
| 新短窗 27 事件 | 日志／扩散参考均跨线 27/27，窗内稳定分别 27/27、19/27 | 原扩散稳定数 17/27 含两例源车道误分；不是生成数据增广，不把跨线与稳定合并成成功率 |
| 新长日志 215 事件 | 完整模型跨线 215/215，窗内稳定 213/215 | 原稳定数为 211/215；与短窗共 217 个不同物理事件，不能相加成 242 |
| highD 配对干预 | 47 条规格、329 对，来自 27 个源场景和 9 段录像 | 同模式与自身自然条件配对；脚本刺激检验机制，不是实际 ADS 测试 |
| 受控拓扑 | 7 布局×3 间距、147 对；自然条件完整模型保留 36/36 次规定换道 | 可说明拓扑作用；不补充真实人类反事实标签或真实稀少组覆盖 |
| 交接与重放 | 原检查 146/146 轨迹、27/27 参考一致；受控组另 42/42 重放一致 | 数值／随机实现证据；不等于真实人类因果识别 |

人工干预不计算“反事实预测 ADE/FDE”。既有事实保持换道队列没有已核实的目标车道无邻车组，短／长队列全窗严格上下文完整均为 0；未纳入场景的邻车不能被当成不存在。Test 已用于开发诊断，称冻结回归，不称新盲测。

### highD 压力组的响应与碰撞

下表响应沿用原方向判据，跟踪每规格一次，完整／自主各三次。27 次通常是 9 个事件的技术重复，不能按 27 名独立驾驶人推断。

| 条件 | 跟踪碰撞 | 完整模型响应；碰撞 | 自主响应；碰撞 |
| --- | ---: | ---: | ---: |
| 制动 | 5/9 | 15/27；0/27 | 27/27；0/27 |
| 弱切入 | 0/7 | 0/21；0/21 | 9/21；1/21 |
| 接近型切入 | 8/9 | 24/27；0/27 | 27/27；0/27 |
| 加速 | 7/9 | 27/27；21/27 | 27/27；20/27 |
| 通道释放 | 7/9 | 4/27；20/27 | 6/27；20/27 |

制动／接近切入已响应时延中位数为 1.44／1.78 s，完整模型自主控制比例为 13.33%／22.96%。这些结果支持所测条件下的选择性及制动方向，不能直接解释为识别了真实应响应车辆。释放方向性响应中仅 1 次持续正加速，另有减弱制动和混合动作。加速、释放的不利结果保留在正文汇总中；少量已核查机会组不能替换压力组。

受控完整模型的动作变化集中在 12 m：跟驰时延 1.32 s，有邻车换道组 1.36 s；24／36 m 未触发。仅前车例出现 8 m/s² 制动及横向超调，不能以零碰撞判为理想响应。仅后车、12 m 的完整模型 3/3 接触，而自主对照没有执行规定换道，不能单凭碰撞数排名。固定未交接动作与跟踪一致；受控交接位置／速度积分残差最大 3.815×10⁻⁶ m／1.637×10⁻⁶ m/s，动作仍可发生有限步变。

新增真实条件评价覆盖 270 个不同车辆事件。纵向动作 CRPS 为 0.15936，对照 0.25122；配对差的 95% 录像聚类区间为 [−0.11338, −0.07151]。名义 90% 纵向／横向覆盖仅 75.42%／10.01%，正式外边界口径的车身越界为 192/8640 次，均来自初态已越界的 6 个源事件；初态在界内的两方法新增越界均为零，旧最近车道标记另存诊断，不能概括为普遍人类式响应。新增初态最小净距 9.338 m，紧迫状态仍有覆盖缺口。Val 释放的公共前缀诊断仍为强制目标自主 5/6、完整模型 0/6；已响应样本的等待主要发生在交接前，说明释放准入仍需针对性核查。

### 长期自主层作为补充

两个版本各 288 次、每次 120 s，覆盖全部 9 段 Test 录像、两方向、16 次重复。历史承接后速度／时距全窗 JSD 为 0.04709／0.02770，原策略为 0.04661／0.03001；修正机动识别后完成换道为 141.04 次／千车公里，真实 200.48、原策略 54.75。原口径分别为 140.54、200.48、53.92，变化是旧轨迹的计量修正。自主发起仍为 33.74，真实 73.15，改善主要来自入场时已经开始的机动延续。

当前碰撞 2/288、越界 369.6 车秒；暴露约 9,414 车公里，31,172/31,200 个请求入场。开放道路持续运行不代表每辆车持续运行 120 s，也不是完整参考生成链持续刷新 120 s。速度／时距逐窗 JSD 的末 30 s 减首 30 s 分别为 −0.01379／−0.01961，录像聚类区间均含 0；这不构成平稳性或等效性证明。

## 3. 相关文献与指标对应

| 研究 | 可借鉴的验证逻辑 | 本文使用边界 |
| --- | --- | --- |
| [LitSim，Table II–III](https://arxiv.org/html/2403.04299v2) | 日志偏离、控制范围、碰撞、进度 | 其 Reactivity 是无碰撞场景比例，不是本文动作达幅响应率 |
| [InterSim，Tables I–II](https://arxiv.org/pdf/2210.14413) | 固定减速下比较交互与执行，联合报告相关车辆比例、碰撞方位和进度 | 其输入含自车计划；本文只用当前与过去信息，不跨信息条件排名 |
| [Dynamic IDM，Table 2／Fig. 9](https://doi.org/10.1016/j.trc.2024.104719) | 真实条件下短时 RMSE／CRPS | 已用于当前实际策略的限幅后动作与短时展开评分，保留横向覆盖不足及机动歧义，并区分初态边界条件与新增越界 |
| [自然驾驶环境建模，Fig. 3／7](https://doi.org/10.1109/TITS.2025.3571966) | 自由行驶、跟驰和换道邻车分类；自然分布与换道率 | 用于情境分层，长期环境目标不转成本项目 6 s 的强制要求 |
| [Active inference，Fig. 3–6](https://doi.org/10.1038/s41467-026-73345-0) | 用真实驾驶人资料验证情境、动作与时机 | 本项目没有同一驾驶人的人工干预真值，不能沿用其更强的人类式结论 |

基本对照是日志参照、始终跟踪、始终自主和选择性交接；尚未复现上述外部交互模型。当前证据支持方法的协调与执行作用，没有单独识别扩散残差或完整经验误差路径各自的性能增益。实际 ADS 的安全收益由方法链第三部分评价。

## 4. 图稿库与取数入口

正文五图见上表。其余 21 张用于补充材料或方法说明：

| 目录 | 图件及用途 |
| --- | --- |
| [natural_traffic](../../../../../figures/hierarchical_world_model/highD/natural_traffic) | `natural_traffic_marginal_distributions`：多变量边缘；`car_following_interaction_density`：净距—相对速度联合密度；`natural_traffic_distribution_stability`：逐窗距离；`lane_change_execution_distributions`：机动形态；`natural_scene_factual_error_distributions`：历史总体与当前事件分列 |
| [120 s 自主层诊断](../../../../../figures/hierarchical_world_model/highD/supporting_diagnostics/long_horizon) | 长期总览、前后时段漂移、速度／时距密度 |
| [interactive_response](../../../../../figures/hierarchical_world_model/highD/interactive_response) | `intervention_metric_road_scenes`：米制初始场景；`intervention_response_and_safety`：压力组全体；`paired_response_timing_and_observation`：累计检测与截断；`acceleration_and_corridor_release`：已核查机会；`controlled_traffic_topologies`：设计布局；`controlled_topology_response`：拓扑汇总；`context_dependent_lane_change`：超调与接触案例；`reference_applicability_selective_handover`：方法示意，无实验数值 |
| [supporting_diagnostics](../../../../../figures/hierarchical_world_model/highD/supporting_diagnostics) | `handover_continuity_and_replay`：执行一致性；`scene_topology_and_observation_coverage`：覆盖；`npc_longitudinal_calibration`：Train／Val 标定；`recorded_state_conditional_behavior`：历史组件，非当前策略；`persistent_driver_population`：模型采样，非拟合精度 |

历史总体图有 10,151 个场景、9,841 个含 NPC；与当前 175 个物理事件不同，不混分母。严格完整事件与初始已在换道、结束截断分别报告。highD 汇总区间采用事件等权及 2,000 次录像聚类重采样；受控图细线为固定间距格点的范围，不是人群置信区间。

详细单位、参考版本、观察终止与逐面板说明统一见 [26 图英文图注](captions.json)、[26 图清单](figure_manifest.json)及[绘图源表](source_data)。最终实验数值以[修复报告](../regression/README.md)、[冻结评价](../reference/README.md)及[情境报告](../interaction/README.md)为准。

## 5. 重绘与维护

在工程根目录、`tread` 环境运行以下只读绘图入口，分别重绘 18、4、3、2 张图片（包含同名时序图更新）：

```bash
python hierarchical_world_model/highD/plot_current_traffic_evidence.py
python hierarchical_world_model/highD/plot_contextual_traffic_response.py
python hierarchical_world_model/highD/plot_traffic_validity.py
python hierarchical_world_model/highD/plot_traffic_response_evidence.py
```

字体为真实 Times New Roman，蓝橙灰语义统一，按约 7.2 英寸双栏宽度使用；直接缩成单栏会使最小字形减半。保留[输入哈希](input_hashes.json)和唯一[字体身份](font_identity.json)；[图件清单](figure_manifest.json)的每个 `quality` 字段完整保存该图的对齐、字体、文字和碰撞检查。临时 PDF 仅用于几何核查，交付仅有 PNG。通用静态扫描的字体白名单、矢量导出假设及跨模块限制见[绘图约定](figure_contract.json)；旧扫描与一次性交付清单已删除，不改写为静态检查通过。

已被替代的详细图件报告、旧响应设计、检查副本及绘图源码包已直接删除。当前图件、源表及哈希以本目录清单为准，重绘使用工程中的当前绘图源码。

新增两图的当前图注、源表和 QA 已合并到[统一图件证据](.)；时序与行为图使用各自最新的渲染核查。原先分散的检查 JSON 已合入统一图件清单，绘图入口直接更新该清单。
