> 备注：除非明确指令，否则不允许自动更改。

# FITWMAMS 实验记录

> **重要声明（历史测试记录，严禁替代正式取数）**：本文件仅按时间归档历史测试过程、决策演变、负结果与停止依据，属于**历史测试记录**。在论文撰写、图表制作、模拟审稿、返修与统计分析等任何阶段，**严禁直接引用本文件中的文字或摘要数字，亦严禁以本文件错误替代最新、最全、应写入论文的正式数据**。一切正式取数必须先查[正式实验白名单](INVARIANTS.md#7-论文正式实验白名单与历史数据禁用范围)与[取数索引](../results/README.md)，并直接从 `results/` 下对应最新封存源表与已核验统计文件读取。

本台账按时间保留实验决策、数据使用历史、关键负结果和停止依据。台账中的历史数字仅解释当时的决策。

## 0. 当前状态与复核入口

| 研究问题 | 采用的证据 | 使用边界 |
| --- | --- | --- |
| 长尾测试分布 | 阶段 7 的[风险配额](../results/ads/dataset_comparison/risk_quota/)、阶段 12 的[跨环境富集](../results/ads/dataset_comparison/closed_loop/risk_enrichment_across_worlds.csv)，以及阶段 13 的[配额传导审计](../results/ads/dataset_comparison/risk_quota/mechanism_audit/)与[同库存分档暴露](../results/ads/dataset_comparison/risk_quota/conformal_band_exposure_audit/) | 比较前固定先验、分档、交通环境和交付规模 |
| 微观交通仿真 | 阶段 9 的[完整方法](../results/hierarchical_world_model/dataset_comparison/handover_deepening/integrated/)、阶段 10 的[外部对照](../results/hierarchical_world_model/dataset_comparison/handover_deepening/external_npc/)，以及阶段 13 的[4×1,024 受控反事实面板](../results/hierarchical_world_model/dataset_comparison/handover_deepening/conformal_audit/detectors.csv) | 阶段 8 只提供指定基线和首次开封记录；`conformal_audit` 按分支 2 无响应轨迹离线评分 |
| 自适应失效搜索 | 阶段 10、11 的[首轮比较](../results/ads/dataset_comparison/closed_loop/discovery_alignment_run0_summary.csv)与[两域配对均值](../results/ads/dataset_comparison/closed_loop/discovery_exid_round_3round_summary.csv)，以及阶段 13 的[七组受控消融](../results/ads/dataset_comparison/closed_loop/search_controlled_ablation/summary/mean_3runs.csv)、[全池转化](../results/ads/dataset_comparison/closed_loop/search_to_handback_conversion/conversion_summary.csv)与[动作库审计](../results/ads/dataset_comparison/closed_loop/avoidability_library_audit/audit_summary.csv) | 区分单轮、三轮均值、合并供材池；耗尽集仅界定原协议动作库下的未检出边界 |
| 失效案例应用 | 阶段 11 的[选材](../results/ads/dataset_comparison/closed_loop/natural_repair_capacity.csv)、阶段 12 的[配对评价](../results/ads/dataset_comparison/closed_loop/paired_score_statistics.csv)，以及阶段 13 的[独立匹配验证池](../results/ads/dataset_comparison/closed_loop/matched_scale_repair_verification/) | 只按实际有效对评价；`rounD_keep_verify` 与 `highD_support306` 单列补充验证表，严禁与表 VI 混拼或入 20 项 Holm |

[研究路线](RESEARCH.md)说明机制和证明边界。[补充实验计划](current_exp.md)中预登记的首投与按需 15 项（`§1`、`Z1–Z4`、`P0-1`–`P0-7`、`P1-1`–`P1-3`）已在阶段 13 全部完工核验；`P2-1`–`P2-5` 为审稿返修预案，未启动。后续记录应保留协议变化、结论反转及其原因。阶段 1–13 已全部完成，两轮仓库清理的去留依据与回归核验见 [CLEANUP_PLAN.md](CLEANUP_PLAN.md)。

## 1. 阶段 1（2026-06 至 08）｜从风险先验到短时交通世界

highD 中罕见交互难以直接反复抽取。采用超阈峰值法标定自然稀有度，将场景分解为离散结构、初态和未来位置结点，使固定初态重采样成为可能。自然稀有度与特定 ADS 的违规概率分别测量。

回放无法响应自车偏离，全自主运行又会提前改变交通条件。后续短时仿真保留标称参考，在出现交互影响时移交控制。[事件提取](../process_dataset/README.md)与[场景生成](../normalizing_flow/README.md)分别记录实现。

## 2. 阶段 2（2026-09 至 10）｜highD 闭环验证

将移交时机和接管行为分开检验。无干预时比对实录，干预时只用已观测前缀和在线预测。冻结的 16 对经验误差移交使用一票触发几何分支，冲突支持比例不能解释为真实碰撞概率。

复验固定初态、背景参考与外生随机条件，只替换自车动作并允许邻车响应。后续沿用这一原则。经验误差移交保留为[指定对照](../hierarchical_world_model/README.md)。

## 3. 阶段 3（2026-11 至 12-09）｜四域基线与首批独立配对

### 数据隔离

按整段录像划分训练、验证和测试。highD 为 42/9/9，exiD 为 64/14/15，rounD 为 15/3/4，inD 为 21/6/6。跨拓扑适配路线、锚点、车辆类型和进出场时段。

- 全部合格窗用于风险标尺，长尾先验仅拟合[可表示尾窗](../results/ads/dataset_comparison/source_denominators.csv)。自然先验使用训练及验证录像，保留尾部事件。
- 行为模型及误差库用训练录像拟合。验证录像用于校准和选型。整录像留出标定另行拟合，不能以全量标尺评价泛化。
- ADS 的搜索、开发、训练和留出评价按场景身份与随机流隔离。测试集开封历史另见阶段 8、9、11。

### 早期比较的限制

[护盾归因](../results/ads/highD/evaluation/shield_attribution.csv)显示，highD DP 部分早期候选只在叠加防松刹回退后改善，单独部署权重反而增加违规。后续采用无护盾评测并单列仅保持训练对照。

[历史搜索](../results/ads/dataset_comparison/four_domain_equal_budget.csv)混用执行秒数和物理步。局部变异会集中于少数祖先根，后续分别记录案例、种子来源和行为覆盖。

## 4. 阶段 4（2026-12-10 至 13）｜同条件复验与无护盾修复

- **制动监督**　[highD DP 独立对照](../results/ads/highD/diffusion_planner/repair/braking/student/independent/paired.csv)支持按执行限幅后的加速度计算损失。保留 DP-B 为架构专用对照，旧面板计数不进入核心层。
- **纠正动作**　[exiD 五臂对照](../results/ads/exiD/carl/imitation/independent/arm_summary.csv)显示，模仿原始长尾动作增加违规，纠正动作改善结果，额外状态损失未显示进一步优势。固定两步交还覆盖不足，未继续该训练方案。
- **控制余量筛选**　探测动作提高部分入选场景的命中率，计入准入开销后[五组单位步数产出](../results/ads/dataset_comparison/challenge_cost.csv)均低于均匀抽样，停止使用。
- **风险配额初试**　窄分档截去最高风险区，且首帧最近邻无法覆盖后续汇入冲突。阶段 7 重新定义分档和交付规模。

## 5. 阶段 5（2026-12-14 日间）｜交通响应如何改变修复结论

[同场景更换交通环境](../results/ads/dataset_comparison/mechanism_totals.csv)改变部分策略的改善方向。[双响应复验](../results/ads/dataset_comparison/joint_response.csv)只识别特定环境组合下的共同应对，后续单列跨环境复测。

[变异预算转向新根](../results/ads/dataset_comparison/diagnostic_cost.csv)在 exiD 和 rounD 未稳定增加合格根数。首次失效即停止探索还会丢失[同根内的不同轨迹](../results/ads/dataset_comparison/tail_discovery.csv)。停止扩跑及关联训练。

[实录窗口排序](../results/evt/dataset_comparison/source_yields.csv)与[同窗参考重建](../results/diffusion/dataset_comparison/paired_reference_accuracy.csv)分别评价输入筛选和轨迹误差，不能替代闭环失效复验。

## 6. 阶段 6（2026-12-14 晚至 15 日）｜统一物理步预算与历史结果复核

### 6.1 哪些组件解释了前面的变化

- [最大值外推回测](../results/evt/dataset_comparison/tail_extrapolation.csv)在训练和验证录像内按录像五折轮换，每次一折拟合、四折检验。四域秩基线的超越频率绝对误差均低于 GPD。保留极值标尺和外推诊断，不主张普遍的外推精度优势。
- [同根门控对照](../results/ads/dataset_comparison/base_gate_pairs.csv)将误差置零后保留其余经验判据。确定性与经验移交的差异不能全部归于误差采样。
- [rounD 配对提议](../results/ads/dataset_comparison/matched_flow_pairs.csv)未证实分解模型具有命中率优势。[等参数比较](../results/normalizing_flow/rounD/parameter_matched_flow/paired.csv)与固定初态重采样分别回答分布拟合和条件控制问题。
- [切线修正](../results/ads/dataset_comparison/tangent.csv)没有减少无刺激交接。[候选评分](../results/ads/dataset_comparison/recorded_regression.csv)常退回最小距离判据，未显示稳定收益，沿用原解码。

### 6.2 搜索与验收口径

统一按 25 Hz 物理步计入准入、执行和复验。有效失效 F 要求准入、有效背景前缀和自车违规。可避免失效 Q 还须同实例替代动作双次通过。按各自完成时刻入账，截尾不补记。

[各半分配与拟合份额](../results/ads/dataset_comparison/discovery_cost.csv)均未满足开发筛选条件。暂停前的等步比较中，局部变异提高签名数却减少独立失效根，未将这批输出用于后续正式训练。

早期 inD 在有效对上的改善会被最坏缺失填充反转。保留背景无效数与敏感性边界。[扩容设计](../results/ads/dataset_comparison/acceptance_design.json)区分每种先验 5,000 个核心场景与 2,500 个扩展场景。

## 7. 阶段 7（2026-12-16）｜M1 免重训执行前风险分布控制与全谱系验证

采用全窗标称交互分档，逐站匹配交付数量。先按输入选样再关联结局，冻结后不据此调整阈值。长尾与自然各 7,500 个场景的 Base 分片已封存，按[长尾设计](../results/ads/dataset_comparison/risk_quota/quota_design.json)和[自然设计](../results/ads/dataset_comparison/risk_quota/natural_design.json)只读复核。

- [固定初态实验](../results/ads/dataset_comparison/risk_quota/conditional_knots.csv)每域 64 个初态，各重采样 32 次，分母包含未跨档初态。
- [配额交付](../results/ads/dataset_comparison/risk_quota/quota_comparison.csv)按库存确定规模。表 II 用 exiD 600 例，其余 1,200 例。共同 600 例只用于等规模比较。
- [长尾池内分档](../results/ads/dataset_comparison/risk_quota/quota_bands.csv)使用经验移交。inD 综合违规富集未通过预设门槛。exiD、inD 已在前端截去阈值以下样本，站点构成还会影响合并率。
- 自然低风险基准至极端档的全谱比较是在观察长尾结果后补充。输入风险增量下界只适用于匹配配额，不能推出等步可避免失效必然增加。外推区表现随策略变化。

## 8. 阶段 8（2026-12-18 至 19）｜M2 路线 Frenet 定向共形反事实移交与变分因果风格接管四域验证

**首次开封记录**　highD 与 exiD 此前已用于诊断和变体选择，本轮为冻结回归。rounD 与 inD 在架构、损失和选择规则冻结后首次开封，只有本阶段对应测试可按首次盲测解释。

[首轮事实误差](../results/hierarchical_world_model/dataset_comparison/conformal_handover/factual_accuracy.csv)用于同窗参考跟踪和自主对照。[逐车续演](../results/hierarchical_world_model/dataset_comparison/style_takeover/benchmark_a_4domain.csv)与自然移交分别检验接管精度和切换连续性。

首轮定向门控降低邻道误警，但曲线路网仍有误触发。rounD 出现[一例新增碰撞漏移交](../results/hierarchical_world_model/dataset_comparison/conformal_handover/missed_cases.csv)。[强制切换](../results/hierarchical_world_model/dataset_comparison/style_takeover/seam_4domain.csv)中部分加速度或航向突变增加，推动后续校准与传播消融。

## 9. 阶段 9（2026-12-19）｜M2 深化补充：防泄露收敛、四项跨拓扑通用升级、去 IDM 外部对照与国际四支柱验证

**四域均已开封。** 后续交通模型实验均为冻结回归。改用训练集内部整录像早停，保留完整验证集用于共形校准。无社会证据时，[门控消融](../results/hierarchical_world_model/dataset_comparison/handover_deepening/convergence/style_observability_comparison.csv)支持将后验退回群体先验。

[单因素门控](../results/hierarchical_world_model/dataset_comparison/handover_deepening/upgrades/single_factor_gates.csv)中曲率校准直接通过。传播、双尺度预测和切换平滑经人工复核后纳入完整模型。保留 highD 预测器触及顺延上限、rounD 路径回绕处 NLL 升高、inD 强制切换加速度突变仍高于规则基座的记录。

[传播消融](../results/hierarchical_world_model/dataset_comparison/handover_deepening/upgrades/cascade_summary.csv)固定预测与校准，三域背景互撞从单跳 69 例降至两跳 37 例，无界 35 例。选择两跳以限定传播范围。[完整方法](../results/hierarchical_world_model/dataset_comparison/handover_deepening/integrated/benchmark_b.csv)同为 35 例，包含其他组件改动。

[事实保持](../results/hierarchical_world_model/dataset_comparison/handover_deepening/integrated/spatial_factual.csv)按可评分窗口计算 ADE。exiD 为 23,665/23,703，inD 为 1,702/1,813。[强制移交](../results/hierarchical_world_model/dataset_comparison/handover_deepening/integrated/benchmark_a.csv)每域 500 窗，闭环每套策略 1,024 例。

[排序实验](../results/hierarchical_world_model/dataset_comparison/handover_deepening/four_pillars/pillar4_planner_outcomes.csv)每套策略固定 256 场景。exiD 六个检查点中 `Pure-Weight Tail-Repaired` 与 `imitation/Full` 权重相同，表 IV 按五组独立权重重算。保留并列与反转，排序不代表道路真值。

首版 exiD BC-NPC 和 highD Diffusion-NPC 在噪声底停止，未通过收敛判据。阶段 10 补齐局部几何输入后重新评价。

## 10. 阶段 10（2026-12-20 至 22）｜去 IDM 外部对照公平性补测与第三阶段极小配额（$K=32$）全链正交归因诊断

两类纯学习接管对照加入当前帧局部车道几何，沿用相同移交前端且不读取未来结点。[八组训练](../results/hierarchical_world_model/dataset_comparison/handover_deepening/external_npc/training_summary.csv)通过既定停止判据。两种模型均做四域续演，BC-NPC 做全量闭环，Diffusion-NPC 闭环仅在 exiD、rounD 各做 128 例探针。

[搜索开发比较](../results/ads/dataset_comparison/closed_loop/discovery_development_totals.csv)在 exiD 和 rounD 各做七方法三轮配对，每轮每方法 450,000 步。[隔离记录](../results/ads/dataset_comparison/closed_loop/discovery_development_isolation.csv)与正式供材分开。

- rounD 在线快速交还及叠加覆盖分配仅保留原方法 78.0% 和 67.7% 的有效失效，未达 95% 门槛。停止在线交还耦合，保留离线精炼。
- [先导消融](../results/ads/dataset_comparison/closed_loop/handback_pilot_ablation.csv)中单点锚定遗漏后段恢复机会，显式接缝损失增加违规，两项停止。先导样本不计入正式供材。
- [正式供材](../results/ads/dataset_comparison/closed_loop/supply_capacity.csv)每套策略三轮，按[身份排除记录](../results/ads/dataset_comparison/closed_loop/supply_isolation.csv)核对。每个合格案例精炼上限 16,688 步。

固定 32 例与首帧截断损失在三个非直道路网均未通过长尾最坏上界门槛。exiD 反复暴露少量示范伴随越界上升，rounD 仅保持训练也出现越界漂移，inD 未保留原生多步走廊损失。停止固定极小配额路线。保留指定训练对照，禁止用含扩展层的旧汇总替换表 S7。

## 11. 阶段 11（2026-12-23）｜第三阶段全域发现对齐、$\Delta F(x)=0$ 自然去重归集与原生多步走廊对齐微调核心层验收

本轮为冻结回归。复用阶段 10 核心留出场景、基线分片、供材轨迹和跨环境机制面板。保留 Base、Natural-Keep-Only、指定对照与实例身份，按[核心层逻辑](../ads/comparison/closed_loop_acceptance_report.py)逐一配对。

- **发现**　highD 两套策略及 inD 的首轮四方法共用随机流。exiD、rounD 首轮跨开发和供材两条独立流，同源比较另读阶段 10 的[三轮均值](../results/ads/dataset_comparison/closed_loop/discovery_exid_round_3round_summary.csv)。highD DP 首轮 CEM 的去重失效数高于本文方法。
- **选材**　[交还复验](../results/ads/dataset_comparison/closed_loop/handback_intersection_summary.csv)按单策略合并三轮，4,869 例可避免失效中 4,424 例通过交还，零边际增益处停止后入选 1,898 例。恢复多步走廊监督。
- **验收**　[训练对照](../results/ads/dataset_comparison/closed_loop/natural_repair_acceptance_paired_effects.csv)按每种先验 5,000 例配对。rounD 的 Keep 为继续训练前的保持策略。开发门控因越界净增一例自动标记失败，人工核对综合违规与碰撞下降后放行。
- **限制**　统一 DP 的长尾改善弱于 DP-B。rounD 碰撞减少而越界增加。inD 最短交还较全程教师的自然综合违规高 0.66 个百分点。三个非直道路网的长尾最坏填充上界仍跨零。

## 12. 阶段 12（2026-12-25）｜投稿收口零仿真统计升级、审稿复核归档与图件微调

仅对封存记录复算。以[有效配对](../results/ads/dataset_comparison/closed_loop/paired_score_statistics.csv)为分母，列出消除和新增、绝对百分点差、相对变化、Tango 与 Newcombe 区间及双侧精确 McNemar 检验。综合违规 20 项共同进行 Holm 校正。历史保守上界只用于敏感性分析。

[跨环境复测](../results/ads/dataset_comparison/closed_loop/cross_world_score_statistics.csv)每套策略固定 1,024 个开发初态，三种环境分别确定有效对。30 项比较与核心留出池的 20 项比较分列，不能合并宣称独立改善。

[实录范围内评价](../results/ads/dataset_comparison/closed_loop/observed_support_sensitivity.csv)限制评价输入，权重不变。入选示范中超拟合支持的 36 例均源于 highD CaRL 的同一种子。rounD 低风险档碰撞下降与越界上升抵消，保留[执行前分层](../results/ads/dataset_comparison/closed_loop/round_b1_risk_decomposition.csv)和[交互敏感性](../results/ads/dataset_comparison/closed_loop/round_b1_social_sensitivity.csv)两种口径。

[开销表](../results/ads/dataset_comparison/closed_loop/efficiency_summary.csv)记录参数和训练开销，不代替推理计时。关闭护盾不保证与原始策略张量完全相同。训练随机性与固定权重下的场景抽样误差分开解释。

在 `tread` 环境从仓库根目录运行 `python -m ads.comparison.submission_audit --verify` 可只读核对九张源表。其他入口见[复核范围](../results/ads/dataset_comparison/README.md#复核范围)。[形式化核验](../lean4/check.sh)使用 `$CONDA_PREFIX/opt/mathlib4-4.36.0`，版本以脚本固定的提交为准。

## 13. 阶段 13（2026-12-31）｜核心创新增强全量闭环（`§1`、`Z1–Z4`、`P0-1`–`P0-7`、`P1-1`–`P1-3`）

按[补充实验计划](current_exp.md)完成全部 15 项（主种子 `20260926`、`shield=False`、`25 Hz`），新仿真全部在本地 `RTX 4090 D` 完工并同步归档至 Google Drive（Colab 探测 `L4`/`A100` 均返回 `503`/超时无卡，单台 2 核 `T4` 仿真慢 `3.9×–12×`，按效率原则回退本机）；`P2-1`–`P2-5` 保持返修预案未执行。全部新实验依赖统一的[冻结排除集清单](../results/ads/dataset_comparison/closed_loop/frozen_exclusions/manifest.json)（四域 `quota_pool`/`natural_pool` 各 `7,500` 行零漏收；零重叠仅针对该可核验集合）。

- **`§1` 文档勘误核验（0 步）**　核实 `DP-B`（`5f7fc9c8`）由既有 `250` 步保守保持权重起步、从 `242` 种子制动锚点抽取 `256` 次（实覆 `165` 种子），与统一配方 `K_d*=309` 零交集；M2 到达收缩半宽为 `1.45 + l/2 - w`，无显式零截断。两处勘误已同步写入正文初稿 `manuscript/中文初稿+v9.docx`。
- **Wave 0 零仿真全量固化（69/69 锚点 MATCH，0 NaN/Inf）**　[Z1 转移矩阵](../results/ads/dataset_comparison/closed_loop/safety_transition_audit/) 将 `rounD` 相对 `Base` 新增仅越界精确拆为长尾 `47+31`（净增 `42`）、自然 `38+9`（净增 `31`）；[Z2 三世界共分母](../results/ads/dataset_comparison/closed_loop/cross_world_common_valid_audit/) 相对 `Base` `1,022/1,022/974/833/918` 呈 `14` 降 `1` 平 `0` 升，相对 `Keep`（`inD=919`）呈 `13` 降 `2` 平 `0` 升；[Z3 同库存分档](../results/ads/dataset_comparison/risk_quota/conformal_band_exposure_audit/) 固定定向共形世界下 `B3 vs B1'` 倍率 `1.038–8.303`（逐站 CMH `p=0.0301` 至 `4.88×10⁻⁴⁸`）；[Z4 支持内搜索](../results/ads/dataset_comparison/closed_loop/support_restricted_search_audit/) 六轮四尺度 `1 m` 差值全正（`exiD +4/+17/+9`、`rounD +17/+52/+25`；`highD CaRL` 首轮 `Q` `242 vs 221`、`C_{1m}` `56 vs 74`）；[P0-1 配额传导](../results/ads/dataset_comparison/risk_quota/mechanism_audit/) `8,192` 次固定初态跨档固化且五套合并违规随配比严格单调上升（`17→21→28`、`22→33→44`、`168→177→191`、`477→554→647`、`534→539→566`）；[P0-3 级联边际](../results/hierarchical_world_model/dataset_comparison/handover_deepening/upgrades/cascade_marginal_audit/) 与[最终风格门控](../results/hierarchical_world_model/dataset_comparison/handover_deepening/style_gate_audit/) 确认两跳效率 `3.84` vs 无界 `6.0` 次/例且 $e_{\mathrm{soc}}=0$ 精确零漂移；[P0-4 闭环接口](../results/ads/dataset_comparison/closed_loop/closed_loop_interface_audit/) 确认单块 `K` 扰动直供 `1,254 Q→1,098 H→560` 入训示范，等容量 `1,834` 条前缀下双标签结构覆盖 `457` vs `451/444/438`（仅作结构覆盖证据）；[P0-5 交还精炼](../results/ads/dataset_comparison/closed_loop/handback_refinement_audit/) 缩短 `1,201/4,424`（`27.15%`）、省 `1,699` 原生步且撤首/撤末/减半零通过，固化 `711 = 508 + 203` 与 `750 = 508 + 242` 互补表。
- **`P0-2` M2 四域 `4×1,024` 受控反事实面板（`2,441,216` 步）**　[检测器表](../results/hierarchical_world_model/dataset_comparison/handover_deepening/conformal_audit/detectors.csv) 与[配对表](../results/hierarchical_world_model/dataset_comparison/handover_deepening/conformal_audit/paired.csv)（`max_prefix_error=0.0`，真值表 `20/20`）：`273` 个新增真事件中 `dual`（`13.31% / 71.43% / 0.941 s`, FP `1,270`）全面优于 `box_q`（`10.63% / 70.33% / 0.933 s`, FP `1,615`）、`directional`（`13.09% / 67.77% / 0.870 s`）与 `litsim`（`7.70% / 54.21% / 0.751 s`, FP `1,774`）；两跳较单跳抑制二级互撞 `185→151`（`-18.38%`, `p=5.65×10⁻⁸`）、背景无效 `355→323`（`p=1.86×10⁻⁷`）、自车碰撞 `1,206→1,206`、挽救 `68→71`（`p=0.25`）。边界：曲道绝对转向使横向切入实达位移跨 `-8.42..+7.65 m`（均值 `0.86 m`）。
- **`P0-6` 式 (13) 七组同步受控消融（`42/42`, `18.9M` 步）**　[三轮均值](../results/ads/dataset_comparison/closed_loop/search_controlled_ablation/summary/mean_3runs.csv)（`overlap=0`, `nonfinite=0`）：`rounD` 上 `adaptive_default`（`158.33`）`3/3` 轮全胜全部 6 消融（`18/18`：`no_cost 138.33`、`plain_Q 133.33`、`uniform_op 130.33`、`plain_F 129.00`、`cem_novelty_matched 116.00`、`cem 107.33`）。负向/权衡：`exiD` 上 `111.33` `3/3` 轮全胜 `uniform_op`（`97.33`，外推 `8.67→1.67`）且 `3/3` 胜或平 `plain_Q/plain_F`，但 `no_cost` 均值略高 `0.67`（`112.00`、`utility 52.04 vs 45.28`）并以 `3.8×` 外推 `Q`（`6.33`）及 `Q_beyond_fit=0.33` 为代价；`cem`/`cem_novelty_matched` 在 `run=1` 集中押注单一种子 `>50%` 致方差剧烈。
- **`P0-7` `rounD` 匹配保持对照（独立 `5,000+5,000` 池）**　[补充配对表](../results/ads/dataset_comparison/closed_loop/matched_scale_repair_verification/rounD_keep_verify/evaluation/supplementary_paired.csv)（不入表 VI / Holm；`nonfinite=0`）：未纠错三参照违规基本一致（长尾 `1,883/1,876/1,887`；自然 `1,307/1,309/1,310`）。主对比 `463 vs keep_verify`：长尾违规 `1,887→1,752`（`-2.746 pp`, `-7.15%`, `p=7.09×10⁻⁸`）、碰撞 `1,691→1,532`（`-9.40%`, `p=3.34×10⁻¹¹`）、越界 `196→220`（`+0.488 pp`, `p=0.0210`，`99%` CI 跨零）；自然违规 `1,310→1,227`（`-1.683 pp`, `-6.34%`, `p=7.17×10⁻⁵`）、碰撞 `1,172→1,084`（`-7.51%`, `p=9.22×10⁻⁶`）、越界 `138→143`（`p=0.625`）。
- **`P1-1` `highD CaRL` 支持内 `306` 重训与匹配池（独立 `5,000+5,000` 池）**　[补充配对表](../results/ads/dataset_comparison/closed_loop/matched_scale_repair_verification/highD_support306/evaluation/supplementary_paired.csv)（`933→306`，剔除 `42` 条含 `36` 条 OOS，平均暴露 `5.75→6.54`；`pairs=4,997`）：主对比 `306 vs 348` 下长尾碰撞 `24→16`（`-0.160 pp`, `-33.33%`, `95%` Tango `[-0.333, -0.029]`, `p=0.0386`）、长尾违规 `29→21`（`-27.59%`, `95%` Tango `[-0.341, -0.016]`, `p=0.0574`）、越界 `5→5`；自然违规 `26→20`（`-23.08%`, `95%` CI 跨零、`p=0.109`，不称显著或等效）。
- **`P1-2` `exiD/rounD` 全池 `Q→H→K_d*` 同源转化（`24/24` 分片，`19,272,106` 步）**　[全池转化表](../results/ads/dataset_comparison/closed_loop/search_to_handback_conversion/conversion_summary.csv)（`3,068` 独立 `Q` → `2,441` 独立 `H`，复用共享例省 `558,034` 步）：`adaptive_default` 在 `6/6` 轮赢下 `utility_F`（`rounD 97.83 vs 73.47`, `+33.14%`；`exiD 75.80 vs 61.52`, `+23.22%`），总步数降 `18.15%` / `14.81%`，`K_per_total_step` 升 `28.95%` / `16.24%`，`12` 格覆盖 `12/12` 与 `11/12`（CEM 均为 `9/12`）。负向/权衡：`exiD` 上 `cem` 的原始 `H` 优势（`598 vs 493`）饱和去重后消失（`K_d* 307 vs 304`），本文 `0.5 m` 覆盖略低（`292 vs 299`；指导 `255 vs 258`），`1–4 m` 仍领先。
- **`P1-3` 五套 ADS 等配额动作库审计（`803` 实例对，`1,350,057` 步）**　[动作库审计表](../results/ads/dataset_comparison/closed_loop/avoidability_library_audit/audit_summary.csv)：`500/500` 原 `Q` 复现且 `6,924/6,924` 双重放动作一致。增配 8 种首帧替代动作从原耗尽挽救 `highD_carl 0/1`、`highD_dp 1/2`、`exiD_carl 38/100`、`rounD_fp 0/100`、`inD_vp 23/100`（原 `Q` 仅靠新动作通过率 `100%/100%/78%/47%/92%`），界定耗尽集不可解释为物理不可避免。
- **验收与清理**　全仓 `pytest` 先后为 `1,143 passed`（阶段收尾）与 **`1,234 passed`**（两轮清理后，差额来自阶段 13 新测试减去已移除的 `exp1`–`exp10` 断言）。`submission_audit --verify` `9/9` 通过（`420` 行），`frozen_exclusions verify` 四域哈希与清理前相同。第一轮清理删除 `33` 份被替代的旧口径表、`results/colab_staging/`（`2.6 GB`）与不在依赖链上的大型地图网格；第二轮删除已核对 `gdrive:FITWMAMS/checkpoints/` 归档的 `P0-6` 轨迹与断点、`P1-2` 原始分片，`search_controlled_ablation summarize` 重跑与已存汇总表逐字节一致。`P0-7`、`P1-1` 的 `pool/` 未在云端归档，本地保留。
