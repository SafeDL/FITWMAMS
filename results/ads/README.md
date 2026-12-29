# ADS 失效发现与策略修复结果

[五套策略的跨域结果](dataset_comparison/README.md) · [代码与复核条件](../../ads/README.md#复核) · [全部研究环节](../README.md)

## 从策略名定位实验

在[核心层投稿统计](dataset_comparison/closed_loop/paired_score_statistics.csv)中用 `group` 定位策略，用 `domain` 与 `planner` 拼接目录。两套 CaRL 共用 `planner=carl`，分别对应 `group=carl` 和 `group=exiD`。

| 数据集与策略 | `group` | 分域实验目录 | 按覆盖增益选材 |
| --- | --- | --- | --- |
| highD CaRL | `carl` | [highD/carl/](highD/carl/) | [选材名单](highD/carl/closed_loop/natural_repair/selection/roster.csv) |
| highD Diffusion Planner | `diffusion_planner` | [highD/diffusion_planner/](highD/diffusion_planner/) | [选材名单](highD/diffusion_planner/closed_loop/natural_repair/selection/roster.csv) |
| exiD CaRL | `exiD` | [exiD/carl/](exiD/carl/) | [选材名单](exiD/carl/closed_loop/natural_repair/selection/roster.csv) |
| rounD Flow-Planner | `rounD` | [rounD/flow_planner/](rounD/flow_planner/) | [选材名单](rounD/flow_planner/closed_loop/natural_repair/selection/roster.csv) |
| inD VectorPlanner | `inD` | [inD/vector_planner/](inD/vector_planner/) | [选材名单](inD/vector_planner/closed_loop/natural_repair/selection/roster.csv) |

核对主方案时，在各策略的 `closed_loop/natural_repair/selection/roster.csv` 与[选材容量表](dataset_comparison/closed_loop/natural_repair_capacity.csv)中筛选 `candidate=minimal_k_star_natural`，在[多方案配对表](dataset_comparison/closed_loop/natural_repair_acceptance_paired_effects.csv)中筛选 `policy=minimal_k_star_natural`。核心层与[跨世界投稿统计](dataset_comparison/closed_loop/cross_world_score_statistics.csv)已限定主方案，不含 `policy` 列。rounD 名单另含固定一步对照 `fixed_k1_natural`，inD 名单另含全程教师对照 `full_teacher_natural`。按方案分别计数。

## 如何区分实验

各策略的 `closed_loop/` 下，`discovery/` 记录发现对照，`supply/` 保存供材搜索、交还复验和逐例选材依据。按覆盖增益选材的实验在 `natural_repair/` 下依次保存选材、训练、开发检查、核心层验收和跨世界回测。逐批执行文件和权重需要本地资产。

早期 exiD [交还试验](exiD/carl/closed_loop/handback/)的逐例记录按 `cases/anchored/` 和 `cases/unanchored/` 分组，同一实例的文件共用 `<instance_id>.` 前缀。选择结果、尝试记录和轨迹分别以 `choices.csv`、`attempts.csv.gz` 和 `<监督方案>.npz` 结尾。复核汇总时直接读取试验目录的 `choices.csv.gz`。

| 评价 | 每套策略的计划规模 | 结果 |
| --- | --- | --- |
| 覆盖增益归零选材 | 长尾条件与自然先验各 5,000 个场景 | [核心层](dataset_comparison/closed_loop/paired_score_statistics.csv) · [长尾联合分层](dataset_comparison/closed_loop/strata_12cell_table.csv) · [完整分层](dataset_comparison/closed_loop/natural_repair_acceptance_risk_causal_strata.csv) |
| 固定 32 例对照 | 各 7,500 个场景，含相同核心层 | [配对效应](dataset_comparison/closed_loop/acceptance_paired_effects.csv) |
| 跨世界回测 | 1,024 个场景，在三种交通世界中复用 | [配对效应](dataset_comparison/closed_loop/natural_repair_cross_world_paired_effects.csv) |

有效分母见各行 `pairs`。下文的 `repair/`、`independent/` 等目录记录早期批次，使用各自的策略、预算和配对名单。

## 早期独立配对

[早期配对汇总](dataset_comparison/application.csv)来自[首批安全评价](dataset_comparison/safety_table.csv)与[制动保持](dataset_comparison/braking_safety.csv)。[同实例交通响应对比](dataset_comparison/joint_summary.csv)单列。

每对以原版为参照，综合违规按碰撞或越界的并集计一次。率差为 100 ×（新增 − 消除）/ 配对数，单位为百分点。`alpha` 对应原方案的双侧区间，`progress_delta_m` 仅统计两套策略均安全的配对。`keep_*` 另列无失效纠正保持对照。两组 highD 缺少同批无失效纠正保持对照，空值记作 NA。不同策略分别推断，不合并分母估计效应。

## 早期评价的权重与取材

| 数据集与策略 | 搜索来源和进入修复的材料 | 独立评价（每层） |
| --- | --- | --- |
| [highD CaRL](highD/carl/repair/README.md) | 等费用自适应子集 `carl_adaptive_matched_tail`，分配 575 例、10 个种子场景。其中 514 例、8 个种子场景有可训练锚点，训练 250 步 | [5,000 对](highD/carl/repair/independent/) |
| [highD Diffusion Planner](highD/diffusion_planner/repair/README.md#无护盾独立验收结果) | 该批独立评价采用制动保持方案 B。起点以 2,005 例、29 个种子场景训练 250 步。从 2,048 个新训练种子场景中筛出 249 个少制动实例，复验保留 [242 个学生到达态锚点](highD/diffusion_planner/repair/braking/student/replays.csv)。[续训 B](highD/diffusion_planner/repair/braking/student/B/)用限幅后加速度监督 32 步，实际覆盖 165 个种子场景，通过该批[全部判据](highD/diffusion_planner/repair/braking/student/independent/decision.csv) | [3,072 对](highD/diffusion_planner/repair/braking/student/independent/outcomes.csv) |
| [exiD CaRL](exiD/README.md) | 539 个复验案例，选 500 例、45 个种子场景进入[纠正抽样](exiD/carl/repair/correction_stream.json)。两组各更新 250 次 | [5,000 对](exiD/carl/independent/) |
| [rounD Flow-Planner + LQR](rounD/flow_planner/README.md) | 搜索库有 868 个碰撞示范、102 个种子场景。[连续决策续训](rounD/flow_planner/repair/observed_routes/joint_sequence_refit/training_protocol.json)取 71 条安全序列、23 个种子场景，200 次更新中有 100 次共替换 260 个位置 | [5,000 对](rounD/flow_planner/independent/) |
| [inD VectorPlanner](inD/README.md) | 679 个复验案例，选 500 例、94 个种子场景。[主种子训练](inD/vector_planner/repair/20260926/)更新 250 次 | [5,000 对](inD/vector_planner/evaluation/20260926/) |

[历史等费用搜索](dataset_comparison/four_domain_equal_budget.csv)在 highD 匹配执行秒数，另三域每组运行三轮、每轮 450,000 物理步。上述权重均早于[统一物理步搜索](dataset_comparison/discovery_design.json)。[每层 7,500 个种子场景的三组验收](dataset_comparison/acceptance_design.json)另有独立的实验设计与名单。

[highD Diffusion Planner 扩样 B](highD/diffusion_planner/repair/README.md#b-的训练样本扩充)从同一第 250 步检查点起训，500 个不同种子场景各用一次，共 63 次更新。[开发复核](highD/diffusion_planner/repair/braking/student/coverage/gate.csv)每层 1,024 对，长尾与自然先验碰撞为 24 → 6、13 → 2，均无越界。按现行安全判据复核，两组均通过。后者共同安全进度差 −1.983 m，仅报告效率代价。扩样 B 尚无独立验收结果，该批独立评价使用原 B。

## 三个训练子集的修复一致性

highD 原三子集的[联合部署配对统计](highD/evaluation/paired_effects.csv)、[跨子集共同消除和新增](highD/evaluation/across_subsets.csv)及[护盾消融](highD/evaluation/shield_attribution.csv)用于归因。该批原版 Diffusion Planner 每层 5,000 例，不能作为续训 B 的分母或对照。[同源已知危险留出](highD/diffusion_planner/repair/independent/report.json)与独立先验采样分开报告。

highD 原图源表包括 [CaRL 种子多样性](highD/evaluation/carl_root_diversity_mechanism.csv)、[等费用搜索产量](highD/evaluation/equal_cost_search_yield.csv)、[等费用轨迹覆盖](highD/evaluation/equal_cost_trajectory_coverage.csv)和[独立修复事件数](highD/evaluation/independent_repair_event_counts.csv)。

[历史搜索与多尺度覆盖](highD/failure_search/README.md) · [训练与开发输入](highD/training_inputs/README.md) · [整车交通审计](highD/validation/whole_traffic.json) · [道路投影复测](highD/validation/road_geometry/README.md) · [分域复核说明](dataset_comparison/README.md)

原 Diffusion Planner 三子集仍有权重和清单，缺少原 1,024 例开发实例、3,698 条已验证训练张量及原保持池实体。可以核对封存输出，无法从头复现原训练。原生 nuPlan 闭环评测已退出，保留的接口见 [ADS 代码入口](../../ads/README.md)。
