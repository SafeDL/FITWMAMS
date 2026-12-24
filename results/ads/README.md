# ADS 搜索、修复与评价结果

[当前五套策略的结果索引](dataset_comparison/README.md)区分等预算发现、固定 32 例对照、按覆盖增益选材的核心层评价和跨世界回测。复算命令见 [ADS 入口](../../ads/README.md#复核)。

## 早期独立配对

[早期配对汇总](dataset_comparison/application.csv)来自[首批安全评价](dataset_comparison/safety_table.csv)与[制动保持](dataset_comparison/braking_safety.csv)。[同实例交通响应对比](dataset_comparison/joint_summary.csv)单列。

每对以原版为参照，综合违规按碰撞或越界的并集计一次。率差为 100 ×（新增 − 消除）/ 配对数，单位为百分点。`alpha` 对应原方案的双侧区间，`progress_delta_m` 仅统计两套策略均安全的配对。`keep_*` 另列无失效纠正保持对照。两组 highD 缺少同批无失效纠正保持对照，空值记作 NA。不同策略分别推断，不合并分母估计效应。

## 早期主表权重与取材

| 数据集与策略 | 搜索来源和进入修复的材料 | 独立评价（每层） |
| --- | --- | --- |
| [highD CaRL](highD/carl/repair/README.md) | 等费用自适应子集 `carl_adaptive_matched_tail`，分配 575 例、10 个种子场景。其中 514 例、8 个种子有可训练锚点，训练 250 步 | [5,000 对](highD/carl/repair/independent/) |
| [highD Diffusion Planner](highD/diffusion_planner/repair/README.md#无护盾独立验收结果) | B 为唯一无护盾修复方案。起点以 2,005 例、29 个种子训练 250 步。从 2,048 个新训练种子中筛出 249 个少制动实例，复验保留 [242 个学生到达态锚点](highD/diffusion_planner/repair/braking/student/replays.csv)。[续训 B](highD/diffusion_planner/repair/braking/student/B/)用限幅后加速度监督 32 步，实际覆盖 165 个种子，通过该批[全部判据](highD/diffusion_planner/repair/braking/student/independent/decision.csv) | [3,072 对](highD/diffusion_planner/repair/braking/student/independent/outcomes.csv) |
| [exiD CaRL](exiD/README.md) | 539 个复验案例，选 500 例、45 个种子进入[纠正抽样](exiD/carl/repair/correction_stream.json)。两组各更新 250 次 | [5,000 对](exiD/carl/independent/) |
| [rounD Flow-Planner + LQR](rounD/flow_planner/README.md) | 搜索库有 868 个碰撞示范、102 个种子。[连续决策续训](rounD/flow_planner/repair/observed_routes/joint_sequence_refit/training_protocol.json)取 71 条安全序列、23 个种子，200 次更新中有 100 次共替换 260 个位置 | [5,000 对](rounD/flow_planner/independent/) |
| [inD VectorPlanner](inD/README.md) | 679 个复验案例，选 500 例、94 个种子。[主种子训练](inD/vector_planner/repair/20260926/)更新 250 次 | [5,000 对](inD/vector_planner/evaluation/20260926/) |

[历史等费用搜索](dataset_comparison/four_domain_equal_budget.csv)在 highD 匹配执行秒数，另三域每组各运行三轮、每轮 450,000 物理步。主表权重均早于[统一物理步搜索](dataset_comparison/discovery_design.json)。[每层 7,500 个种子场景的三组验收](dataset_comparison/acceptance_design.json)是另一项设计，主表没有使用其名单或假定结果。

[highD Diffusion Planner 扩样 B](highD/diffusion_planner/repair/README.md#b-的训练样本扩充)从同一第 250 步检查点起训，500 个不同种子各用一次，共 63 次更新。[开发复核](highD/diffusion_planner/repair/braking/student/coverage/gate.csv)每层 1,024 对，长尾与自然先验碰撞为 24 → 6、13 → 2，均无越界。按现行安全判据复核，两组均通过。后者共同安全进度差 −1.983 m，仅报告效率代价。扩样 B 尚无独立验收结果，独立主表仍使用原 B。

## 三个训练子集的修复一致性

highD 原三子集的[联合部署配对统计](highD/evaluation/paired_effects.csv)、[跨子集共同消除和新增](highD/evaluation/across_subsets.csv)及[护盾消融](highD/evaluation/shield_attribution.csv)用于归因。该批原版 Diffusion Planner每层 5,000 例，不能作为续训 B 的分母或对照。[同源已知危险留出](highD/diffusion_planner/repair/independent/report.json)与独立先验采样分开报告。

[历史搜索与多尺度覆盖](highD/failure_search/README.md) · [训练与开发输入](highD/training_inputs/README.md) · [整车交通审计](highD/validation/whole_traffic.json) · [道路投影复测](highD/validation/road_geometry/README.md) · [原图源表](highD/evaluation/figure_evidence/source_data/) · [分域复核说明](dataset_comparison/README.md)

原 Diffusion Planner 三子集仍有权重和清单，缺少原 1,024 例开发实例、3,698 条已验证训练张量及原保持池实体。可以核对封存输出，无法从头复现原训练。原生 nuPlan 闭环评测已退出，保留的接口见 [ADS 代码入口](../../ads/README.md)。
