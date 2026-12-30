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

早期 exiD [交还试验](exiD/carl/closed_loop/handback/)保留 [4,477 例失效的逐例选择记录](exiD/carl/closed_loop/handback/choices.csv.gz)、训练回执与[先导汇总](dataset_comparison/closed_loop/handback_pilot_summary.csv)。按 `mode_selection` 和 `supervision` 区分两种锚定条件和四种指导方案。先导试验的逐次尝试、轨迹分片和模型权重已清理。本文正式交还结果取自[五套策略交还复验](dataset_comparison/closed_loop/handback_intersection_summary.csv)。

| 评价 | 每套策略的计划规模 | 结果 |
| --- | --- | --- |
| 覆盖增益归零选材 | 长尾条件与自然先验各 5,000 个场景 | [核心层](dataset_comparison/closed_loop/paired_score_statistics.csv) · [长尾联合分层](dataset_comparison/closed_loop/strata_12cell_table.csv) · [完整分层](dataset_comparison/closed_loop/natural_repair_acceptance_risk_causal_strata.csv) |
| 固定 32 例对照 | 各 7,500 个场景，含相同核心层 | [配对效应](dataset_comparison/closed_loop/acceptance_paired_effects.csv) |
| 跨世界回测 | 1,024 个场景，在三种交通世界中复用 | [配对效应](dataset_comparison/closed_loop/natural_repair_cross_world_paired_effects.csv) |

有效分母见各行 `pairs`。v9 表 VI 与表 VII 使用核心层和跨世界的主方案配对统计，固定 32 例与 [DP-B](highD/diffusion_planner/repair/braking/student/B/) 用于补充表 S7。

## 三个训练子集的修复一致性

[联合部署](highD/evaluation/paired_effects.csv)、[跨子集消除与新增](highD/evaluation/across_subsets.csv)和[护盾消融](highD/evaluation/shield_attribution.csv)仅供早期结果溯源。护盾消融的逐场景分片已清理。主种子及表 IV 排序所需的现有权重继续保留。exiD、inD 的早期附加种子 20260927 和 20260928 仅保留训练及评价记录，重跑这两组旧策略需要重新取得权重。
