# 四个自然驾驶数据集上的 ADS 闭环测试与修复

[策略名称与目录对应表](../README.md#从策略名定位实验) · [方法与复核入口](../../../ads/README.md) · [实验记录](../../../doc/EXPERIMENTS.md) · [图件及源表](../../../figures/README.md)

## 执行前风险分布控制

长尾与自然先验各 7,500 个种子场景、五套冻结策略的闭环结局已封存，设计与摘要见 [长尾封存](risk_quota/quota_design.json) 与 [自然封存](risk_quota/natural_design.json)。[全谱系](risk_quota/quota_full_spectrum.csv)给出自然基座到最高风险区间的站点标准化相对倍率，[三区间分解](risk_quota/quota_band_decomposition.csv)拆分综合违规、碰撞与越界，[配额对比](risk_quota/quota_comparison.csv)与[替换种子对比](risk_quota/quota_swapped_contrasts.csv)检验配比控制，[跨区间](risk_quota/conditional_knots.csv)给出同一初态的区间覆盖。图件见[风险配额图](../../../figures/ads/dataset_comparison/risk_quota/)，协议见[实验记录](../../../doc/EXPERIMENTS.md)第 7 节。

## 短时交通响应

[联合验证](../../hierarchical_world_model/dataset_comparison/handover_deepening/integrated/)给出覆盖率、移交与碰撞统计。[含车道几何的学习对照](../../hierarchical_world_model/dataset_comparison/handover_deepening/external_npc/)和[分布、刺激、排序检验](../../hierarchical_world_model/dataset_comparison/handover_deepening/four_pillars/)用于间接评价。受控刺激不能提供真人反事实反应真值。

## 等预算发现与策略参数微调

| 核查项 | 原始证据 | 统计范围 |
| --- | --- | --- |
| 发现 | [五套策略单次对比](closed_loop/discovery_alignment_run0_summary.csv) · [两域三次均值](closed_loop/discovery_exid_round_3round_summary.csv) | 各 450,000 物理步。单次对比中 exiD、rounD 的方法组和对照使用不同随机源，三次均值单列 |
| 交还与选材 | [交还验证](closed_loop/handback_intersection_summary.csv) · [非冗余容量](closed_loop/natural_repair_capacity.csv) | 4,869 例中 4,424 例通过有限候选内的最短指导与交还复验。主方案选入 1,898 例，保留各池已占用的 8 至 11 格 |
| 开发检查 | [身份隔离](closed_loop/natural_repair_dev_isolation.csv) · [开发判据](closed_loop/natural_repair_dev_gate.csv) | 开发集与测试、供材及机制场景核对。rounD 主方案越界增加 1 起，自动判据为 `False` |
| 核心层 | [原始计数](closed_loop/natural_repair_acceptance_outcomes.csv) · [配对效应](closed_loop/natural_repair_acceptance_paired_effects.csv) · [分层](closed_loop/natural_repair_acceptance_risk_causal_strata.csv) | 每套策略长尾、自然各 5,000 个种子场景。固定基准策略风险与交互标签，使用两侧均有效且未截尾的配对 |
| 跨世界 | [原始计数](closed_loop/natural_repair_cross_world_outcomes.csv) · [配对效应](closed_loop/natural_repair_cross_world_paired_effects.csv) | 每套策略 1,024 个机制场景，三种正式交通世界。方向一致允许持平，严格下降另看 `benefit_formal_worlds` |
| 固定 32 例的对照 | [训练](closed_loop/training_summary.csv) · [配对效应](closed_loop/acceptance_paired_effects.csv) · [跨世界](closed_loop/cross_world_paired_effects.csv) | 每种先验 7,500 个种子场景，含上述核心层及 2,500 个扩展场景 |

[风险映射](../../../ads/common/counterfactual_world.py)保留 `risk_band_raw`，供材与配对分层用的 `risk_band` 将外推区及超出拟合支持的样本并入 B3。这里的 B3 比执行前风险分布控制中的观测支持内 B3 范围更宽。两种口径不可直接混用。

在 [核心层配对表](closed_loop/natural_repair_acceptance_paired_effects.csv)中，选 `policy=minimal_k_star_natural`、`control=Base`、`endpoint=violation` 可查看五套策略相对冻结基线的综合违规变化。将 `control` 换成 `Natural-Keep-Only` 可比较无失效纠正的保持对照。综合违规按碰撞或越界的并集计一次。

rounD 主方案从已有的保持权重继续微调 400 步。正式验收的 `Natural-Keep-Only` 沿用[原冻结权重](../../../ads/comparison/closed_loop_acceptance.py)。另一个[零纠正样本、更新 400 步的候选](../rounD/flow_planner/closed_loop/natural_repair/training/keep_verify/receipt.json)记作 `keep_verify`，仅进入[开发检查](closed_loop/natural_repair_dev_gate.csv)。因此，正式配对结果不能单独说明这 400 步中纠正样本的净效应。

原始多方案配对效应表用于核对各对照与消融。按 `group`、`prior`、`policy`、`control` 和 `endpoint` 定位对比。`pairs` 是有效配对数，`before`、`after` 为同批有效配对的事件数。`difference`、`low99`、`high99` 乘 100 得到差值与原协议的双侧 99% 保守区间，单位为百分点。相对变化为 100 × `net` / `before`，基准计数为零时不定义。`invalid`、`truncated` 分列背景无效与截尾，`worst_high99` 用于敏感性分析。

## 复核范围

**论文制表**　在[核心层](closed_loop/paired_score_statistics.csv)按 `group`、`prior`、`control`、`endpoint` 取行，[跨世界](closed_loop/cross_world_score_statistics.csv)将 `prior` 换成 `world`。两表均已限定主方案。报告 `pairs`、`before → after`、`difference_pp` 和 `relative_change_pct`。例如 highD CaRL 在长尾条件下相对 Base 的综合违规为 86 → 31，有效配对 4,998，变化 −1.10 个百分点（Tango 99% 区间 [−1.57, −0.74]），相对变化 −63.95%。

**统计推断**　按[统计规范](../../../doc/INVARIANTS.md)采用 Tango 评分法 95% 和 99% 区间，并列 Newcombe–Wilson 区间和精确双侧 McNemar 检验。列名以 `_pp` 结尾的量已按百分点计，无需再乘 100。`legacy_bonf_cp_*` 留作内部对照。

[投稿复核脚本](../../../ads/comparison/submission_audit.py)加 `--verify` 只读核对以下九张表，省略该参数会覆盖表格。

- [核心层配对统计](closed_loop/paired_score_statistics.csv) · [跨世界配对统计](closed_loop/cross_world_score_statistics.csv) · [跨世界风险富集](closed_loop/risk_enrichment_across_worlds.csv)
- [交还方案交集](closed_loop/handback_intersection_summary.csv) · [观测支持内敏感性](closed_loop/observed_support_sensitivity.csv) · [计算开销](closed_loop/efficiency_summary.csv)
- [rounD 风险分解](closed_loop/round_b1_risk_decomposition.csv) · [社会交互敏感性](closed_loop/round_b1_social_sensitivity.csv) · [风险与交互分层](closed_loop/strata_12cell_table.csv)

[只读复算命令](../../../ads/README.md#复核)使用冻结名单、执行分片和隔离回执。给新策略追加同场景对比，核心层需找回 440 个原始批次，全量验收另需 220 个。批次身份见[长尾准入表](risk_quota/quota_admission.csv)和[自然准入表](risk_quota/natural_admission.csv)。完整重查隔离还需下列原始身份清单。

| 检查 | 读取依赖（相对 `results/ads/`） | 已封存证据 |
| --- | --- | --- |
| [独立验收隔离](../../../ads/comparison/closed_loop_acceptance.py) | 各域原始准入清单，如 `highD/safety/acceptance/tail/quota.csv` | [验收隔离表](closed_loop/acceptance_isolation.csv) |
| [开发发现隔离](../../../ads/comparison/closed_loop_discovery_report.py) | 预留身份清单，如 `exiD/carl/diagnostic_search/discovery/matching/reserved.csv.gz` | [开发隔离表](closed_loop/discovery_development_isolation.csv) · [开发汇总](closed_loop/discovery_development_summary.csv) |

## 早期实验与停止依据

v9 补充表 S7 使用固定 32 例与 DP-B 对照。早期经验移交、按执行秒数匹配的搜索和含护盾的部署使用不同场景及统计口径。目录顶层的旧汇总仅供[实验台账](../../../doc/EXPERIMENTS.md)核查，论文制表使用上文的 `risk_quota/`、`handover_deepening/` 和 `closed_loop/`。

三域早期 Emp 与 Det 联合复验保留实例名单和执行统计。逐帧缓存已清理，[双响应统计](joint_response.csv)可查共同结局，重算逐帧响应敏感性需先重放原实验。exiD 的 730 例早期交还试验只保留汇总、隔离名单和训练记录，区别于后续 4,477 例先导与五套策略正式供材。

[历史方法清单](method_freeze.json)记录当时的文件指纹，部分原始批次已经退出。两域的新增事件表和[交还先导逐例结果](closed_loop/handback_pilot_outcomes.csv)仍用于[冻结排重核验](closed_loop/frozen_exclusions/manifest.json)。

## 四域控制余量筛选与修复回归

这项开发筛选已停止，详见[准入成本与回退原因](challenge_cost.csv)。各域入选名单仍用于隔离核验。

### 只更换 EVT 筛选线的下游检查

[按块配对结果](challenge_cutoff.csv)显示，换用分地点标定后，exiD 复验通过数从 4 增至 6，inD 从 13 降至 12，两域通过率差值区间均含零。保留原事件库、搜索和修复方案。
