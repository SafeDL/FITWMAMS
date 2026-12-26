# 四个自然驾驶数据集上的 ADS 闭环测试与修复

[策略名称与目录对应表](../README.md#从策略名定位实验) · [方法与复核入口](../../../ads/README.md) · [实验记录](../../../doc/EXPERIMENTS.md) · [图件及源表](../../../figures/README.md)

## 执行前风险分布控制

长尾与自然先验各 7,500 个种子场景、五套冻结策略的闭环结局已封存，设计与摘要见 [长尾封存](risk_quota/quota_design.json) 与 [自然封存](risk_quota/natural_design.json)。[全谱系](risk_quota/quota_full_spectrum.csv)给出自然基座到最高风险区间的站点标准化相对倍率，[三区间分解](risk_quota/quota_band_decomposition.csv)拆分综合违规、碰撞与越界，[配额对比](risk_quota/quota_comparison.csv)与[替换种子对比](risk_quota/quota_swapped_contrasts.csv)检验配比控制，[跨区间](risk_quota/conditional_knots.csv)给出同一初态的区间覆盖。图件见[风险配额图](../../../figures/ads/dataset_comparison/risk_quota/)，协议见[实验记录](../../../doc/EXPERIMENTS.md)第 7 节。早期开发数据另见[分档](risk_quota.csv)和[配比](risk_mixtures.csv)。

## 短时交通响应

[定向共形移交](../../hierarchical_world_model/dataset_comparison/conformal_handover/)和[风格接管](../../hierarchical_world_model/dataset_comparison/style_takeover/)分别评价触发与续演。[联合验证](../../hierarchical_world_model/dataset_comparison/handover_deepening/integrated/)给出覆盖率、移交与碰撞统计。[含车道几何的学习对照](../../hierarchical_world_model/dataset_comparison/handover_deepening/external_npc/)和[分布、刺激、排序检验](../../hierarchical_world_model/dataset_comparison/handover_deepening/four_pillars/)用于间接评价。受控刺激不能提供真人反事实反应真值。

## 等预算发现与策略参数微调

| 核查项 | 原始证据 | 统计范围 |
| --- | --- | --- |
| 发现 | [五套策略单次对比](closed_loop/discovery_alignment_run0_summary.csv) · [两域三次均值](closed_loop/discovery_exid_round_3round_summary.csv) | 各 450,000 物理步。单次对比中 exiD、rounD 的方法组和对照使用不同随机源，三次均值单列 |
| 交还与选材 | [交还验证](closed_loop/supply_capacity.csv) · [非冗余容量](closed_loop/natural_repair_capacity.csv) | 4,869 例中 4,424 例通过有限候选内的最短指导与交还复验。主方案选入 1,898 例，保留各池已占用的 8 至 11 格 |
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

早期批次的策略、预算和验收分母见[逐域说明](../README.md)、[四域执行矩阵](execution_matrix.csv)与[原始分母](denominators.csv)。[首批配对表](paired_safety.csv)保留发布值，[历史清单](method_freeze.json)中部分搜索与实测历史文件已不在本地，无法按原协议完整重算。

| 问题 | 保留的汇总与边界 |
| --- | --- |
| 参考轨迹与响应 | [初段切线对照](tangent.csv)在 exiD 与 rounD 均未减少无刺激移交，保留原解码。[同实例对照](base_gate_pairs.csv) · [响应敏感性](response_sensitivity.csv) · [联合复验](joint_summary.csv) |
| 先验和失效富集 | [生成条件](generated_panel_failure_enrichment.csv) · [风险分布](reference_risk.csv) · [匹配比较](matched_flow.csv) · [场景来源](source_denominators.csv) · [固定录像回归](recorded_regression.csv) |
| 搜索 | [历史费用](four_domain_equal_budget.csv) · [搜索诊断](search_diagnostics.csv) · [预算重分配](diagnostic_allocation.csv) · [重复成本](diagnostic_cost.csv) · [隔离](discovery_overlap.csv)。更多去重失效可同时伴随更少独立种子 |
| 策略修复 | [首批安全统计](safety_table.csv) · [制动保持](braking_safety.csv) · [部署配对](application.csv) · [exiD 新增接触](exiD_added_events.csv) · [rounD 新增越界](rounD_added_events.csv) |

## 四域控制余量筛选与修复回归

本项为已停止的开发筛选。highD 采用[第二批汇总](../highD/challenge/replication/summary.csv)，各域对照见[分母与成本](challenge.csv)、[准入费用](challenge_cost.csv)和[策略回归](challenge_repair.csv)。

[控制余量筛选](../../../ads/failure_search/control_margin.py)用本域、本站点的 1% 风险水平筛出候选，再根据常见纵向动作何时受阻来选择种子场景。非直道路网沿标称参考轨迹插值位置与航向。探针超出路径支持范围时，不能判为全窗无接触。没有候选满足要求时，回退到本块最高风险的场景。筛选过程不读取 ADS 未来动作或结局。

### 发现与复验

除 highD 外，复用长尾开发集，以主种子 20260926 每 8 例[选一例](../../../ads/comparison/route_challenge.py)。对相同的候选块分别做均匀、最高风险和控制余量筛选，再用 HighwayEnv [执行三组策略](../../../ads/comparison/route_execution.py)。重复入选的实例共享结果。rounD 的 72 个基准实例中，1 个与[历史开发记录](../rounD/flow_planner/repair/observed_routes/development_Official.csv)的综合违规标记不同。换回原种子 1887663155 后全部一致。下表按统一主种子统计。

每格为基准策略的综合违规数 / 通过本域复验的失效种子场景数。分母为每组调用次数。费用只计基准执行与复验物理步，未计生成、准入与筛选，只在行内比较。

| 数据集与策略 | 每组 | 均匀 | 最高风险 | 控制余量 | 回退 | 每万执行步通过复验的种子场景数，均匀 / 最高风险 / 余量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [highD CaRL](../highD/challenge/replication/) | 256 | 4 / 2 | 14 / 11 | 23 / 21 | 0 | 0.52 / 2.84 / 5.22 |
| highD Diffusion Planner | 256 | 6 / 5 | 18 / 12 | 38 / 34 | 0 | 1.29 / 3.10 / 8.42 |
| [exiD CaRL](../exiD/challenge/) | 56 | 22 / 8 | 30 / 5 | 31 / 6 | 1 | 3.29 / 1.53 / 1.46 |
| [rounD Flow-Planner](../rounD/challenge/) | 32 | 8 / 5 | 14 / 11 | 11 / 10 | 5 | 4.87 / 10.20 / 7.02 |
| [inD VectorPlanner](../inD/challenge/) | 40 | 21 / 10 | 18 / 8 | 20 / 12 | 14 | 4.37 / 4.85 / 6.10 |

highD 取几何复核后的严格数。非直道路网排除首物理步失效和背景异常，按原生验证器判断。[exiD](../../../ads/carl/exiD/highway_witness.py)对同一已达前缀下的让行与通过设有方向要求，单方向例外也需满足后车逼近等限定。[inD](../../../ads/vector_planner/inD/witnesses.py)按碰撞或越界选择验证器。[rounD](../../../ads/flow_planner/rounD/observed_witness.py)按同前缀响应和安全进度判断。通过复验不表示这些开发样本可以转作训练材料。

- **exiD 的损失发生在复验环节。** 事后逐例重跑，三组至少有一个安全响应能原样再次执行的种子场景分别为 12、16、23。控制余量组的 19 起碰撞中有 13 个能复现至少一种安全响应，达到原方向要求的碰撞种子场景数为 0。通过的 6 个均为越界。当前规则对失效发现和对合格修复材料的收益不同。
- **rounD 最高风险组仍领先，inD 的优势待确认。** inD 的三组至少一个响应复现数为 10、8、13。余量相对最高风险的严格复验率差为 +10.0 个百分点，95% 区间为 [−2.5, 22.5]。三个非直道路网的主要配对差值区间均覆盖零。`reproduced` 是 exiD、inD 的附加诊断，`verified` 保持原判据。区间按同块差值重抽 10,000 次，双侧精确检验未校正多重比较。

### 只更换 EVT 筛选线的下游检查

[按块配对结果](challenge_cutoff.csv)只比较改变标定的两个域。固定同一批候选、分块、可用操作、策略权重和复验条件，分别以原事件库和新地点模型的 1% 风险水平筛选。重复入选的实例复用结果。原筛选线独有的 [exiD 4 个实例](../exiD/challenge/)和 [inD 7 个实例](../inD/challenge/)共补跑 33 次。两条筛选线的逐例结果按策略合并在各域的 `execution.csv`、`keep.csv` 和 `repaired.csv` 中。复核时按冻结阈值和各域的入选记录（[exiD](../exiD/challenge/selection.csv)、[inD](../inD/challenge/selection.csv)）重建两份名单，分别计数。配对单位是候选块，块内两种方法可以选到不同实例。

| 域 | 换选块数 | 回退 | 复验通过 | 其中碰撞 | 每万执行步复验通过 | 同策略修复净消除 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| exiD | 7/56 | 2 → 1 | 4 → 6 | 1 → 0 | 1.05 → 1.46 | 1 → 3 |
| inD | 12/40 | 8 → 14 | 13 → 12 | 7 → 5 | 5.36 → 6.10 | 1 → 0 |

箭头从原筛选线指向新筛选线。exiD 通过复验的场景集中到了越界。inD 的复验总步数下降较快，单位步数效率提高，固定席位的通过数和修复净消除数却下降。两域复验通过率的配对差值区间都含零。表中 `observed_losses` 列明开发面板上下降的指标。净消除比较同一批入选实例上的 Base 和现有修复部署，两种筛选线改变了实例组成，不能据此判断权重变差。

**接纳结论。** 分地点模型用于源风险标定和开发筛选。两域均保留已发布的事件库、搜索和修复方案。新线仍需在新开发流上证明覆盖和收益，再决定是否改变下游。只看拟合误差或每万步效率都会漏掉本次观察到的退步。

### 现有部署在余量场景上的回归

固定入选种子场景与公共随机数，重新执行已有策略。highD 的 [CaRL 与 Diffusion Planner 部署](challenge_repair.csv)均包含制动保持，其余三域仅改变策略参数。综合违规取碰撞或越界的并集，进度差只统计双方均安全的配对。

| 域与策略 | 配对数 | Base | 无失效纠正保持对照 | 修复部署 | 消除 / 新增 | 共同安全进度差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| highD CaRL | 256 | 23 | — | 15 | 11 / 3 | −2.40 m |
| highD Diffusion Planner | 256 | 38 | — | 4 | 37 / 3 | +26.22 m |
| exiD CaRL | 56 | 31 | 30 | 28 | 3 / 0 | +0.64 m |
| rounD Flow-Planner | 32 | 11 | 11 | 6 | 6 / 1 | −1.45 m |
| inD VectorPlanner | 40 | 20 | 20 | 20 | 0 / 0 | −0.03 m |

highD 两组停滞均为零，CaRL 有进度损失。rounD 碰撞由 11 降至 5，越界从 0 增至 1。inD 未出现净收益。没有用本批场景训练新权重。压力测试反映现有策略的适用范围，不能证明采用新筛选训练后安全性提高。原[独立配对验收](paired_safety.csv)和训练输入均保留。

### 多选一能承受多少准入成本

[成本敏感性和回退原因](challenge_cost.csv)从[开发席位对照](challenge.csv)及[原筛选线补跑](challenge_cutoff.csv)复算。计算时保留实测的 Base 执行步数与应对复验步数，分别估算各组从头准备候选的成本。以下是**预算敏感性分析**，实际全流程搜索还要重新运行。

设同为 $n$ 个执行席位，均匀筛选组每次准备一个合格候选，控制余量组每次准备 $k$ 个再选一个。两组的复验通过数为 $v_u,v_m$，执行和复验总步数为 $t_u,t_m$。若两组每个合格候选的平均准入成本同为 $c$ 步，且不复用未选中的候选，则控制余量组每步产量更高的条件为

$$
\frac{v_m}{t_m+nkc}>\frac{v_u}{t_u+nc}
\quad\Longleftrightarrow\quad
n(kv_u-v_m)c<v_m t_u-v_u t_m .
$$

各行左侧系数都为正。表中临界值取等号，分母仅含物理步。两域分地点模型标为“开发”，原 1% 线标为“原线”。最后两列是假设每个候选都支付 149 步时的每万步产量。

| 域和策略 | 每席候选数 | 均匀 / 余量复验数 | 临界步数 | 均匀 | 余量 |
| --- | ---: | ---: | ---: | ---: | ---: |
| highD CaRL | 32 | 2 / 21 | 66.30 | 0.26 | 0.17 |
| highD Diffusion Planner | 32 | 5 / 34 | 34.64 | 0.65 | 0.27 |
| exiD CaRL，开发 | 8 | 8 / 6 | 零成本时已落后 | 2.45 | 0.56 |
| exiD CaRL，原线 | 8 | 8 / 4 | 零成本时已落后 | 2.45 | 0.38 |
| rounD Flow-Planner | 8 | 5 / 10 | 32.75 | 3.33 | 1.91 |
| inD VectorPlanner，开发 | 8 | 10 / 12 | 28.59 | 3.47 | 1.78 |
| inD VectorPlanner，原线 | 8 | 10 / 13 | 20.40 | 3.47 | 1.81 |

149 步取自 25 Hz 的完整背景检查。历史自适应搜索三轮中，exiD 的 1,495 次和 inD 的 1,806 次 `eligible` 记录均付了 149 步背景成本，包含同一种子场景的变体。rounD 初始种子场景的 80 个入选项也各付 149 步，计入未入选项共 53,342 步。highD 的[生成账本](../../../ads/common/instances.py)按实际触发名义跟踪检查的参考长度计步，正式对照使用有效运行秒数，不能用此表换算秒数。拒绝、批处理、生成、探针耗时、下游变异产量和共有候选复用均可能改变结论。临界值来自小样本点估计，尤其 highD 均匀筛选组只有 2 和 5 个通过复验的种子场景。该计算只用于排查“先完成整块准入再丢弃大部分候选”的风险。

**回退发生在哪里。** 每块按最远满足的条件分到唯一原因。先检查有无过线候选，再检查其中是否有动作受阻，随后区分所有探针均受阻和剩余探针路径不足。inD 开发线回退 14 块中，1 块没有受阻动作，1 块所有过线且有受阻动作的候选都用尽了十个动作，12 块尚有未检出接触的动作，但都无法沿参考走完全窗。inD 原线的 8 次、exiD 两条线的 1 次和 2 次回退均涉及路径不足。rounD 5 次中有 3 次路径不足、2 次全部受阻。路径不足只表示缺乏全窗支持，不能推断物理上必然无解，也不能把走出参考范围当作安全通过。

历史自适应搜索中，三轮应对复验占 exiD 的 813,962/1,350,000 步和 inD 的 723,083/1,350,000 步。rounD 初始与后续准入合计 683,339/1,350,000 步。开发筛选未计的成本足以改变排序，详见[实验记录](../../../doc/EXPERIMENTS.md)。
