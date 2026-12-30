# FITWMAMS 实验结果与工程导航

## 中文初稿 v9 制表入口

[正文](../manuscript/中文初稿+v9.docx)与[含补充材料的合稿](../manuscript/中文初稿+v9+补充材料.docx)围绕自动驾驶长尾场景测试展开。依次验证测试分布、交互式交通仿真、等预算失效搜索，最后用策略修复检验失效案例的应用价值。正式实验按[白名单与冲突裁决规则](../doc/INVARIANTS.md#7-论文正式实验白名单与历史数据禁用范围)取数。

**表 II 校核**　rounD Flow-Planner 在 5,511,741 个物理步下，自由抽样、低风险配额和高风险配额的可避免失效数依次为 **287 / 291 / 333**。v9 表 II 第 6 列已按封存分片校正。[配额源表](ads/dataset_comparison/risk_quota/quota_comparison.csv)按 `domain=rounD`、`planner=flow_planner`、`size=1200`、`method=evt`、`profile=3:2:1` 取 `equal_qualified`。inD 同档为 289。四域共同 600 例的补充图按另一规模单列。

| 论文问题 | 当前源表 | 取数口径 |
| --- | --- | --- |
| 表 I、S4 · 自然数据与模型规模 | [源窗分母](ads/dataset_comparison/source_denominators.csv) · 全量标定 [highD](evt/highD/evt_model.json)、[exiD](evt/exiD/evt_population.json)、[rounD](evt/rounD/evt_population.json)、[inD](evt/inD/evt_population.json) · [模型规模和开销](ads/dataset_comparison/closed_loop/efficiency_summary.csv) | `tail` 是总尾窗，`tail_retained` 是可表示尾窗。单独报告整录像留出校准 |
| 表 II · 风险配额能否调控测试难度 | [风险配额](ads/dataset_comparison/risk_quota/) · [配额对比](ads/dataset_comparison/risk_quota/quota_comparison.csv) · [跨世界富集](ads/dataset_comparison/closed_loop/risk_enrichment_across_worlds.csv) | 按测试世界和交付规模分列，勿用上级目录的旧 `risk_quota.csv` |
| 表 III · 场景保持与响应 | [深化验证](hierarchical_world_model/dataset_comparison/handover_deepening/) · [联合验证](hierarchical_world_model/dataset_comparison/handover_deepening/integrated/) · [外部对照](hierarchical_world_model/dataset_comparison/handover_deepening/external_npc/) | 事实误差按可评分窗口统计。exiD 为 23,665 / 23,703，inD 为 1,702 / 1,813。回放与全自主对照见[首轮同窗结果](hierarchical_world_model/dataset_comparison/conformal_handover/factual_accuracy.csv) |
| 表 IV · 环境对策略排序的影响 | [逐策略结局](hierarchical_world_model/dataset_comparison/handover_deepening/four_pillars/pillar4_planner_outcomes.csv) · [排序相关性](hierarchical_world_model/dataset_comparison/handover_deepening/four_pillars/pillar4_ranking_consistency.csv) | 在同一策略组内比较环境，保留并列和反转 |
| 表 V、S5 · 等预算失效发现 | [五套策略首轮](ads/dataset_comparison/closed_loop/discovery_alignment_run0_summary.csv) · [两域三轮](ads/dataset_comparison/closed_loop/discovery_exid_round_3round_summary.csv) · [失效构成](ads/dataset_comparison/closed_loop/search_diversity.csv) | 每次 450,000 物理步，首轮和三轮均值分报 |
| 表 V · 交还与选材 | [交还复验](ads/dataset_comparison/closed_loop/handback_intersection_summary.csv) · [选材容量](ads/dataset_comparison/closed_loop/natural_repair_capacity.csv) · [逐方案计数](ads/dataset_comparison/closed_loop/natural_repair_acceptance_outcomes.csv) | 在 `natural_repair_*` 表中按主方案 `minimal_k_star_natural` 取数 |
| 表 VI–VII、S6–S8 · 修复效果 | [实录范围内](ads/dataset_comparison/closed_loop/observed_support_sensitivity.csv) · [核心层配对统计](ads/dataset_comparison/closed_loop/paired_score_statistics.csv) · [跨世界配对统计](ads/dataset_comparison/closed_loop/cross_world_score_statistics.csv) | 五套策略全部报告。核心层长尾、自然各 5,000 个，跨世界每套 1,024 个。按 `pairs` 报有效配对数 |

**补充表 S7 的固定 32 例与 DP-B 对照**按 5,000 个核心场景复算。[多方案配对表](ads/dataset_comparison/closed_loop/natural_repair_acceptance_paired_effects.csv)含主方案与旧候选的同场比较。[DP-B](ads/highD/diffusion_planner/closed_loop/acceptance/DP-B/) 相对 Base 的结果需按[核心层读取逻辑](../ads/comparison/closed_loop_acceptance_report.py)对齐策略分片。上层 `acceptance_paired_effects.csv` 含扩展层，每种先验 7,500 个场景。

按研究问题查汇总表，按数据集查输入、权重与单次实验记录。实验设计和结论边界见[研究路线](../doc/RESEARCH.md)与[实验记录](../doc/EXPERIMENTS.md)，科研图及绘图脚本见[图件索引](../figures/README.md)。运行环境与全仓测试见[共享工具](../tools/README.md#核验与绘图)，外部依赖见[上游源码与工作区](../external_resources/README.md)。

## 从实现到结果

| 研究环节 | 实现 | 优先查阅的证据 |
| --- | --- | --- |
| 自然驾驶风险标定 | [轨迹与地图](../natural_dataset/README.md) · [事件提取与极值拟合](../process_dataset/README.md) | [整录像留出校准](evt/dataset_comparison/calibration.csv) · [交互构成](evt/dataset_comparison/interaction_counts.csv) |
| 长尾场景生成与风险控制 | [条件 Flow](../normalizing_flow/README.md) · [残差 Diffusion](../diffusion/README.md) | [同窗重建](diffusion/dataset_comparison/paired_reference_accuracy.csv) · [风险配额](ads/dataset_comparison/risk_quota/quota_comparison.csv) |
| 背景交通响应 | [分层交通世界](../hierarchical_world_model/README.md) · [HighwayEnv](../HighwayEnv/README.md) | [两跳移交与外部对照](hierarchical_world_model/dataset_comparison/handover_deepening/) |
| 失效发现与策略参数微调 | [ADS](../ads/README.md) · [五套策略与目录名](ads/README.md) | [等预算发现](ads/dataset_comparison/closed_loop/discovery_alignment_run0_summary.csv) · [选材容量](ads/dataset_comparison/closed_loop/natural_repair_capacity.csv) · [核心层配对](ads/dataset_comparison/closed_loop/paired_score_statistics.csv) · [跨世界配对](ads/dataset_comparison/closed_loop/cross_world_score_statistics.csv) |

论文制表使用原始数值，区分绝对率差（百分点）和相对变化（%）。[投稿统计与复核范围](ads/dataset_comparison/README.md#复核范围)列出可直接复算的九张表，以及原场景重跑所需的本地输入。

## 按数据集定位

| 研究阶段 | highD | exiD | rounD | inD |
| --- | --- | --- | --- | --- |
| 风险标定与事件 | [EVT](evt/highD/) · [独立验证](evt/highD/risk_validation/) | [EVT](evt/exiD/) | [EVT](evt/rounD/) | [EVT](evt/inD/) |
| 三阶段 Flow | [highD](normalizing_flow/highD/) | [exiD](normalizing_flow/exiD/) | [rounD](normalizing_flow/rounD/) | [inD](normalizing_flow/inD/) |
| 残差 Diffusion | [highD](diffusion/highD/) | [exiD](diffusion/exiD/) | [rounD](diffusion/rounD/) | [inD](diffusion/inD/) |
| 分层交通世界 | [highD](hierarchical_world_model/highD/) | [exiD](hierarchical_world_model/exiD/) | [rounD](hierarchical_world_model/rounD/) | [inD](hierarchical_world_model/inD/) |
| ADS 搜索与修复 | [CaRL](ads/highD/carl/closed_loop/) · [Diffusion Planner](ads/highD/diffusion_planner/closed_loop/) | [CaRL](ads/exiD/carl/closed_loop/) | [Flow-Planner](ads/rounD/flow_planner/closed_loop/) | [VectorPlanner](ads/inD/vector_planner/closed_loop/) |

## 目录与命名

- 分域结果使用 `results/<模块>/<数据集>/`。风险标定由 `process_dataset/` 生成，写入 `results/evt/`。`exid_ind/` 是匝道与交叉口共用的源码目录，产物分别归入 `exiD/` 和 `inD/`。
- 同口径汇总在各模块的 `dataset_comparison/`。ADS 在数据集下再按策略分目录，例如 [highD CaRL 的选材名单](ads/highD/carl/closed_loop/natural_repair/selection/roster.csv)。[统计口径](ads/dataset_comparison/README.md)区分当前核心层、固定 32 例对照与早期独立评价。
- 新结果优先复用已有目录，用文件名区分指标或实例。数据隔离、程序分批读写或冻结校验需要独立路径时才增设子目录。沿用数据集原始大小写，保留种子、录像编号、实例身份及既有冻结键。时间和修订写在说明内。路径解析见[共享工具](../tools/README.md)，命名规则见[清理规范](../doc/CLEAN.md)。

## 复核范围

原始轨迹、权重和大部分逐例批次按[版本库忽略规则](../.gitignore)保存在本地。冻结清单记录实验当时的身份。查看汇总表、从本地批次复算和重新仿真所需的输入各不相同，详见 [ADS 复核说明](../ads/README.md#复核)。

highD 的 [CaRL](ads/highD/carl/repair/independent/paper_evidence/README.md) 和 [Diffusion Planner](ads/highD/diffusion_planner/repair/paper_evidence/README.md) 保留配对逐帧 CSV。自然事件按片段编号关联本地 `evt/highD/natural_segments.csv` 与 `evt/highD/natural_risk_traces.npz`，受控干预轨迹在本地 `hierarchical_world_model/highD/bridge/intervention_traces.npz`。
