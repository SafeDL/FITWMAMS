# 科研图与数值来源

本目录含 28 张主实验图和 44 张诊断图，均为 300 dpi PNG。论文表格直接从下列源表取数，在论文中排版。图中的颜色、长度与取整标注仅供比较。图中不拼接数据表。版式与图例遵循[绘图规范](../doc/INVARIANTS.md)，路径与字体设置见[共享工具](../tools/README.md)。

| 研究问题 | 图件 | 数值来源 | 绘图入口 |
| --- | --- | --- | --- |
| 合规检查后能否控制风险分布 | [风险分级与配额，6 张](ads/dataset_comparison/risk_quota/) | [站点标准化、配额与同初态对照](../results/ads/dataset_comparison/risk_quota/) | [quota_figures.py](../ads/comparison/quota_figures.py) |
| 何时移交、如何接管 | [定向共形移交，5 张](hierarchical_world_model/dataset_comparison/conformal_handover/) · [风格接管，3 张](hierarchical_world_model/dataset_comparison/style_takeover/) | [移交](../results/hierarchical_world_model/dataset_comparison/conformal_handover/) · [接管](../results/hierarchical_world_model/dataset_comparison/style_takeover/) | [conformal_style_figures.py](../hierarchical_world_model/comparison/conformal_style_figures.py) |
| 两跳传播、续演精度与策略排序 | [交通世界验证，6 张](hierarchical_world_model/dataset_comparison/handover_deepening/) | [覆盖与外部对照](../results/hierarchical_world_model/dataset_comparison/handover_deepening/) | [deepening_figures.py](../hierarchical_world_model/comparison/deepening_figures.py) |
| 固定 32 例的选材对照 | [发现与供材](ads/dataset_comparison/closed_loop/discovery_and_supply_curation.png) · [配对结果](ads/dataset_comparison/closed_loop/acceptance_orthogonal_safety.png) · [分层](ads/dataset_comparison/closed_loop/acceptance_risk_causal_matrix.png) · [跨世界](ads/dataset_comparison/closed_loop/cross_world_robustness.png) | [每层 7,500 个场景](../results/ads/dataset_comparison/closed_loop/acceptance_paired_effects.csv) | [closed_loop_figures.py](../ads/comparison/closed_loop_figures.py) |
| 覆盖增益归零选材与多步微调 | [等预算发现](ads/dataset_comparison/closed_loop/natural_repair_discovery_run0.png) · [核心层](ads/dataset_comparison/closed_loop/natural_repair_acceptance_core.png) · [分层](ads/dataset_comparison/closed_loop/natural_repair_strata_12cell.png) · [跨世界](ads/dataset_comparison/closed_loop/natural_repair_cross_world.png) | [作图源表](../results/ads/dataset_comparison/closed_loop/natural_repair_acceptance_paired_effects.csv) · [核心层投稿统计](../results/ads/dataset_comparison/closed_loop/paired_score_statistics.csv) · [跨世界投稿统计](../results/ads/dataset_comparison/closed_loop/cross_world_score_statistics.csv) | [natural_repair_figures.py](../ads/comparison/natural_repair_figures.py) |

## 目录与重绘

分域图保存在 `figures/<模块>/<数据集>/`，跨域图保存在 `figures/<模块>/dataset_comparison/<研究任务>/` 或相应的 `dataset_comparison/` 下。图名概括研究量与对比范围，配套数据见[结果索引](../results/README.md)。

在仓库根目录激活 `tread` 后，按上表脚本的模块名执行。例如 `python -m ads.comparison.natural_repair_figures` 读取已有统计表，重绘等预算发现、核心层、分层和跨世界四张图。重绘会写入 PNG，核对数值时直接查阅源表即可。

## 读图与取数

- **同初态覆盖**　[构成图](ads/dataset_comparison/risk_quota/conditional_knots.png)每行有 64 个初态，每个初态采样 32 次。颜色表示在观测支持内到达的不同风险带数。两种方法在各域覆盖至少两个带的初态数相同，rounD、inD 覆盖两个和三个带的构成有差异。精确计数见[初态明细汇总](../results/ads/dataset_comparison/risk_quota/conditional_knots.csv)。
- **配额**　[交付图](ads/dataset_comparison/risk_quota/quota_delivery.png)分别显示平均参考风险和相对违规率。[等费用图](ads/dataset_comparison/risk_quota/quota_yield.png)用同域、同策略、同规模的自由采样作为分母。失效与可避免失效分别取[配额源表](../results/ads/dataset_comparison/risk_quota/quota_comparison.csv)的 `equal_failures` 和 `equal_qualified`，共用以 1 为中心的色标。
- **排序一致性**　[四种交通世界](hierarchical_world_model/dataset_comparison/handover_deepening/pillar4_ranking_consistency.png)按违规率排序。下三角为 Kendall τ，上三角为 Spearman ρ，灰色对角线省去自身比较。图中 n 是[排序源表](../results/hierarchical_world_model/dataset_comparison/handover_deepening/four_pillars/pillar4_ranking_consistency.csv)登记的检查点数，独立性需结合[逐策略结果](../results/hierarchical_world_model/dataset_comparison/handover_deepening/four_pillars/pillar4_planner_outcomes.csv)核对。
- **发现与供材**　固定 32 例的图分别取[开发搜索](../results/ads/dataset_comparison/closed_loop/discovery_development_summary.csv)、[exiD 交还试验](../results/ads/dataset_comparison/closed_loop/handback_pilot_summary.csv)和[选材容量](../results/ads/dataset_comparison/closed_loop/supply_capacity.csv)。另一组的[等预算发现](../results/ads/dataset_comparison/closed_loop/discovery_alignment_run0_summary.csv)每种方法仅取一次运行，各 450,000 物理步。exiD 和 rounD 的方法组与对照随机源不同，[三次均值](../results/ads/dataset_comparison/closed_loop/discovery_exid_round_3round_summary.csv)单列。
- **配对效应**　固定 32 例图中的 Full、1 step、4 steps、Min. 依次为均匀选材下的全程教师、固定一步、固定四步和最短指导，Ours 为分层凹选材加最短指导。变化量以百分点计，负值表示违规减少，斜纹表示无有效配对。分层图的 B3 含外推和超出拟合支持的场景，详见[风险映射](../results/ads/dataset_comparison/README.md#等预算发现与策略参数微调)。
- **核心层与跨世界**　[核心层](ads/dataset_comparison/closed_loop/natural_repair_acceptance_core.png)对照 Base 和仅保持训练。固定一步、全程教师等对照、原协议保守区间及缺失配对敏感性见[完整配对表](../results/ads/dataset_comparison/closed_loop/natural_repair_acceptance_paired_effects.csv)。[跨世界图](ads/dataset_comparison/closed_loop/natural_repair_cross_world.png)左右分别表示相对 Base 消除与新增的违规占有效配对的比例，净变化为右减左。分母和原始计数见[跨世界配对表](../results/ads/dataset_comparison/closed_loop/natural_repair_cross_world_paired_effects.csv)。论文区间采用[投稿统计中的 Tango 评分区间](../results/ads/dataset_comparison/README.md#复核范围)。
- **长尾联合分层**　[逐格数据](../results/ads/dataset_comparison/closed_loop/strata_12cell_table.csv)按 3 个风险区间和 4 类交互结构分组，60 格中 8 格有效配对少于 20 对，图中以斜线标出。交互标签取决于闭环执行，解释 rounD 的结果时同时查阅[执行前风险分解](../results/ads/dataset_comparison/closed_loop/round_b1_risk_decomposition.csv)和[社会交互分层敏感性](../results/ads/dataset_comparison/closed_loop/round_b1_social_sensitivity.csv)。

## 数据与生成模型诊断

highD 的 [EVT 可靠性](evt/highD/evt_reliability.png)及[联合先验可靠性](evt/highD/joint_prior_reliability.png)直接放在同域图件目录。校准、重采样、准入统计见[可靠性源表](../results/evt/highD/risk_validation/README.md)。

[自然驾驶极值标定](evt/) · [条件 Flow](normalizing_flow/) · [残差 Diffusion](diffusion/) · [四域同窗重建](diffusion/dataset_comparison/paired_reference_accuracy.png)

## 历史回放记录索引

历史回放仅保留索引和部分逐帧数据。可查阅 [55 部配对回放](../results/ads/dataset_comparison/paired_replays.csv)、[3 部 highD 挑战回放](../results/ads/highD/challenge/replication/replays.csv)与 [1 部 exiD 控制权交还示范](../results/ads/exiD/carl/handback/handback_playback.csv)。核心层统计见[配对效应表](../results/ads/dataset_comparison/closed_loop/natural_repair_acceptance_paired_effects.csv)。
