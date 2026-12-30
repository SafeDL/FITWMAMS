# exiD CaRL 基础适配与早期策略修复

当前主方案[选入 343 例](closed_loop/natural_repair/selection/roster.csv)，覆盖 41 个种子场景，[训练回执](closed_loop/natural_repair/training/minimal_k_star_natural/receipt.json)记录 250 次更新。[核心层统计](../../dataset_comparison/closed_loop/paired_score_statistics.csv)按 `group=exiD` 查阅。下文保留早期修复协议。

本实验沿用整录像划分（64 段 Train、14 段 Val、15 段 Test）、主种子 `20260926`、10 Hz CaRL 决策与冻结的 25 Hz HighwayEnv 路网执行器。三组共享观测、动作映射与执行器。修复仅通过权重部署。[权重与开发放行](repair/development/decision.json) · [冻结世界](../../../hierarchical_world_model/exiD/world_assets/frozen.json)

## Base 与搜索

CaRL 1,200 步权重从 5,600 个 Train 非尾部窗重建，三个登记检查点的字节均匹配。冻结权重在 128 个 Val 窗内有 9 例综合违规、7 例越界、2 例碰撞和 0 次软件回退。29 个符合自由流条件的主线窗的平均速度中位数为 27.29 m/s，位于匹配 Train 的 22.94–35.49 m/s。剩余三个弯匝道越界均发生于站点 4、录像 63 的窄弯。[冻结决定](base_admission/base_decision.json) · [准入逐窗结果](base_admission/val_outcomes.csv) · [Base 训练实现](../../../../ads/carl/exiD/base_training.py) · [独立重建核验](base_adaptation/standalone_rebuild.json)

主线自由流、汇入、驶出、入口匝道各 32 窗，综合违规分别为 3、0、3、3 例。录像 63 三辆实车的 450 个车身足迹均在路内，距边界最近为 0.116、0.410、0.443 m。历史暴露清单由 939 个来源重建 27,064 对身份。[匝道逐帧几何](base_admission/entrance_geometry.csv) · [Val 执行动作](base_admission/val_decisions.csv) · [隔离收据](base_admission/historical_exclusions_receipt.json)

三次自适应搜索各登记 70 个初始种子场景，实耗各 450,000 个物理步。1,350,000 步包括 369,818 个背景资格步、166,220 个 Base 执行步、813,962 个应对搜索与复验步。去重得到 539 个已验证案例，其中 111 个碰撞，达到两个原定材料阈值。入训 500 个案例保留全部 111 个碰撞，分为前向 47、后向 40、侧向 24。479 个案例验证双向，21 个案例验证单向，共 979 个监督方向。单向案例的已验证应对为清空方向，18 个案例的 Base 首次接触为后向。对所有已入训方向检查了 1,958 个实际原生动作及 4,895 个物理步指令，归一化转向动作饱和次数为零。[历史等预算对比](../../dataset_comparison/four_domain_equal_budget.csv) · [材料清单](repair/materials.json) · 本地动作核验 `repair/materials/executed_action_audit.json`

## 对称修复的开发结果

[开发面板](repair/development_cohort.json)包含长尾和常规各 448 个场景。三组的逐窗结果保存在 [Base](repair/development/Base.csv)、[Natural-Keep-Only](repair/development/Natural-Keep-Only.csv) 和 [Pure-Weight Tail-Repaired](repair/development/Pure-Weight%20Tail-Repaired.csv) 中。[复核入口](../../../../ads/carl/exiD/highway_panel.py)核对[配对报告](repair/development/paired_results.json)、场景身份与当前清单，再用执行时的输入和世界清单摘要核对逐行协议。两份原始清单见 Git 提交 `ed744a0`。

Natural-Keep-Only 与 Pure-Weight Tail-Repaired 从同一 Base 出发，各更新 250 次，使用相同保持流、学习率曲线、教师 KL 和梯度投影。保持流包含 256 个原生 nuPlan 回放窗、exiD Train 实录样本及 563 个经 Base 成功验证的常规生成实例。尾部监督在共享干预前缀后使用实际执行的两次原生动作和五步物理状态，结合经复验的让行或清空响应。两组推理时使用相同的 CaRL 原生策略和动作转换。[训练协议](repair/paired_training.json) · [保持池](repair/keep_candidates.json) · [物理步对齐](repair/execution_alignment.json) · [优化与监控核验](repair/optimizer_audit.json)

| 开发层 | 终点 | Base | Natural-Keep-Only | Tail-Repaired | 相对 Base 消除 / 新增 |
| --- | --- | ---: | ---: | ---: | ---: |
| 长尾，448 对 | 综合违规 | 162 | 160 | 135 | 30 / 3 |
| 长尾，448 对 | 碰撞 | 83 | 81 | 78 | 6 / 1 |
| 长尾，448 对 | 越界 | 80 | 79 | 58 | 25 / 3 |
| 常规，448 对 | 综合违规 | 37 | 39 | 34 | 8 / 5 |
| 常规，448 对 | 碰撞 | 11 | 11 | 10 | 3 / 2 |
| 常规，448 对 | 越界 | 26 | 28 | 24 | 5 / 3 |

Tail-Repaired 相对 Base 在常规共同安全窗的平均进度增加 0.386 m，窗内均速增加 0.067 m/s。另取互斥的 128 个 Val 常规窗，从同一起点外推 1.5 s 的平均 ADE 为 0.219、0.217、0.226 m（三组依表列顺序）。按事实观测逐决策重建的 ADE 分别为 0.344、0.329、0.349 m。长尾综合违规下降主要来自越界减少，前向与侧向碰撞也减少，后向碰撞持平。0.8 s 内接触在相同的 21 个长尾窗和 3 个常规窗发生。开发证据满足定性放行条件，直接冻结首次训练产物。[配对统计](repair/development/paired_results.json) · [共同安全进度](repair/development/common_safe_motion.csv) · [机动与邻车分层](repair/development/interaction_by_target_context.csv) · [单起点 ADE](repair/development/origin_action_ade.json) · [放行决定](repair/development/decision.json)

源表给出 Tail-Repaired 相对各对照组的事件率差，单位为百分点。双侧 95% 保守精确配对区间随数值表提供。每个生成物理实例作为一个配对单位，采用双侧精确 McNemar 检验。[绘图数值及区间](repair/development/paired_figure_values.csv)

## 冻结独立评价

历史只读收据固化了 939 项来源的 27,064 个种子场景与随机流配对。封存把它们与本轮所有搜索账本的物理身份、纠正、保持、留出 Val 和三组开发身份合并排除。开发效应经折减后，计划区间内没有一个样本量使所列全部终点同时达到 85% 功效，使用计划允许的最大规模，每层 5,000 对。留出录像按 15 段 Test 的全部 23,703 个可执行槽位进行冻结回归，与已登记开发身份的重叠为零。[历史排除快照](base_admission/historical_exclusions_receipt.json) · [样本量与冻结权重](repair/development/frozen_weights.json) · [留出录像清单](independent/recorded_roster_check.json) · [独立评价目录](independent/)

三组共执行并核验 101,109 个策略窗。相对 Base 的综合违规在长尾、常规与留出录像中分别减少 208、68 和 360 例，配对率差分别为 −4.16、−1.36 和 −1.52 个百分点。常规生成场景的碰撞增加 5 例，95% 区间包含零。按综合违规主终点接纳微调策略。[独立终测报告](independent/README.md) · [全量核验](independent/completion_audit.json)

[封存校验](independent/seal_verification.json)与[权重位置](repair/weight_locations.json)记录本批历史策略身份。现有微调与复核范围见 [ADS 入口](../../../../ads/README.md)。

## 训练种子稳定性

从相同 Base 出发，沿用 `500` 案例、`979` 方向的冻结材料池，以 `20260927` 和 `20260928` 分别进行 `250` 步策略参数微调。两次训练分别抽取修复、生成保持和原生保持批次，并随机调整已封存录像保持批次的顺序。两个权重均在同一独立面板重跑全部 `5,000` 长尾与 `5,000` 常规实例，种子场景和外生随机流逐窗与原评价配对。主结果仍以预先放行的 `20260926` 权重报告。[评价协议](repair/seed_stability/evaluation_protocol.json) · [评价回执](repair/seed_stability/evaluation_receipt.json)

[种子 20260927](repair/seed_stability/20260927/outcomes.csv)和[种子 20260928](repair/seed_stability/20260928/outcomes.csv)各保留 10,000 行合并结果。每组 32 个分片按实例排序后可逐字节复原对应结果表，已清理分片和分片回执。评价回执中的两张结果表摘要均可核验。协议摘要与当前文件不符，原始协议与回执的对应关系可在 Git 提交 `ed744a05` 核对。

| 生成面板 | `20260926` 降幅 | `20260927` 降幅 | `20260928` 降幅 | 平均降幅 | 极差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 长尾 | 4.16 pp | 4.08 pp | 4.58 pp | 4.27 pp | 0.50 pp |
| 常规 | 1.36 pp | 1.20 pp | 1.40 pp | 1.32 pp | 0.20 pp |

三个种子的综合违规率差在两层的双侧 95% 配对区间均低于零。长尾碰撞减少 `36–42` 例，常规碰撞增加 `4–5` 例且配对区间均包含零。各种子的常规共同安全窗平均进度增加 `0.37–0.91 m`。极差描述同一封存面板上的训练种子波动。[逐种子综合违规、分项和进度](repair/seed_stability/paired_by_seed.csv) · [跨种子汇总](repair/seed_stability/violation_reduction.csv)

## 等预算配对搜索

统一使用冻结 CaRL 1,200 步 Base、每轮同一组 70 个初筛种子场景和对应种子。均匀子集与成本感知自适应各运行三轮，每组每轮实耗 450,000 个物理步。三轮合计，均匀子集获得 622 个去重复验输出和 68 个碰撞案例，自适应获得 539 个和 111 个。每轮自适应搜索均覆盖更多种子场景，最大单种子占比的均值从 35.69% 降至 15.16%。五尺度覆盖随重复及尺度变化，1 m 平均覆盖从 101.33 降至 92.33。自适应的优势集中在碰撞发现和独立种子覆盖。[四域逐轮统计](../../dataset_comparison/four_domain_equal_budget.csv)
