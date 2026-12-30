# 长尾测试框架补充实验计划（盲审驱动与工程融合版）

**状态：全部为计划，尚未启动。** 本计划基于 2026-12-30 23:38 版 [中文初稿+v9.docx](../manuscript/中文初稿+v9.docx) 与 [补充材料](../manuscript/中文初稿+v9+补充材料.docx) 的三人隔离盲审结果重构，并融合原版可执行工程协议细节。已由本轮文稿修订直接闭环的纯文字/已有常量说明项，以及经源表核查确认无误的 `AUD-01`（`highD` 筛查通过 `7,500` 例互斥划分为实录支持内 `B1=3,389 / B2=2,168 / B3=1,537` 共 `7,094` 例，独立于超 `m_obs` 的 `406 = 259 + 147` 例），均已移除。所有实验均在既有封存 M1/M2/冻结 ADS 底座上开展，不推翻三段闭环框架，不重训全套基础模型。

硬件估算基准为本地 **NVIDIA GeForce RTX 4090 D（24 GB）**，参照既有 [效率汇总](../results/ads/dataset_comparison/closed_loop/efficiency_summary.csv) 与训练回执（`highD CaRL 6.33 s`、`exiD CaRL 17.44 s`、`inD VP 21.57 s`、`highD DP 30.82 s`、`rounD FP 362.14 s`、`rounD keep_verify 243.18 s`）。

## 总览与优先级矩阵

| 编号 | 优先级 | 对应盲审缺陷 | 科学问题 | 拟新增核心工作 | RTX 4090 D 预估耗时 |
| --- | --- | --- | --- | --- | --- |
| **Exp-1** | **P0 首投必补** | `R1-M3`, `R2-M1/M4`, `R3-M2`, `AUD-05` | `exiD` 验证集重选覆盖水平后表现如何？定向共形与 `G_arr` 能检出多少真冲突？ | `exiD` `99%` vs `95%` 嵌套复核、四组件消融、25 Hz 稠密覆盖、`G_arr` 与受控冲突 recall | ~2–4 h |
| **Exp-2** | **P0 首投必补** | `R1-M7`, `R2-M8/M9`, `R3-M4` | 匹配 `Keep`、`DP-B` 与多训练种子下，策略修复净收益是否稳定？ | `rounD` 既有 `keep_verify` 全量评测 + `DP-B` `Keep` 对照 + 5/3 独立训练种子 | ~4–8 h |
| **Exp-3** | **P0 首投必补** | `R2-M11`, `R1-M7`, `R3-M4`, `AUD-09` | 剔除超出实录上限/拟合端点的训练示范后，`highD CaRL` 改善是否仍成立？ | 五组超支持剔除重训（含整种子家族剔除）× 多训练种子 | ~1–2 h |
| **Exp-4** | **P0 首投必补** | `R1-M4`, `R2-M5` | 式 (13) 的成本归一化、可避免性反馈与新颖性奖励各自贡献几何？（升级原 Exp-1） | 6 组正交消融 + 目标匹配 `CEM` 变体（三策略 × 3 轮） | ~4–8 h |
| **Exp-5** | **P0 首投必补** | `R1-M4`, `R2-M5` | 等物理步搜索优势能否跨越随机轮次复现？（升级原 Exp-2） | 五套策略 3 轮对齐 + `exiD/rounD` 扩至 10 轮配对（公开逐轮表） | ~6–12 h |
| **Exp-6** | **P1 显著提分** | `R1-M1`（原创性核心） | M1/M2/M3 各环节替换后，最终留出场景策略修复收益是否下降？（升级原 Exp-3） | `CEM` vs `adaptive` 同源供材贯通修复 + M1/M2 端到端替换对照 | ~8–16 h |
| **Exp-7** | **P1 显著提分** | `R1-M2`, `R2-M2`, `R3-M5` | 风险标尺跨轨迹/槽位是否可比？条件流相对 `GMM-8` 与 EVT 相对经验分位有何下游优势？ | 同窗三轨迹/槽位重评、`1/n` vs `max`、EVT vs 经验分位、条件 `GMM-8` 同接口下游对照 | ~2–4 h |
| **Exp-8** | **P1 显著提分** | `R1-M5/M6/M8`, `R2-M6/M7/M8/M13` | `Q` 复验是否依赖替代动作库？覆盖选材是否优于同容量随机？如何缓解 `rounD` 越界？ | 扩大动作库/异随机抽检 `Q` 与 820 耗尽集；`K=32..K_d*` 选材与长度正交对照；`rounD` 越界约束试探 | ~4–9 h |
| **Exp-9** | **P1 显著提分** | `R2-M12`, `R1-m8`, `R3-m7`, `R2-m9` | 补齐外部接管对照与真实部署代价后，M2 与修复策略是否仍具实用优势？（升级原 Exp-4 计时） | `Diffusion-NPC` 扩四域对齐 JSD、`e_soc` 让行 Brier/校准、同批处理耗时比、`batch=1` 延迟/显存 | ~2–5 h |
| **Exp-10** | **P2 返修预案** | `R2-M1`, `R2 §7.5`, `R3-M4` | 非直道单域结果反映拓扑效应还是策略架构效应？全新冻结随机流盲测是否复现？ | `exiD` 或 `rounD` 增配第二套兼容 ADS + 全套冻结参数全新随机流盲测池 | ~10–24 h |

---

## 共用协议与搜索计量口径

1. **运行环境与隔离核查**：从仓库根目录激活 `conda activate tread`。正式运行前记录代码版本、工作区差异、输入权重、场景名单与随机流，冻结评价指标、阈值、比较组与预算。主种子固定为 `20260926`。严禁按 `Test` 表现选参、增轮、换指标或排除不利结果。正式取数遵循 [白名单](INVARIANTS.md#7-论文正式实验白名单与历史数据禁用范围) 与 [取数索引](../results/README.md)。新结果写入各自独立子目录，严禁覆盖封存分片、权重或汇总表；开跑前为新增实现补充隔离、计费、配对和调度测试。
2. **在线搜索预算与计费契约**：统一使用定向共形反事实移交交通世界、冻结原始 ADS、关闭外部安全护盾（`shield=False`）、25 Hz 物理仿真，每种方法每套策略每轮上限 `450,000` 物理步。准入、背景、ADS 执行和替代动作复验按既有计费协议逐项核销，连同拒绝、截尾、候选耗尽及未用预算一并报告；复验未完成者不计入 `Q`。
3. **搜索配对与指标定义**：按域、策略、轮号和公共随机数配对（相同先验核对共享初始提议前缀，不同先验保留各自派生流），核验各轮身份与保留集、评价集、历史排除集的交集并区分同轮共享与跨轮重叠。
   - **行为去重有效失效 `F`**：记录原始次数、行为去重数、独立种子数及最大单种子占比 `failure_max_share`；实录上限以内（`F_obs`）和超出范围（`F_extrap`、`F_beyond_fit`）分列，保留全部已消耗预算。
   - **可避免失效 `Q`**：仅计同实例双次替代行为复验通过的去重案例，报告 `qualified_distinct` 与 `Q/F`（`F=0` 时通过率记缺失）。
   - **覆盖与重复性**：联合报告 `Q` 的 `0.5 / 1 / 2 / 4 m` 代表轨迹数、12 格占用数和有序覆盖效用，另列 `F` 的覆盖与集中度，**严禁将 `failure_max_share` 标为 `Q` 的占比**。列出各轮原值、同轮差值、三轮（或十轮）均值和范围；相对增幅用两组均值差除以对照均值（分母为零只报绝对差）。四个几何尺度来自同批轨迹，不能视作四次独立重复。
4. **统计与回归验证口径**：所有策略修复配对比较报告有效对数 `pairs`、消除/新增计数、绝对差（`pp`）、相对变化（`%`）、Tango (1998) `95%/99%` 区间、Newcombe–Wilson 配对区间与双侧精确 McNemar `p` 值；确认性多重检验预先划定检验族（如 20 项 Holm `α=0.01`），分项终点标明探索性地位。实验完成后运行 `python -m ads.comparison.submission_audit --verify` 核对原有九表无损，另行从新增逐例记录复算新表。

---

## 前置零仿真只读复算（开跑前完成，不计仿真耗时）

以下四项须从本地封存逐例分片只读补算，不改动已有权重或源表（已完成核查的 `highD B3` 互斥划分、`exiD p=2%` GPD 分支规则、`461/109/508/242` 交集、`rounD 40/37` 下界、`17/20` 最坏界、`DP-B` 损失与总步数说明均已在 `v9.docx` 正文中直接闭环）：

1. **完整结局转移矩阵与背景无效四格表**：基于核心 `5,000+5,000` 逐例分片输出四格转移矩阵（安全 / 仅碰撞 / 仅越界 / 双发生），以及单方有效、双方有效、双方无效四格计数（闭合 `R1-M8`、`R2-M10`、`R2-M13`）。
2. **`表 VII(b)` 跨环境共同有效统一分母对照**：在三套正式交通世界（定向共形移交、类 LitSim 确定性移交、全程自主背景交通）均有效的同一批场景上重算配对差，与各自环境内有效配对并列（闭合 `R2-M10`）。
3. **定向共形下同长尾池 `B1/B1'/B2/B3` 分层暴露与逐站四格表**：在固定定向共形移交世界内补齐同长尾池档间比较及多地点逐站权重/事件表，剥离先验变化与交通世界变化（闭合 `R2-M3`）。
4. **搜索端严格观测支持内 `C_ε(Q)` 与 `F(σ_Q)`**：从既有逐轮轨迹剔除超过 `m_obs` 的候选后重新计算多尺度代表数与效用，保留实际产生超支持候选的物理步开销（闭合 `AUD-09`、`R2-M11`）。

---

## P0 首投必补阻塞项

### Exp-1　`exiD` 校准水平重选、定向共形消融与受控冲突检出率验证

- **对应缺陷**：`R1-M3`（Blocking）、`R2-M1`（Blocking）、`R2-M4`（Blocking）、`R3-M2`（Blocking）、`AUD-05`。
- **代码入口**：[deepening_upgrades.py](../hierarchical_world_model/comparison/deepening_upgrades.py)、[deepening_final.py](../hierarchical_world_model/comparison/deepening_final.py)、[conformal_evaluation.py](../hierarchical_world_model/comparison/conformal_evaluation.py)、[curved_calibration.py](../hierarchical_world_model/exid_ind/curved_calibration.py)。
- **科学问题与对照设计**：
  1. **剥离 `exiD` 测试集反馈**：将 `exiD` 历史首轮单尺度测试集明确归为开发诊断，仅用 `Train/Val` 录像级嵌套交叉验证重新选择名义覆盖水平，并在冻结后补报 `exiD` **统一 `99%`** 与 **`95%`** 两档下**全向基线、单尺度定向、双尺度+曲率分层完整方法**的同水平对齐表。
  2. **四组件消融与稠密步/到达时间覆盖**：在既有预测器上分别比较全局全向、未收缩曲率分层全向、全局定向、未收缩曲率分层定向、收缩曲率分层定向（完整）。按**整录像/轨迹块聚类**报告 `8` 节点净距覆盖、`25 Hz` 稠密物理步净距覆盖、式 (S1) 到达时间区间经验覆盖及各曲率层/尾区条件覆盖。
  3. **受控冲突事件检出与反例检验**：构建含切入、制动、汇入、交叉冲突、级联追尾与五类反例（预测分支冲突减轻 `m0=-0.50, m1=-0.10`、双接触、均值不变仅不确定度扩张、临界擦边、多源并发）的受控集，报告事件级 `precision`、`recall`、漏检率、触发提前量及触发后最大减速度，并统计式 (10) 各子分支独立与联合触发次数。
- **拟输出目录**：`results/hierarchical_world_model/dataset_comparison/handover_deepening/conformal_audit/`。

### Exp-2　匹配 `Keep` 评估、`DP-B` 归因与多训练种子稳定性

- **对应缺陷**：`R1-M7`、`R2-M8`（Blocking）、`R2-M9`（Blocking）、`R3-M4`。
- **代码入口**：[natural_repair_training.py](../ads/comparison/natural_repair_training.py)、[natural_repair_eval.py](../ads/comparison/natural_repair_eval.py)、[brake_trial.py](../ads/comparison/highD/brake_trial.py)、既有权重 [keep_verify/weights.pth](../results/ads/rounD/flow_planner/closed_loop/natural_repair/training/keep_verify/weights.pth)。
- **科学问题与对照设计**：
  1. **`rounD` 完整 400 步零纠错匹配 `Keep` 评估**：直接复用已训练完成的 `keep_verify/weights.pth`（`243.18 s`，从 `Keep†` 重置 `conditional_repair` 模块并零纠错追加 400 步），在完整 `5,000` 长尾 + `5,000` 自然核心池上补齐与修复组的配对评测。
  2. **`DP-B` 匹配 `Keep` 对照与分项分解**：按 `brake_trial.py` 相同单侧执行限幅对齐损失与 `32` 步更新配置，补跑零纠错 `DP-B Keep` 权重并在相同 `5,000+5,000` 池与 `Base`、统一 `DP` 配对，报告碰撞、越界、进度、停滞以及训练耗时与显存。
  3. **多独立训练种子微调与检查点敏感性**：登记 4 个新派生种子，连同主种子 `20260926` 构成 `highD CaRL`、`highD DP`、`exiD CaRL`、`inD VP` 各 **5 种子**（含匹配 `Keep`），`rounD FP`（单次 `362 s`）**3 种子**（含 `keep_verify`）。种子内固定示范、保持流、步数与评测池，仅改变训练随机性；同时报告末次检查点与开发集最优检查点敏感性，采用尊重“种子 × 场景”交叉结构的分层摘要（逐种子原值、均值/中位数、最差种子、改善比例）。
- **拟输出目录**：`results/ads/dataset_comparison/closed_loop/repair_stability/`。

### Exp-3　`highD CaRL` 超支持训练示范剔除五组重训

- **对应缺陷**：`R2-M11`（Blocking）、`R1-M7`、`R3-M4`、`AUD-09`。
- **代码入口**：[natural_repair_selection.py](../ads/comparison/natural_repair_selection.py)、[natural_repair_training.py](../ads/comparison/natural_repair_training.py)、[natural_repair_eval.py](../ads/comparison/natural_repair_eval.py)、示范名单 [roster.csv](../results/ads/highD/carl/closed_loop/natural_repair/selection/roster.csv)。
- **对照设计**（全部在 `highD CaRL` 上统一配方与 5 个训练种子，同报完整 `5,000+5,000` 池与严格观测支持内子池）：`full_348`（原全部 348 条）、`drop_beyond_fit`（剔除 `R_SEI ≥ e_ξ` 的 36 条）、`drop_above_mobs`（剔除全部 `R_SEI > m_obs`）、`drop_oos_seed_family`（整家族剔除贡献上述 36 条的单一种子 `root_id`）、`matched_count_in_support`（按原贪心序从支持内重选等量样本控制容量）。
- **拟输出目录**：`results/ads/dataset_comparison/closed_loop/oos_training_sensitivity/`。

### Exp-4　在线失效搜索 6 组正交消融与目标匹配 `CEM` 对照（升级原 Exp-1）

- **对应缺陷**：`R1-M4`（Blocking）、`R2-M5`（Blocking）。
- **代码入口**：[terminal_operator_allocation.py](../ads/failure_search/terminal_operator_allocation.py)、[discovery_allocation.py](../ads/comparison/discovery_allocation.py)、[discovery_alignment.py](../ads/comparison/discovery_alignment.py)。
- **对照设计**（`highD CaRL`、`exiD CaRL`、`rounD FP` 三策略 × 每组 3 轮，统一 `450,000` 物理步预算、相同候选表示、初始先验、父代池、新种子下限、联合扰动概率 `ρ=0.20`、平滑滑窗 `32`、均匀探索 `ε=0.15` 与复验器；合计 63 场、约 `2,835 万`物理步，使用隔离入口注入调度规则而不改动封存实现）：

| 组别 | 单位步成本归一化 | 可避免性反馈 | 新颖性奖励 | 预设科学问题 |
| --- | :---: | :---: | :---: | --- |
| `uniform_op` | 否 | 否 | 否 | 自适应算子调度的必要性（其余 `0.80` 均分） |
| `fail_reward_only` | 否 | 否（用 `F`） | 否 | 无复验反馈时的收益调度 |
| `avoidable_only` | 否 | 是（用 `Q`） | 否 | 将复验前置为在线反馈的贡献 |
| `cost_aware_no_nov` | 是 | 是 | 否 | 真实物理步成本归一化的独立作用 |
| `novelty_no_cost` | 否 | 是 | 是 | 新颖性奖励的独立作用 |
| `adaptive_full` | 是 | 是 | 是 | 复现完整方法总差异 |
| `cem_novelty_matched` | — | 是 | 是 | 相同覆盖目标下相对 `CEM` 的算法增益 |

- **必报字段**：逐轮每批选前概率、各算子尝试数/物理步/新增 `F, Q`、去重与复验分离计数、全局最远点 `C_ε(Q)`（`0.5/1/2/4 m`）与 `F(σ_Q)`、以及随物理步增长的覆盖曲线与墙钟时间。
- **拟输出目录**：`results/ads/dataset_comparison/closed_loop/search_orthogonal_ablation/`。

### Exp-5　五套 ADS 等步搜索多轮配对扩展（升级原 Exp-2）

- **对应缺陷**：`R1-M4`（Blocking）、`R2-M5`（Blocking）。
- **代码入口**：[discovery_alignment.py](../ads/comparison/discovery_alignment.py)（原脚本固定 `RUN=0`，新增轮次使用独立入口避免覆盖首轮）、[discovery_exid_round_3round_summary.csv](../results/ads/dataset_comparison/closed_loop/discovery_exid_round_3round_summary.csv)、[supply_isolation.csv](../results/ads/dataset_comparison/closed_loop/supply_isolation.csv)。
- **既有公共随机流对齐表**（逐场核验 `supply/discovery/{0,1,2}/` 回执、权重与隔离清单后方可复用，每少复用一场增加 45 万步）：

| 策略 | `run 0` | `run 1` | `run 2` |
| --- | ---: | ---: | ---: |
| `highD CaRL`、`highD DP` | `3458171278` | `187975774` | `1011855741` |
| `inD VectorPlanner` | `1677358350` | `681603813` | `733737471` |

- **设计方案**：
  1. 四个基础方法固定为 `natural_clearance`、`tail_prior`、`cem`、`adaptive_default`（每轮 `450,000` 物理步，另可选配 1 组适配黑盒证伪基线），先补齐 `highD CaRL / highD DP / inD VP` 第 1、2 轮三基线对齐（新增 18–24 场，约 `810–1,080 万`步），使五套策略全部具备 3 轮同源配对（保留开发与供材两种来源标识）；
  2. 在产生核心正面覆盖结论的 **`exiD CaRL` 与 `rounD FP`** 上，将 `cem`、`cem_novelty_matched` 与 `adaptive_default` 由 3 轮扩展至 **10 轮公共随机数配对**（新增 `2 × 7 × 2 = 28` 场、约 `1,260 万`步），显著提升轮级精确符号检验与配对区间功效；
  3. 明确记录自适应随机流分叉处理，公开**逐轮** `F_fail`、`Q`、支持内 `F_obs/Q_obs`、种子数、`failure_max_share`、全局 `C_ε(Q)` 与墙钟开销。
- **拟输出目录**：`results/ads/dataset_comparison/closed_loop/discovery_multirun_alignment/`。

---

## P1 显著提分项

### Exp-6　三段闭环端到端增量贯通实验（升级原 Exp-3）

- **对应缺陷**：`R1-M1`（Blocking，决定全文能否跨越“系统集成”质疑）。
- **代码入口**：[closed_loop_supply.py](../ads/comparison/closed_loop_supply.py)、[handback_supply.py](../ads/comparison/handback_supply.py)、[natural_repair_selection.py](../ads/comparison/natural_repair_selection.py)、[natural_repair_training.py](../ads/comparison/natural_repair_training.py)。
- **设计方案**（在 `highD CaRL`、`exiD CaRL`、`rounD FP` 上固定下游交还规则与**单例精炼上限 `16,688` 步**、相同损失、更新步数、初始化、保持流、主种子与 `5,000+5,000` 核心评价池，逐一替换三段模块）：

| 端到端变体 | M1 场景输入 | M2 背景交通 | M3 在线搜索 | 回答的问题 |
| --- | --- | --- | --- | --- |
| `E2E-Full` | 本文分档+配额 | 定向共形两跳 | `adaptive_default` | 完整闭环基线 |
| `E2E-M1-Free` | 自由长尾采样/经验分位 | 定向共形两跳 | `adaptive_default` | M1 风险配额对最终修复的增量 |
| `E2E-M2-Det` | 本文分档+配额 | 类 LitSim 确定性移交 | `adaptive_default` | M2 选择性共形响应对修复的增量 |
| `E2E-M3-CEM` | 本文分档+配额 | 定向共形两跳 | `cem`（同源开发轮） | M3 搜索覆盖优势能否转化为修复增益 |

- **双口径对比协议**：`exiD/rounD` 的 `E2E-M3-CEM` 优先从同域同轮 `closed_loop/discovery/development/{0,1,2}/{cem,adaptive_default}/` 日志重建并核验实例/轨迹完整性（禁止拼入异流供材池）。同时报告**自然容量**（各取完整正增益前缀，反映整套供材流程）与**等容量前缀**（取较小容量前缀，剔除样本数差异；若一组容量为零则报告供材失败并取消该域等容量比较），列出 `Q`、`H`、指导长度、教师锚点、端到端总物理步及最终长尾/自然分终点 `ΔV`。
- **拟输出目录**：`results/ads/dataset_comparison/closed_loop/e2e_module_attribution/`。

### Exp-7　风险标尺跨表示可比性与 EVT / 条件 `GMM-8` 下游同接口对照

- **对应缺陷**：`R1-M2`（Blocking）、`R2-M2`（Blocking）、`R3-M5`。
- **代码入口**：[safety_envelope_risk.py](../process_dataset/shared/safety_envelope_risk.py)、[risk_bands.py](../process_dataset/shared/risk_bands.py)、[multi_topology_evt.py](../process_dataset/shared/multi_topology_evt.py)、[normalizing_flow/highD/evaluation.py](../normalizing_flow/highD/evaluation.py)。
- **设计方案**：
  1. **评分对象一致性检验**：在四域相同自然窗口上分别使用实录真实自车轨迹、恒速探测轨迹（`highD`）、地图约束标称轨迹（非直道）以及统一生成可表示邻车槽位重新计算 `R_SEI`，报告分档混淆矩阵、Spearman 秩相关、尾部分位偏差与跨档迁移率；并检验 `1/n` log-mean-exp 聚合 vs `max` 聚合及缺席帧处理对分档的影响。
  2. **录像级聚类 EVT 不确定性与同库存对照**：按整录像聚类 bootstrap（`B=1,000`）报告 `u, β, ξ, z(1%), z(0.1%), e_ξ` 置信区间，对比全部自然窗 vs 可表示自然窗的拟合标尺差异；在四域相同合规库存上对比 POT–GPD、经验分位与简单风险排序的分档稳定性、配额容量、违规富集及等步 `Q` 产量（统一在定向共形移交世界下运行）。
  3. **条件 `GMM-8` 同接口下游对照**：复用 `normalizing_flow/highD/evaluation.py` 现有流程，在 `highD`（及可选 `rounD`）构造支持 `p(K | C0, M)` 重采样的条件 GMM-8 基线，对比条件归一化流在合规率、跨档可达比例、同道跟驰/相对运动 TVD 与等步 `Q` 覆盖上的差异；并在 `highD` 消融残差扩散 `ΔP_d` 与投影 `Π_d`。
- **拟输出目录**：`results/evt/dataset_comparison/scale_comparability/` 与 `results/normalizing_flow/dataset_comparison/flow_vs_gmm/`。

### Exp-8　可避免性复验稳健性、覆盖选材学习曲线与 `rounD` 越界缓解

- **对应缺陷**：`R1-M5`（Blocking）、`R1-M6`、`R1-M8`、`R2-M6`（Blocking）、`R2-M7`、`R2-M8`、`R2-M13`。
- **代码入口**：[handback_supply.py](../ads/comparison/handback_supply.py)、[submodular_coverage.py](../ads/failure_search/submodular_coverage.py)、[trajectory_diversity.py](../ads/failure_search/trajectory_diversity.py)、[natural_repair_selection.py](../ads/comparison/natural_repair_selection.py)、[natural_repair_training.py](../ads/comparison/natural_repair_training.py)。
- **设计方案**：
  1. **`Q` 复验器与 `H` 候选空间审计**：在四域分层随机抽取 `Q` 案例与 `820` 例耗尽案例各 `100` 例（不足全取），使用扩大替代动作库、独立轻量规划/MPC 参照、轻初态扰动与不同外生随机数重新复验，报告标签转换率及各搜索方法排序变化；同时完整分解在线 `Q` 与离线全程教师之间 `711` 例差异（`inD 505` 例），并在 `100` 例分层抽样上做更密集起点/长度/强度穷举以估计最短指导遗漏率。
  2. **同 `H` 同容量选材学习曲线与指导长度正交对照**：在 `highD CaRL`、`highD DP`、`rounD FP`、`inD VP` 上固定初始化、自然批、优化器与步数，对比随机、按种子分层随机、最远点、凹效用与动作差异选择；绘制 `K = 32, 64, 128, ..., K_d*, |H|` 学习曲线并检查 5 种随机插入顺序下 `K_d*` 波动与集合重合率；在**共同可成功子集**与**全部可用集**两口径下对比固定 1 步、固定 4 步、可变长度 `k*` 与全程教师；测试将邻车数不同置距离 `+∞` 改为有限惩罚或仅匹配冲突邻车的覆盖敏感性。
  3. **`rounD` 越界非劣约束试探**：在 `rounD FP` 上增加带道路边界/走廊惩罚权重的微调消融，检验能否在保留碰撞降幅的同时压低新增无碰撞越界（`≥40` 例下界）并报告进度/舒适性分布。
- **拟输出目录**：`results/ads/dataset_comparison/closed_loop/verification_and_selection_ablation/`。

### Exp-9　外部接管对照扩展、`e_soc` 预测校准与公平耗时/推理延迟实测（升级原 Exp-4 计时）

- **对应缺陷**：`R2-M12`、`R1-m8`、`R2-m9`、`R3-m7`、`R2-m16`。
- **代码入口**：[deepening_external.py](../hierarchical_world_model/comparison/deepening_external.py)、[deepening_pillars.py](../hierarchical_world_model/comparison/deepening_pillars.py)、[style_evaluation.py](../hierarchical_world_model/comparison/style_evaluation.py)、[efficiency_summary.csv](../results/ads/dataset_comparison/closed_loop/efficiency_summary.csv)。
- **设计方案**：
  1. **`Diffusion-NPC` 四域扩评与 JSD 口径对齐**：将 `Diffusion-NPC` 闭环对照由 `exiD/rounD` 各 `128` 例扩展至全部四域各 `512`（或 `1,024`）匹配场景；统一在相同场景、移交时刻、参与车辆和统计窗口下重算本文、群体标定、`BC-NPC` 与 `Diffusion-NPC` 的五维边缘分布 JSD（明确特征、分箱、平滑规则）、ADE、背景失效与自车违规；条件允许时增配 1 个非共享前端的独立完整交互仿真对照。
  2. **`e_soc` 社会证据门控预测性检验**：在 `Val/Test` 后续存在可观测让行行为的样本上，对比有门控与去门控风格编码器的让行预测 NLL、Brier score、可靠性曲线与让行决策误差。
  3. **同批处理墙钟比与 `batch=1` 部署延迟实测**：在相同硬件、软件版本与批处理模式下复测表 III(b)/S4 的 M2 闭环墙钟比；对全部五套 ADS 的 `Base`、`Keep` 与修复主方案固定硬件、输入序列、精度、线程与 `batch=1`，每个模型预热 `1,000` 步、GPU 同步计时 `5,000` 步，报告单步前向延迟 `P50 / P95 / P99`、峰值显存及相对 `Base` 变化（与既有训练开销分列）。
- **拟输出目录**：`results/hierarchical_world_model/dataset_comparison/handover_deepening/external_aligned/` 与 `results/ads/dataset_comparison/closed_loop/latency_benchmark/`。

---

## P2 返修强化预案

### Exp-10　非直道交叉架构验证与全新冻结随机流确认性盲测

- **对应缺陷**：`R2-M1`（Blocking 完整闭环）、`R2 §7.5`、`R3-M4`。
- **代码入口**：`ads/` 对应策略适配器、[closed_loop_acceptance.py](../ads/comparison/closed_loop_acceptance.py)、[natural_repair_eval.py](../ads/comparison/natural_repair_eval.py)。
- **设计方案**：
  1. **解耦拓扑与策略架构混杂**：在 `exiD` 或 `rounD` 任一非直道复杂路网上增配第二套已兼容的 ADS 策略，按相同 `450,000` 步搜索、交还与修复协议跑通关键对比。
  2. **全新冻结确认性盲测**：在 `Exp-1`–`Exp-9` 全部模型、超参、损失与检查点冻结后，使用从未参与任何前期基线评估的全新外生随机流生成独立确认池（长尾 + 自然各 `2,000–5,000` 场景），一次性完成最终确认性配对评价并审计近重复重合率。
- **拟输出目录**：`results/ads/dataset_comparison/closed_loop/confirmatory_blind_eval/`。

---

## 资源总预算与执行顺序

1. **推荐执行波次**：四项前置零仿真只读复算 → **第一波 P0（`Exp-1 → Exp-3 → Exp-2 → Exp-4 → Exp-5`，约 17–34 h）** → **第二波 P1（`Exp-7 → Exp-6 → Exp-8 → Exp-9`，约 16–34 h）** → **第三波 P2（`Exp-10`，返修期或算力充裕时启动，约 10–24 h）**。
2. **预期物理步与算力口径**：`Exp-4`（63 场 ≈ `2,835 万`步）与 `Exp-5`（46–52 场 ≈ `2,070–2,340 万`步）为在线搜索主力开销；`Exp-6/8` 另计离线精炼（上限按合并去重 `Q` 数 × `16,688` 步核算）与微调评测；其余实验以只读复算、预测器/共形评估、轻量化微调与策略评估为主。计划数与实测数须分列报告，全部正负结果均按原定对照留档。
