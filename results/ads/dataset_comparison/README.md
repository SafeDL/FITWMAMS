# 四域跨拓扑实验与安全比较

`highD`（直道高速）、`rounD`（环岛）、`exiD`（高速出入口与弯匝道）与 `inD`（城市无信号交叉口）平等纳入同一三段闭环方法链。**风险条件化长尾先验 → 约 6 s 因果选择性交接分层交通世界 → 失效发现、闭环复验示范、执行对齐策略修复与独立配对验收。** inD 第七轮的 250 步候选通过 5/5 项开发门禁和主种子全部 20 项独立判据。[四域执行矩阵](execution_matrix.csv) · [inD 独立结果](../inD/README.md#已发布独立评价) · [四域源风险标定](../../evt/dataset_comparison/calibration.csv)

## 1. 四域闭环状态总览

下表、执行矩阵和独立安全图使用 inD 第七轮终测。长尾与常规生成面板均与历史、搜索、开发和保持材料零重合，录像面板为固定六段留出回归。[四域独立配对汇总](paired_safety.csv) · [inD 独立封存](../inD/vector_planner/evaluation/seal.json)

| 数据集 | 道路拓扑 | 被测 ADS 与部署模式 | 独立终测与回归规模 | 独立净安全效应（Base → Repaired）与结论 | 权威入口 |
| --- | --- | --- | --- | --- | --- |
| `highD` | 直道高速 | `Diffusion-Planner`、`CaRL`（三互斥搜索子集，纯权重与联合部署消融） | `5,000` 长尾 + `5,000` 常规 / 策略 | 纯权重净效应随 ADS 和子集而变。联合部署在两层均减少综合违规 | [护盾分离归因](../highD/evaluation/shield_attribution.csv) |
| `rounD` | 环岛 | `Flow-Planner`（纯权重分支与连续决策微调） | `5,000` 长尾 + `5,000` 常规 + `2,338` 录像窗 | 长尾 `−4.82 pp` `[−6.57, −3.06]`、常规 `−4.18 pp` `[−5.81, −2.55]`、录像 `437→306`（实测窗前历史）；通过独立验收 | [rounD 终测](../rounD/flow_planner/independent/README.md) |
| `exiD` | 高速出入口 | `CaRL`（1,200 步域适应 `Base`，250 步纯权重微调） | `5,000` 长尾 + `5,000` 常规 + `23,703` 录像窗 | 长尾 `−4.16 pp` `[−5.19, −3.12]`、常规 `−1.36 pp` `[−2.15, −0.57]`、录像 `−1.52 pp` `[−1.90, −1.14]`，三层进度全增；通过独立验收 | [exiD 终测](../exiD/carl/independent/README.md) |
| `inD` | 城市无信号交叉口 | 同域 `VectorPlanner`（第七轮，250 步条件残差纯权重修复） | `5,000` 长尾 + `5,000` 常规 + `1,813` 固定录像窗，三种子 | 长尾生成 −1.38 [−2.21, −0.54] pp、常规生成 −2.30 [−3.05, −1.54] pp、固定录像 −1.93 [−4.00, −0.71] pp。常规碰撞 417 → 414，录像碰撞 148 → 147。主种子通过 20/20 | [inD 闭环结果](../inD/README.md) |

`exiD` 在同一封存生成面板上补充了两个训练种子。三个种子相对冻结 Base 的综合违规降幅在长尾平均为 `4.27 pp`（`4.08–4.58 pp`），常规平均为 `1.32 pp`（`1.20–1.40 pp`）。[逐种子配对结果](../exiD/carl/repair/seed_stability/paired_by_seed.csv)

`inD` 第七轮三个种子在三个面板相对双对照的综合违规率均下降。相对 Base 的变化范围为长尾生成 −1.62 至 −1.20、常规生成 −2.72 至 −2.30、固定录像 −2.10 至 −1.93 个百分点。三个种子的所有双对照区间均低于零，共同安全进度均达标。补充种子 `20260928` 的常规生成碰撞相对 Base 净增 3 例。固定录像累计执行 50,764 次 VectorPlanner 正式回归，历史外部策略另外执行过同一批 1,813 个录像窗。[固定录像窗清单](../inD/vector_planner/cohorts/recorded_panel.json) · [inD 三种子统计](../inD/vector_planner/evaluation/paired_by_seed.csv)

inD 已晋升 0.50 倍零潜变量解码与 14 步走廊预检资产。早期让行和无保护进入的接触前合法交接分别为 78/78、149/149。[inD 世界封存](../../hierarchical_world_model/inD/world_assets/frozen.json) · [冻结 Test 回归](../../hierarchical_world_model/inD/world_evaluation/test_fixed/test_report.json)

inD 单层 VectorPlanner 在三轮每臂 `450,000` 步的搜索中复验 679 个自适应失效（155 个碰撞）、656 个均匀搜索失效（238 个碰撞）。Adaptive 在三轮覆盖更多场景根，最大单根占比平均下降 29.00 个百分点。[等预算账本](../inD/vector_planner/search/verification.json) · [inD 实验总览](../inD/README.md)

## 2. 跨拓扑共享机理与域适配对照

| 方法环节 | 四域共享核心机理 | 合理域适配与物理依据 |
| --- | --- | --- |
| **源风险与抽样** | 广义旋转安全包络 $R_{\text{SEI}}$ + 整录像留出 POT-GPD 标定；五档留出 MAE 依次为 `highD 0.088`、`rounD 0.290`、`inD 0.110`、`exiD 0.284` pp | `highD` 平行直道笛卡尔坐标退化检验通过；`rounD`/`exiD`/`inD` 推广至 Lanelet2 路线与旋转车框 |
| **条件生成与交通世界** | 三阶段 Flow $p(M)p(C_0\mid M)p(K\mid C_0,M)$ + 残差 Diffusion 软计划 + 16 组经验误差轨迹因果交接（约 6 s） | 曲域增加路线、锚点、汇合优先权与合法出口步进。选择性交接的背景 ADE 为 `inD 0.598 m`、`exiD 1.052 m`。空间负对照新增交接分别为 [inD `0/218`](../../hierarchical_world_model/inD/world_evaluation/test_fixed/test_report.json)、[rounD `0/1,130`](../../hierarchical_world_model/rounD/world_evaluation/world_result.json) 和 [exiD `18/804`](../../hierarchical_world_model/exiD/world_evaluation/test_fixed/test_report.json) |
| **失效搜索与闭环复验** | 同物理预算成本感知自适应搜索 + 同一物理前缀 25 Hz 闭环安全应对复验 | 曲域按每臂每次 `450,000` 物理步（`rounD` 892 例、`exiD` 539 例、`inD` VectorPlanner 679 例）统计，`highD` 按执行秒数等费用截断 |
| **执行对齐与独立验收** | 三臂共享场景根与外生随机数流配对评测，联合评价综合违规（碰撞或越界）、通行进度与漂移 | `highD` 逐组估计纯权重及前车制动保持的增量。`rounD`、`exiD` 的纯权重修复通过独立验收。`inD` 使用可见邻车的扇区运动学特征处理路口交互，主种子三个面板的双对照区间和进度均达标 |

## 3. 曲域实测回放门禁与标注核查

`inD`（6 段留出录像 `1,813` 窗）与 `exiD`（15 段留出录像 `23,703` 窗）均通过交通世界回放四项门禁：运动车中心出界超过 `0.25 m` 占比同为 `0.262%`（`4/1,528` 与 `62/23,627`），登记出口步进分别为 `23/23` 与 `45/45`。[inD 门禁](../../hierarchical_world_model/inD/world_evaluation/log_replay_gate/report.json) · [exiD 门禁](../../hierarchical_world_model/exiD/world_evaluation/log_replay_gate/report.json) · [标注与航拍归因图](../../../figures/ads/dataset_comparison/replay_annotation_audit.png)

## 4. 汇总与复核入口

```bash
conda activate tread
python -m ads.comparison.execution_matrix
python -m ads.comparison.search_comparison
python -m ads.comparison.frozen_safety
python -m ads.comparison.plot_safety
python -m ads.comparison.plot_equal_budget_search
```

执行矩阵与 30 行配对搜索表从冻结账本重建。highD 用实际执行时间配平，曲域用物理步数配平。场景根与轨迹覆盖在 highD 以碰撞为分母，在曲域以已验证失效总数为分母。[四域等预算搜索表](four_domain_equal_budget.csv) · [等预算搜索图](../../../figures/ads/dataset_comparison/four_topology_equal_budget_search.png)

独立配对表的 138 项估计均可从冻结执行证据复核。生成面板用配对新增和消除率的 Clopper–Pearson 区间，经 Bonferroni 合成双侧 95% 区间，同时报告双侧精确 McNemar 检验。固定录像的窗口可能重叠，主区间按整录像聚类重采样。长尾富集图对比各 ADS 的 Base 在两个独立生成面板的综合违规率。inD 长尾为 43.08%，常规为 30.12%，差 12.96 个百分点，单侧 Fisher 检验 `p = 1.38 × 10⁻⁴¹`。[独立长尾富集图](../../../figures/ads/dataset_comparison/four_topology_failure_enrichment.png) · [长尾富集计数](generated_panel_failure_enrichment.csv) · [独立安全图](../../../figures/ads/dataset_comparison/four_topology_comparison.png)

highD 的 CaRL 基础子集含 31 个案例和 14 个场景根，满预算自适应子集含 982 个案例和 10 个场景根。两组最大单根占比分别为 16.13% 和 30.14%。场景根覆盖差异为效果差异提供机制线索，子集同时存在采集和分布差异。[冻结训练材料统计](../highD/evaluation/carl_training_root_diversity.csv)


## 5. highD 纯权重与制动护盾

`CaRLFrontBrakePolicy` 与 `FrontBrakePolicy` 并非独立物理规则（如 AEB/RSS），而是**防松刹回退层**：仅在近距前车冲突下当候选动作相对 `Official` 显著松刹时回退至 `Official` 动作，因而 `Official + Shield` 在 `20,000` 窗内按构造恒为 `0` 触发，回退层本身无法凭空创造超越 `Official` 的制动能力。

- **`CaRL`（纯权重贡献近全部净收益）：** `baseline_subset` 纯权重在长尾从 `92 → 29`（`−1.26 pp`，CI `[−1.75, −0.76]`，`p = 3.42e-15`）、常规 `53 → 20`（`−0.66 pp`，`p = 3.61e-08`），联合部署长尾为 `28`（护盾增量仅 `−0.02 pp`，`p = 1.0`，触发 `0.106%` 决策步）；`equal_cost_adaptive` 纯权重长尾 `92 → 42`（`−1.00 pp`）、常规 `53 → 21`（`−0.64 pp`），联合部署长尾为 `46`（护盾增量 `+0.08 pp`）；`full_budget_adaptive` 纯权重与联合部署完全一致（长尾 `92 → 69`、常规 `53 → 36`，护盾增量为 `0`）。
- **`Diffusion-Planner`（仅等费用自适应子集实现纯权重双层净改善）：** `equal_cost_adaptive`（`recent`）纯权重在长尾（`129 → 65`，`−1.28 pp`，CI `[−2.07, −0.48]`，`p = 3.78e-07`）与常规（`93 → 59`，`−0.68 pp`，`p = 1.49e-04`）均显著净下降，联合部署进一步降至 `21` 与 `53`（触发 `0.446%` 与 `0.220%` 决策步）；相反，`baseline_subset`（`early`）与 `full_budget_adaptive`（`conservative`）纯权重在长尾出现显著恶化（`129 → 270` `+2.82 pp`、`129 → 289` `+3.20 pp`），其联合部署收益（`20`、`22`）高度依赖回退层抑制松刹退化（分别触发 `538`、`586` 个长尾窗）。

纯权重比较复用可证明动作完全等价的封存执行，受护盾影响的窗重跑完整闭环并复核首个执行加速度与触发耗时。[完整配对归因](../highD/evaluation/shield_attribution.csv) · [触发统计](../highD/evaluation/shield_triggers.csv) · [逐次触发](../highD/evaluation/shield_trigger_events.csv)

## 6. 曲域背景走廊、越界归因与交接入口审计

- 曲域分别核验自主交互走廊修正和参考跟踪投影。inD 第七轮在冻结终测面板按完整执行批复验，并对全部留出录像窗核对实际驾驶地图上下文。[rounD 走廊审计](../rounD/flow_planner/independent/corridor_audit_summary.csv) · [exiD 走廊审计](../exiD/carl/independent/corridor_audit_summary.csv) · [inD 已发布的诊断结论](../inD/README.md#已发布独立评价)
- exiD 的 23,703 个留出录像窗中，Base 越界的 1,318/2,685（49.1%）落入真人压线重叠带。纯权重越界净消减的 266/296 例发生在真人全程合法走廊窗内。[exiD 越界地图归因](../exiD/carl/independent/offroad_map_context_summary.csv) · [exiD 越界几何](../exiD/carl/independent/offroad_terminal_geometry_summary.csv)
- **`highD` 双交接入口受控等价性：** 在全部 `126` 组受控刺激配对上，`TakeoverController`（`frozen_full`）与 `ObservedManeuverTakeover`（`history_full`）的加速度差、横摆角速度差、交接归属分歧帧数与终态位置差严格全为 `0`。[入口对照表](../../hierarchical_world_model/highD/evidence/interaction/controlled/entry_comparison.csv)
