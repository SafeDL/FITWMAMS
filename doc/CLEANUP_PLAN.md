# FITWMAMS 全仓工程整理与清理复核报告

## 第二轮清理结果

本轮按[中文初稿 v9](../manuscript/中文初稿+v9.docx)、[补充材料](../manuscript/中文初稿+v9+补充材料.docx)和[正式取数索引](../results/README.md)核对四域风险配额、交互移交、等预算发现和独立修复评价。保留全部稿件与图件、自然数据、阶段 13 的 27,718 个文件（含原始分片）、冻结排重的 8,221 个来源和仍被程序读取的旧训练输入。第 1–6 节的目录体量和 Git 状态均为首轮快照。

本轮删除 **1,319 个文件和 17 个空目录**，净减少约 **67.4 MiB**。不计根目录 `.git/`，普通文件从 118,246 个减至 116,927 个，其中 `results/` 从 114,929 个减至 113,684 个。起点与首轮结束时相差 74 个再生的 Numba 缓存。

| 目录 | 删除文件 | 去留依据与核验 |
| --- | ---: | --- |
| [highD 场景](../results/ads/highD/training_inputs/README.md)与 [rounD 场景](../results/ads/rounD/flow_planner/README.md) | 768 | highD 旧校准、旧结点和 rounD 旧结点各 256 份。保留身份、准入与统计，两个旧结点对照的 8,192 条提案可复算 1,024 条逐起点记录和 4 行汇总。保留的 4,096 个开发和机制场景全部加载通过，四域隔离检查均为零重叠。 |
| [highD 制动保持](../results/ads/highD/diffusion_planner/repair/README.md) | 3 | 退出部署的三个候选配置与原 B 配置逐字节相同。保留 DP-B 权重和共用配置。 |
| [highD 交通世界](../results/hierarchical_world_model/highD/README.md) | 438 | 清理两张逐帧表、7 份移交轨迹、147 份受控回放和 282 份旧输入。核对 1,225 次换道运行、301 次干预、350 次移交运行、147 对受控回放及入选队列，保留逐例记录和协议。 |
| 四域 `paired_feasibility/` 与 `paired_handover/` | 32 | 核对 204,808 条逐步决策的数量、既有异常、入场异常及移交调整次数。保留逐窗、逐车、枚举、汇总和停止依据。 |
| [Diffusion](../diffusion/README.md) | 4 | 从 14,339 个窗口复核四域旧 `eight_summary.csv` 的样本量、通过数和误差点估计。保留逐窗数据与同窗对照。 |
| `hierarchical_world_model/**/__pycache__/` | 74 | 清除 51 个 `.nbc` 和 23 个 `.nbi`。本轮测试将 Numba 缓存写到仓库外。 |

移除 [ADS 风险混合旧报表入口](../ads/comparison/risk_challenge.py)和[历史响应报表入口](../ads/comparison/response_sensitivity.py)，保留现行分带、富集分解与共同前缀核验。Diffusion 的 `matched_windows report` 只打印匹配数，四域结果与旧表一致。历史协议中的路径和摘要仍标识原实验，已清理批次的逐帧复查需另行恢复输入或重跑。

**第二轮复核**　相关测试 103 项、全仓测试 1,234 项全部通过。第 5.2 节的 12 项只读检查输出与清理前逐字节一致，包括投稿九表 420 行、四域排重摘要、既有 8 条历史缺失路径和开发候选未通过门控的结论。Lean 4.36.0 在临时副本上复核通过，输出与 [verification.txt](../lean4/verification.txt) 一致。

**既有复现限制**　[P1-3](../results/README.md) 的脚本摘要仍与冻结版本不符，直接运行 `summarize` 会停止。独立核对冻结名单、803 份逐例记录及五套策略汇总，共 1,350,057 个物理步，计数一致。相对链接按 URL 解码后仅 [INVARIANTS.md](INVARIANTS.md) 第 124 行的补充材料文件名有误，受保护文档保持原样。

**第一轮快照**

> **状态**　第一轮清理已完成，并通过全链只读复核。总占用 `du` 由 31 GB 降至 29 GB；非 `.git` 文件数 126,897 → 118,172（−8,725）；实际释放约 1.50 GB；`.git/` 840 MB → 814.2 MB。
> **依据**　[CLEAN.md](CLEAN.md) · [INVARIANTS.md](INVARIANTS.md)（§7 白名单、§14 科技论文导向、§16 务实复现、§17/§19 冲突裁决与安全清理）· [results/README.md](../results/README.md) · [figures/README.md](../figures/README.md)
> **取数边界**　论文取数以[正式实验白名单](INVARIANTS.md#7-论文正式实验白名单与历史数据禁用范围)和[论文取数索引](../results/README.md)为准。[实验记录](EXPERIMENTS.md)仅供追溯历史决策。
> **体量口径**　目录体量取去重后的块占用（硬链接只计一次），`du` 值按块取整，两者相差属正常。

---

## 1. 清理原则与七条绝对保留红线

1. **不按结果好坏决定去留**（[INVARIANTS.md](INVARIANTS.md) §19）。凡确认无用的冗余产物直接删除，不换名留存、不建兼容转发（[CLEAN.md](CLEAN.md) §3.2）。
2. **混合目录只拆不留**：不因少量活跃文件有用而整批保留无关中间产物。
3. **语义命名、克制新建文件**：阶段 13 新产物统一归口 [results/README.md](../results/README.md) 索引。
4. **论文唯一权威数据源与防冲突**：删留依据是“是否已被最新完整版本替代且无依赖”，而非单指标是否有利。已被替代的早期原型、旧口径表与现行主表同名相近，写作时易混用或误引弱原型，应清除。最新正式版本内部的全部正式对照（`Natural-Keep-Only`、表 S7 固定 32 例、`DP-B`）、真实安全—效率权衡与停止依据（`challenge_cost.csv`、`challenge_cutoff.csv`）一律保留。

| 红线 | 绝对保留资产 | 核查依据 |
| --- | --- | --- |
| R1 | 白名单九表与全部只读复算输入，含 `highD_support306/training/weights.pth`（7.6 MB） | [ads/README.md](../ads/README.md) 的 9 条 `--verify` 命令 |
| R2 | `results/ads/*/*/closed_loop/{discovery,supply}/` 下约 418 MB 的 `progress.pkl` 与 `traces/*.pkl.gz` | 受 `receipt.json` SHA-256 锁定（[closed_loop_discovery_report.py](../ads/comparison/closed_loop_discovery_report.py)、[discovery_alignment.py](../ads/comparison/discovery_alignment.py)），[search_lineage.py](../ads/comparison/highD/search_lineage.py) 与 [search_allocation.py](../ads/comparison/highD/search_allocation.py) 读取首轮 `progress.pkl` |
| R3 | 表 IV 排序对照权重：highD `official/conservative/early/recent` 与 `braking/student/B/candidate.pth`；exiD `base.pth`、`Natural-Keep-Only`、`Pure-Weight Tail-Repaired`、`imitation/Full`；inD `candidate.pth` 与 `weights_{400,800}.pth`；rounD `natural_keep`、`tail_repaired` | [deepening_pillars.py](../hierarchical_world_model/comparison/deepening_pillars.py) L683–730 |
| R4 | 运行时冻结权重与观测：`ads/*/artifacts/*.pth`（108.5 MB）、四域 M1 Flow/Diffusion 权重、`results/normalizing_flow/{exiD,inD}/observations/`（116.4 MB）、M2 权重、`highD/bridge/intervention_traces.npz` | `curved_flow.py`、`curved_consistency.py`、`curved_qualification.py`、`cross_domain_seal.py` |
| R5 | [external_resources/](../external_resources/)（6.7 MB，917 文件）、[HighwayEnv/](../HighwayEnv/)（460 KB，39 文件）、[lean4/](../lean4/)（28 KB，5 文件） | [upstream_source.py](../tools/upstream_source.py) 树哈希，3 个有效符号链接 |
| R6 | [frozen_exclusions/](../results/ads/dataset_comparison/closed_loop/frozen_exclusions/)（83.4 MB）及其登记的 **8,221 个来源文件**（exiD 3,077 / highD 2,940 / inD 1,124 / rounD 1,095） | `python -m ads.comparison.frozen_exclusions verify`。清单含 `braking/early/` 6 张表、`braking/student/coverage/` 6 张表、`inD/base_adaptation/train_inputs/` 21 张表、`highD/safety/retention/` 3 张表、`rounD/.../joint_sequence_refit/` 1 张表，以及 `exiD_added_events.csv`、`rounD_added_events.csv`、`handback_pilot_outcomes.csv` |
| R7 | 活跃代码与测试直接读取的权重、训练输入、回放与动态测试表（见下） | 本轮复核逐项核对 |

**R7 明细**

- `results/ads/inD/vector_planner/repair/20260926/*/weights_250.pth`（9.3 MB）：`release.json`、`completion.json`、`seal.json` 锁定 `selected_update=250`，[development.py](../ads/vector_planner/inD/development.py) 按该步数取权重并校验哈希。
- `results/ads/inD/vector_planner/base_adaptation/{train_inputs,recovery_inputs}/`（619.0 + 11.5 MB）：[handback_training.py](../ads/vector_planner/inD/handback_training.py) 经 `load_train()` 校验，[repair.py](../ads/vector_planner/inD/repair.py) 读取，另有 21 张表在排重清单内。
- `results/ads/rounD/flow_planner/repair/observed_routes/joint_sequence_refit/training_batches.npz`（118.1 MB）与 `handback/native/replay/`（75.9 MB，1,148 文件）：[joint_sequence_refit.py](../ads/flow_planner/rounD/joint_sequence_refit.py)、[handback_training.py](../ads/flow_planner/rounD/handback_training.py)、[handback_native.py](../ads/flow_planner/rounD/handback_native.py) 读取并校验。
- `results/ads/highD/safety/retention/`（196.6 MB，108 文件）：锚点由 [handback_training.py](../ads/comparison/highD/handback_training.py) 读取，`instances/` 由 [retention.py](../ads/comparison/highD/retention.py) 读取。
- `results/hierarchical_world_model/dataset_comparison/style_takeover/benchmark_b_4domain.csv`：[test_style_takeover.py](../hierarchical_world_model/tests/test_style_takeover.py) L48 按 `{name}_4domain.csv` 动态读取。

---

## 2. 第一轮清理实绩与现况

### 2.1 已执行项

| 层级 | 动作 | 效果 |
| --- | --- | --- |
| Tier 0 | 清除 `ads/`、`process_dataset/`、`tools/` 等处 Python 字节码；删除 5 个 0 B `avoidability_library_audit/*/audit.lock`；[.gitignore](../.gitignore) 增 7 行（屏蔽 1,028 个 `conformal_audit/*D/chunk_*.json`、805 个 `avoidability_library_audit/*/<hex>*.json` 与 `/manuscript/my_ieee_paper/`）；无损 `git repack -d` | `.git/` 840 → 814.2 MB；散对象 3,503 个（207.81 MiB）→ 1,262 个（9.63 MiB），3 个 pack 共 803.65 MiB；全部对象、引用与 reflog 保留 |
| Tier 1A | 删除 `natural_dataset/{exiD,inD,rounD}/maps/` 下 30 个 `.osgb`/`.fbx` 与 2 个 `.url`；精简 `braking/early/`（55.8 MB / 277 文件 → 6.6 MB / 20）与 `braking/student/coverage/`（34.7 MB / 595 → 4.7 MB / 12），保留训练记录、排重表、开发结局、权重摘要及 `braking/student/B/candidate.pth`；移除 [colab_runner.py](../tools/colab_runner.py) 的 `exp1`–`exp10` 占位清单及 [测试](../tools/tests/test_colab_workflow.py) 中对应断言 | −1.27 GB（−32 文件）；−79.2 MB（−840 文件）；`colab_runner.py` 现 881 行，仅留 `p0_2`/`p0_6`/`p0_7`/`p1_1`/`p1_2`/`p1_3`，测试 6 项 |
| Tier 1B | 删除 33 份零代码、零测试依赖的过时冲突表；核实保留 18 份（§3.2）；同步更新 13 份非受保护 `README.md`，[results/README.md](../results/README.md) 已索引阶段 13 全部 15 项产物并隔离阶段 10 旧表，[figures/README.md](../figures/README.md) 已隔离 4 张固定 32 例图 | −392.9 KB；全仓非受保护 `.md` 无残留引用，`.py` 零引用 |
| Tier 2B（已核实部分） | 删除 `results/evt/highD/risk_validation/execution/`；逐事件结局、逐录像计数与方法对照已复算，保留统计表、协议与 `audit.json`，[README](../results/evt/highD/risk_validation/README.md) 已改写 | −115.7 MB（−7,720 文件） |

### 2.2 顶层目录前后对比

| 目录 | 清理前 | 清理后 | 说明 |
| --- | ---: | ---: | --- |
| [natural_dataset/](../natural_dataset/) | 18 GB / 1,059 | 16.1 GiB / 1,027 | 三维网格与快捷方式已删；轨迹、底图、矢量地图全保留 |
| [results/](../results/) | 11.2 GiB / 123,527 | 11.2 GiB / 114,929 | −8,598 文件 |
| `.git/` | 840 MB | 814.2 MB | 仅重打包 |
| [manuscript/](../manuscript/) | 173 MB / 401 | 171.9 MB / 401 | 全部保留 |
| [ads/](../ads/) | 113 MB / 412 | 112.4 MB / 409 | |
| [figures/](../figures/) | 81 MB / 102 | 80.1 MB / 102 | 全部保留（91 PNG 29.7 MB + 10 GIF 50.1 MB） |
| [external_resources/](../external_resources/) | 7.7 MB / 917 | 6.7 MB / 917 | 内容未变 |
| [hierarchical_world_model/](../hierarchical_world_model/) | 2.6 MB / 167 | 2.2 MB / 153 | 不计缓存文件 |
| [normalizing_flow/](../normalizing_flow/) | 704 KB / 82 | 648 KB / 82 | |
| [process_dataset/](../process_dataset/) | 616 KB / 54 | 516 KB / 45 | |
| [HighwayEnv/](../HighwayEnv/) | 488 KB / 39 | 460 KB / 39 | |
| [diffusion/](../diffusion/) | 372 KB / 29 | 344 KB / 29 | |
| [doc/](../doc/) | 228 KB / 7 | 280 KB / 8 | 含本文件 |
| [tools/](../tools/) | 292 KB / 24 | 232 KB / 21 | |
| [lean4/](../lean4/) | 32 KB / 5 | 28 KB / 5 | |
| 根配置与 `.vscode/` | ~16 KB | ~20 KB | |

### 2.3 本轮复核的新发现

1. **Numba 缓存会再生**。`PYTHONDONTWRITEBYTECODE=1` 只抑制 `.pyc`，运行测试时 Numba 仍会向 `hierarchical_world_model/{src,exid_ind,comparison}/__pycache__/` 写 `.nbc`/`.nbi`（约 696 KB）。这些文件已被 [.gitignore](../.gitignore) 屏蔽，属运行时缓存，可在收尾时删除。
2. **P1-3 脚本指纹与冻结清单不一致**（清理前已存在）。[roster_manifest.json](../results/ads/dataset_comparison/closed_loop/avoidability_library_audit/roster_manifest.json) 的 `audit_sha256`（`4829f997…`）不同于当前[脚本](../ads/comparison/avoidability_library_audit.py)（`79a9e44e…`），直接运行 `summarize` 会在版本校验处停止。冻结名单、803 份逐例记录与五套策略汇总计数已单独核对，说明见 [results/README.md](../results/README.md)。
3. **`search_controlled_ablation` 的分片不受哈希校验**。[search_controlled_ablation.py](../ads/comparison/search_controlled_ablation.py) L51 只校验 `protocol.json`、`attempts.csv.gz`、`events.csv.gz`，`traces/`（877.1 MB）与 `progress.pkl`（97.7 MB）均不在其内。
4. **链接与引用**。全仓相对 Markdown 链接仅 2 处既有断链，均在受保护或非本轮范围：[INVARIANTS.md](INVARIANTS.md) L124 的 `中文初稿+v9_补充材料.docx` 笔误（受保护文档，未改动），以及 `results/ads/exiD/carl/README.md` L17 对文件名含空格的 `Pure-Weight Tail-Repaired.csv` 的 `%20` 链接（文件存在，仅为链接编码问题）。

---

## 3. 论文唯一权威数据源与过时表处置

### 3.1 唯一权威数据源总表

正文制表和定量陈述一律从下表路径取数，旧版本表不得混用。

| 论文模块 | 权威源与阶段 13 补强入口 | 取数口径 |
| --- | --- | --- |
| **表 I、S4** · 自然数据、全量标定与模型规模 | [source_denominators.csv](../results/ads/dataset_comparison/source_denominators.csv) · [highD](../results/evt/highD/evt_model.json)、[exiD](../results/evt/exiD/evt_population.json)、[rounD](../results/evt/rounD/evt_population.json)、[inD](../results/evt/inD/evt_population.json) · [efficiency_summary.csv](../results/ads/dataset_comparison/closed_loop/efficiency_summary.csv) | 整录像留出泛化仅取 [calibration.csv](../results/evt/dataset_comparison/calibration.csv)，不与全量标尺混用 |
| **表 II** · M1 风险配额与富集 | [risk_quota/](../results/ads/dataset_comparison/risk_quota/)（`quota_comparison.csv`、`conditional_knots.csv`、`quota_bands.csv`）· [risk_enrichment_across_worlds.csv](../results/ads/dataset_comparison/closed_loop/risk_enrichment_across_worlds.csv) · 补强 [mechanism_audit/](../results/ads/dataset_comparison/risk_quota/mechanism_audit/)（P0-1）、[conformal_band_exposure_audit/](../results/ads/dataset_comparison/risk_quota/conformal_band_exposure_audit/)（Z3） | 按主规模交付口径取数；四域共同 600 例单独标注 |
| **表 III–IV** · M2 保持、交互、风格与排序 | [handover_deepening/](../results/hierarchical_world_model/dataset_comparison/handover_deepening/)（`integrated/`、`external_npc/`、`four_pillars/`、`upgrades/cascade_summary.csv`）· 补强 [conformal_audit/](../results/hierarchical_world_model/dataset_comparison/handover_deepening/conformal_audit/)（P0-2）、[style_gate_audit/](../results/hierarchical_world_model/dataset_comparison/handover_deepening/style_gate_audit/)、[cascade_marginal_audit/](../results/hierarchical_world_model/dataset_comparison/handover_deepening/upgrades/cascade_marginal_audit/)（P0-3） | 主方案取 `M2-Final`；首轮共形与旧 `style_takeover` 不替代 `integrated/` |
| **表 V、S5** · 等预算失效发现、交还与选材 | [closed_loop/](../results/ads/dataset_comparison/closed_loop/)（`discovery_alignment_run0_summary.csv`、`discovery_exid_round_3round_summary.csv`、`search_avoidability.csv`、`search_diversity*.csv`、`handback_intersection_summary.csv`、`natural_repair_capacity.csv`）· 补强 [search_controlled_ablation/summary/](../results/ads/dataset_comparison/closed_loop/search_controlled_ablation/summary/)（P0-6）、[search_to_handback_conversion/](../results/ads/dataset_comparison/closed_loop/search_to_handback_conversion/)（P1-2）、[avoidability_library_audit/](../results/ads/dataset_comparison/closed_loop/avoidability_library_audit/)（P1-3）、[handback_refinement_audit/](../results/ads/dataset_comparison/closed_loop/handback_refinement_audit/)（P0-5）、[support_restricted_search_audit/](../results/ads/dataset_comparison/closed_loop/support_restricted_search_audit/)（Z4）、[closed_loop_interface_audit/](../results/ads/dataset_comparison/closed_loop/closed_loop_interface_audit/)（P0-4） | 首轮与两域三轮均值分报；选材取主方案 `minimal_k_star_natural` |
| **表 VI–VII、S6–S8** · 独立修复评价与敏感性 | [closed_loop/](../results/ads/dataset_comparison/closed_loop/)（`paired_score_statistics.csv`、`cross_world_score_statistics.csv`、`observed_support_sensitivity.csv`、`round_b1_*.csv`、`strata_12cell_table.csv`、`natural_repair_acceptance_outcomes.csv`）· 补强 [matched_scale_repair_verification/](../results/ads/dataset_comparison/closed_loop/matched_scale_repair_verification/)（P0-7、P1-1）、[safety_transition_audit/](../results/ads/dataset_comparison/closed_loop/safety_transition_audit/)（Z1）、[cross_world_common_valid_audit/](../results/ads/dataset_comparison/closed_loop/cross_world_common_valid_audit/)（Z2） | 五套策略全报；核心层每层 5,000、跨世界 1,024；表 S7 固定 32 例与 `DP-B` 取自 [natural_repair_acceptance_paired_effects.csv](../results/ads/dataset_comparison/closed_loop/natural_repair_acceptance_paired_effects.csv) |

### 3.2 原 51 份候选的最终处置：删 33，留 18

**已删除 33 份（合计 392.9 KB，零代码、零测试、零文档引用）**

- `results/ads/dataset_comparison/`（12）：`risk_quota`、`risk_mixtures`、`paired_safety`、`safety_table`（[INVARIANTS.md](INVARIANTS.md) §18 点名禁用）、`search_root_overlap`、`braking_safety`、`braking_retention`、`application`、`generated_denominators`、`matched_flow`、`response_prefix`、`response_sensitivity`，均为 `.csv`。
- `results/hierarchical_world_model/dataset_comparison/`（13）：顶层 8 份（`factual_reference_preservation`、`highD_lane_change_supplement`、`nominal`、`paired_enumeration`、`paired_playback`、`response_responses`、`route_check`、`spatial_handover_control`）与 `paired_handover/` 5 份（`paired_collisions`、`policy_reversal`、`quantization`、`risk_states`、`triggered_realism`）。
- `results/evt/dataset_comparison/`（4）：`source_contrasts`、`source_pool`、`source_rejections`、`source_strata`。
- `results/diffusion/dataset_comparison/`（4）：`eight_summary`、`matched_by_recording`、`matched_counts`、`matched_scores`。

**核实保留 18 份**

| 保留依据 | 文件 | 防冲突边界 |
| --- | --- | --- |
| [实验记录](EXPERIMENTS.md)直接引用，涉及历史对照、负结果与停止依据（13） | `ads/dataset_comparison/` 的 `four_domain_equal_budget`、`tail_discovery`、`diagnostic_cost`、`joint_response`、`matched_flow_pairs`、`mechanism_totals`、`recorded_regression`、`tangent`；`closed_loop/handback_pilot_ablation`；`hierarchical_world_model/.../conformal_handover/missed_cases`；`.../style_takeover/{benchmark_a_4domain,seam_4domain}`；`evt/dataset_comparison/source_yields` | 仅供追溯，不用于论文表 |
| 冻结排重来源（2） | `exiD_added_events.csv`、`rounD_added_events.csv` | 受 R6 保护 |
| 历史文件指纹（1） | `method_freeze.json` | [目录 README](../results/ads/dataset_comparison/README.md) 已说明部分批次已退出 |
| 首次开封门控与未通过项（1） | `conformal_handover/blind_gates.csv` | 不得改写首次开封结论 |
| 测试动态读取（1） | `style_takeover/benchmark_b_4domain.csv` | 表 III 使用 [M2-Final](../results/hierarchical_world_model/dataset_comparison/handover_deepening/integrated/)，不得用本表替代 |

### 3.3 受锁定而保留的旧口径数据与历史图件

| 类别 | 路径 | 锁定依据 | 现状 |
| --- | --- | --- | --- |
| 阶段 10 固定 32 例 / 7,500 场景旧区间表 | `closed_loop/acceptance_{outcomes,paired_effects,risk_causal_strata}.csv`、`cross_world_{outcomes,paired_effects}.csv` | `closed_loop_acceptance_report --verify`、`cross_world_robustness --verify` | [results/README.md](../results/README.md) 已注明仅供原协议复核，不得替代表 VI–VII |
| 阶段 10 固定 32 例静态图 | `figures/ads/dataset_comparison/closed_loop/{acceptance_orthogonal_safety,acceptance_risk_causal_matrix,cross_world_robustness,discovery_and_supply_curation}.png` | 仍被 [figures/README.md](../figures/README.md) 索引 | 已在该 README 加隔离说明，正文用 `repair_holdout.png`、`repair_overlap.png` |
| 单域早研评价与搜索目录 | `exiD/carl/independent`（83.8 MB）、`rounD/flow_planner/independent`（39.2 MB）、`inD/vector_planner/evaluation`（37.1 MB）、`highD/carl/repair/independent`（36.3 MB）、`highD/diffusion_planner/repair/independent`（7.9 MB）、三域 `diagnostic_search/`（117.5 MB） | `quota_spectrum.py`、`matching_search.py`、`quota_isolation.py`、`closed_loop_discovery.py` 与 `reserved.csv.gz` | 保留；另有 4 个 `reserved.csv.gz` 与 4 个 rounD 搜索身份清单已在 `frozen_exclusions verify` 输出的历史缺失源清单中，属清理前既有状态 |

---

## 4. 逐目录复核

### 4.1 `ads/`（112.4 MB，409 文件）
预训练权重 3 份共 108.5 MB，源码与测试约 2.8 MB。唯一零导入文件 [base_training.py](../ads/carl/exiD/base_training.py) 已被 `results/ads/exiD/carl/README.md` 登记为独立重建脚本，保留。`comparison/highD/plot_*.py` 为复绘入口，保留。第一轮仅清除缓存。

### 4.2 `diffusion/`（344 KB，29 文件）
全部模块均有代码或 [figures/README.md](../figures/README.md) 引用。[README](../diffusion/README.md) 已去掉对已删 `matched_*` 表的链接。保留。

### 4.3 `doc/`（280 KB，8 文件）
四份受保护文档、`colab_workflow.md`、`conference_paper_plan.md`、`current_exp.md` 与本文件。`current_exp.md` 首投 15/15 已完成，留作审稿返修备选方案。

### 4.4 `external_resources/`（6.7 MB，917 文件）
`upstream_code/` 与 `nuplan_workspace/third_party/` 的 3 个符号链接均有效。`tools.upstream_source` 复核通过。保留（R5）。

### 4.5 `figures/`（80.1 MB，102 文件）
91 张 PNG（29.7 MB）与 10 部 GIF（50.1 MB，被 `.gitignore` 忽略）。5 部论文版 GIF（约 23.0 MB）须保留供重绘事件帧。5 部历史修复演示 GIF（约 27.1 MB）为用户可选项（§7 Opt-2）。4 张固定 32 例图已在 README 隔离。

### 4.6 `hierarchical_world_model/`（2.2 MB，153 文件）
全部非测试模块均有引用。[README](../hierarchical_world_model/README.md) 已把对已删表的链接改为现行 `integrated/spatial_factual.csv`、`highD/bridge/test_report.json` 等来源。`__pycache__/` 现仅余 Numba 缓存（§2.3）。

### 4.7 `HighwayEnv/`（460 KB，39 文件）
物理仿真底座，保留（R5）。

### 4.8 `lean4/`（28 KB，5 文件）
证明源码与 `verification.txt` 完整。本机未装 `lean`/`lake`，`check.sh` 未运行。

### 4.9 `manuscript/`（171.9 MB，401 文件）
现行主稿 `中文初稿+v9.docx`（4.9 MB）与 `v9+补充材料.docx`（8.2 MB）保留。旧稿 `v1`–`v8` 与 `_v4`、`v8_补充材料`、`研究记录`（约 29.0 MB）、`分章节初稿/`（33.8 MB）、`10.1109_tits.2025.3649971.pdf`（14.5 MB）、`插图/`（32.2 MB，含 `.vsdx`/`.pptx`/`.svg` 可编辑源图）全部保留。`my_ieee_paper/`（49.1 MB，独立 Git 仓库，`.git/` 32.3 MB、`build/` 13.5 MB、空目录 `myfigures/`）已由 [.gitignore](../.gitignore) 屏蔽，仍在本地。

### 4.10 `natural_dataset/`（16.1 GiB，1,027 文件）
highD `data/` 4.5 GB、`prepared/` 4.2 GB；exiD `data/` 5.1 GB；inD `data/` 1.7 GB；rounD `data/` 0.6 GB。三域 `maps/` 现仅余 `.osm`/`.xodr`（exiD 7.0 MB、inD 2.0 MB、rounD 1.6 MB），均被代码读取。[README](../natural_dataset/README.md) 已改写地图读取边界。航拍底图因硬链接实际仅约 58.6 MB，全部保留。

### 4.11 `normalizing_flow/`（648 KB，82 文件）
全部模块均有引用，保留。

### 4.12 `process_dataset/`（516 KB，45 文件）
全部模块均有引用，保留。

### 4.13 `results/`（11.2 GiB，114,929 文件）

**(a) `results/ads/`（6.6 GB，111,341 文件）**

| 路径 | 现状 | 处置 |
| --- | --- | --- |
| 阶段 13 全部 15 个产物目录（`results/` 内） | 合计 1,797.8 MB（27,718 文件），其中 `closed_loop/` 十个、`risk_quota/` 两个、`handover_deepening/` 三个 | 汇总表、回执与摘要全部保留 |
| `…/search_controlled_ablation/` | 992.0 MB（13,316 文件）：`traces/` 877.1 MB、`progress.pkl` 97.7 MB、汇总 0.02 MB | 重型分片不受哈希校验（§2.3），已备份 `gdrive:FITWMAMS/checkpoints/p0_6`，见 §7 Opt-1 |
| `…/matched_scale_repair_verification/` | 531.5 MB（835 文件）：两个 `pool/` 共 515.6 MB | 已备份 `p0_7`、`p1_1`，见 Opt-1 |
| `…/search_to_handback_conversion/` | 168.1 MB（11,675 文件）：`shards/` 161.1 MB | 已备份 `p1_2`，见 Opt-1 |
| `…/avoidability_library_audit/` | 3.5 MB（813 文件），`audit.lock` 已删 | 逐例 JSON 已被 `.gitignore` 屏蔽 |
| `…/frozen_exclusions/` | 83.4 MB（5 文件） | R6，保留 |
| `highD/diffusion_planner/repair/braking/{early,student/coverage,student/B}` | 6.6 MB + 4.7 MB + 23.2 MB | 已瘦身，`B/candidate.pth` 保留（R3） |
| `inD/vector_planner/base_adaptation/{train_inputs,recovery_inputs}` | 630.5 MB | R7，保留（原计划 Tier 2B 项，复核后撤销） |
| `rounD/.../joint_sequence_refit/training_batches.npz`、`handback/native/replay/` | 118.1 MB + 75.9 MB | R7，保留（同上） |
| `highD/safety/retention/` | 196.6 MB | R7，保留（同上） |
| 单域早研评价与搜索目录 | 见 §3.3 | 保留 |
| `highD/training_inputs/` | 67.6 MB（394 文件） | 被 6 个脚本引用，保留 |

**(b) `results/hierarchical_world_model/`（4.2 GB，2,889 文件）**：`exiD/slots/`（3.3 GB）、`inD/slots/`（178.3 MB）、`rounD/execution/`（474.6 MB）共 3.95 GB，被 `ads/common/*`、`hierarchical_world_model/*` 与 [colab_bundle.py](../tools/colab_bundle.py) 依赖，Drive `datasets/` 另有副本，默认保留（Opt-4）。`dataset_comparison/` 已删 13 份旧表。`conformal_audit/` 17.0 MB（1,040 文件），逐例 JSON 已被 `.gitignore` 屏蔽。

**(c) `results/normalizing_flow/`（296.5 MB，344 文件）**：冻结权重与观测，保留（R4）。

**(d) `results/evt/`（94.7 MB，286 文件）**：`risk_validation/execution/` 已删；`dataset_comparison/` 已删 4 份 `source_*`，保留 `source_yields.csv` 与六份标定表。

**(e) `results/diffusion/`（36.9 MB，68 文件）**：`dataset_comparison/` 现仅余 `paired_reference_accuracy.csv` 与 `position_scores.csv`；`highD`、`rounD` README 已改链接。

### 4.14 `tools/`（232 KB，21 文件）
5 个 Colab 协同文件与 4 个测试文件；`exp1`–`exp10` 已移除；[README](../tools/README.md) 已登记 Colab 工具。

### 4.15 根目录与 `.git/`
`.git/` 814.2 MB，历史未重写。[.gitignore](../.gitignore) 已增阶段 13 逐例 JSON 与 `manuscript/my_ieee_paper/` 规则。`.vscode/settings.json` 保留。

---

## 5. 回归复核记录与后续守门命令

### 5.1 第一轮清理后实测

| 检查 | 结果 |
| --- | --- |
| `submission_audit --verify` | 通过，9/9 表、420 行 |
| `ads/README.md` 其余 8 条只读复算 | 全部通过（8/8） |
| `frozen_exclusions verify` | 通过：4 域 8,221 个来源，自然与配额池各 7,500 行均 0 缺失 |
| `tools.upstream_source` / `tools.external_workspace` | 通过：Flow-Planner `366df76`、CaRL `2677d14`、nuPlan devkit `e924167`，3 个符号链接有效 |
| `pytest -q -p no:cacheprovider` | **1,234 passed**（219.85 s，0 失败；清理前基线 1,143，增量来自阶段 13 新测试，减量来自移除 `exp1`–`exp10` 断言） |
| 全仓相对 Markdown 链接 | 无新增断链（既有 2 处见 §2.3） |
| 已删 33 表引用 | 全仓 `.py` 零引用，非受保护 `.md` 零残留 |
| `lean4/check.sh` | 本机无 `lean`/`lake`，未运行 |

### 5.2 后续每次清理必跑

```bash
PY="conda run -n tread env PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 python"
$PY -m ads.comparison.submission_audit --verify
$PY -m ads.comparison.quota_cache
$PY -m ads.comparison.quota_spectrum report
$PY -m ads.comparison.closed_loop_discovery_report --verify
$PY -m ads.comparison.discovery_alignment summarize --verify
$PY -m ads.comparison.closed_loop_acceptance_report --verify
$PY -m ads.comparison.cross_world_robustness --verify
$PY -m ads.comparison.natural_repair_eval acceptance --verify
$PY -m ads.comparison.natural_repair_eval cross_world --verify
$PY -m ads.comparison.frozen_exclusions verify
$PY -m tools.upstream_source && $PY -m tools.external_workspace
$PY -m pytest -q -p no:cacheprovider
```

删除 `results/ads/` 下任何历史明细前，先保存 `frozen_exclusions verify` 的四域计数与 `sha256`，删除后核对严格相等。

---

## 6. Git 状态与提交建议

当前 `git status -s` 共 98 项：22 项修改、33 项删除、43 项未跟踪（展开为 209 个文件，其中 `results/` 下对 Git 可见的仅 17.06 MB）。1,833 个逐例 JSON 与 `manuscript/my_ieee_paper/` 已被屏蔽。

建议分两次提交（本次未执行任何提交）：

1. **阶段 13 实验与稿件**：16 份审计与重训脚本及测试、5 份 `tools/colab_*` 文件、阶段 13 汇总表与回执、`doc/` 四份更新、`manuscript/中文初稿+v9.docx`。
2. **第一轮清理**：33 份已删表、`.gitignore`、13 份 README 改动、本文件。

---

## 7. 保留范围

| 编号 | 内容 | 首轮估算体量 | 保留依据 |
| --- | --- | ---: | --- |
| Opt-1 | 阶段 13 重型分片：`search_controlled_ablation` 的 `traces/` 与 `progress.pkl`（975 MB）、两个 `pool/`（515.6 MB）、`search_to_handback_conversion/shards/`（161.1 MB），共约 1.65 GB / 25,229 文件 | 1.65 GB | 用户明确保留全部原始分片。保留本地权重、逐例评价、回执和汇总表。首轮登记的备份位置为 `gdrive:FITWMAMS/checkpoints/`。 |
| Opt-2 | `manuscript/` 旧稿与分章节稿、参考 PDF、`my_ieee_paper/build/`、5 部历史 GIF、4 张固定 32 例 PNG | 约 211 MB | 用户明确保留全部稿件。投稿工程、可编辑源图和图件一并保留。 |
| Opt-3 | 单域早研评价与搜索目录（§3.3），需先锁定 `frozen_exclusions` | 约 384 MB | 建议保留 |
| Opt-4 | `hierarchical_world_model` 的 `slots/` 与 `execution/` | 3.95 GB | 建议本地保留，供审稿返修与新场景补测 |

重复复核可将 `NUMBA_CACHE_DIR` 指向仓库外的临时目录，避免在源码目录中生成缓存。
