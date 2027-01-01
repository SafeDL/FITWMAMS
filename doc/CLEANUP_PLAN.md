# FITWMAMS 全仓逐文件深度清理计划

> **第三轮核验结果（2027-01-01）**　不计根目录 `.git/` 和 3 个符号链接，普通文件从 **92,675** 减至 **89,847**。移除 **2,828 个文件，合计 562.14 MiB**（按文件长度计算），其中 Git 跟踪 17 个。清理后项目约 **26.08 GiB**。第 1 节为执行前快照，第 4、5 节记录实际去留。第 6 节的稿件和图件全部保留，后续变动仍须逐项明确授权。

> **规范依据**　[CLEAN.md](CLEAN.md) · [INVARIANTS.md](INVARIANTS.md)（§7 正式白名单、§14 科技论文导向、§16 务实复现、§17–§19 安全清理、§20 论文插图与版式保护）· [results/README.md](../results/README.md) · [figures/README.md](../figures/README.md)
> **主稿对齐**　当前活跃主稿为 [中文初稿+v10.docx](../manuscript/中文初稿+v10.docx)（`6.19 MiB`，含 4 域 × 4 套代表性策略 `highD DP-B`、`exiD CaRL`、`rounD FP`、`inD VP`），历史稿件与实验台账 [EXPERIMENTS.md](EXPERIMENTS.md) 仅作溯源。

---

## 1. 第三轮清理前盘点与前两轮清理摘要

### 1.1 清理前顶层目录体量（2027-01-01）

| 顶层路径 | 文件数 | 逻辑体量 | 当前状态 |
| --- | ---: | ---: | --- |
| [natural_dataset/](../natural_dataset/) | 1,027 | 16.40 GiB | 四域轨迹、底图、`.osm`/`.xodr` 地图，全部保留 |
| [results/](../results/) | 88,869 | 9.88 GiB | 含权威结果、冻结排重、阶段 13 产物及 Tier 0/1 候选 |
| [manuscript/](../manuscript/) | 385 | 156.47 MiB | 含 `v10` 主稿、旧稿、分章节初稿、`my_ieee_paper/` 及参考图 |
| [ads/](../ads/) | 641 | 113.29 MiB | 3 份预训练权重 `108.5 MiB` + 源码 + `232` 个 `.pyc` |
| [figures/](../figures/) | 104 | 80.24 MiB | `93` 张 PNG（`30.04 MiB`）+ `10` 部 GIF（`50.10 MiB`）+ `README.md` |
| [external_resources/](../external_resources/) | 1,028 | 5.31 MiB | 上游源码快照（R5 保护）+ `111` 个 `.pyc` |
| [hierarchical_world_model/](../hierarchical_world_model/) | 245 | 2.80 MiB | 源码与测试 + `92` 个 `.pyc` |
| [normalizing_flow/](../normalizing_flow/) | 144 | 0.74 MiB | 源码与测试 + `62` 个 `.pyc` |
| [HighwayEnv/](../HighwayEnv/) | 71 | 0.67 MiB | 仿真底座（R5 保护）+ `32` 个 `.pyc` |
| [process_dataset/](../process_dataset/) | 68 | 0.54 MiB | 源码与测试 + `23` 个 `.pyc` |
| [diffusion/](../diffusion/) | 42 | 0.36 MiB | 源码与测试 + `13` 个 `.pyc` |
| [doc/](../doc/) | 8 | 0.25 MiB | 4 份受保护规范 + 4 份辅助规划/记录文档 |
| [tools/](../tools/) | 33 | 0.23 MiB | Colab 工具与测试 + `12` 个 `.pyc` |
| [lean4/](../lean4/) | 5 | 0.02 MiB | 形式化核验源码与 `verification.txt`（R5 保护） |
| 根目录 5 文件（`.gitignore`、`.gitattributes`、`AGENTS.md`、`pytest.ini`、`.vscode/settings.json`） | 5 | ~0.01 MiB | 全部保留 |
| **合计（不含 `.git/`）** | **92,675** | **26.63 GiB** | **全仓相对 Markdown 断链数：0** |
| `.git/` | — | **828 MiB** | `1,634` 个松散对象（`22.05 MiB`）+ `3` 个 pack（`803.65 MiB`），`garbage=0` |

### 1.2 第三轮开始时的 Git 工作区快照（41 项）

- **已修改（5 项）：** `doc/CLEANUP_PLAN.md`、`doc/EXPERIMENTS.md`、`doc/INVARIANTS.md`、`doc/RESEARCH.md`、`doc/current_exp.md`
- **已删除（25 项）：** `manuscript/中文初稿_v4.docx` 及 `manuscript/插图/` 下 24 份旧草图/搬迁文件
- **未跟踪（11 项）：** `figures/ads/dataset_comparison/closed_loop/four_domain_repair_summary.png`、`figures/hierarchical_world_model/handover_deepening/controlled_counterfactual_audit.png`、`manuscript/中文初稿+v10.docx`、`manuscript/论文修订意见.pdf`、以及迁入 `manuscript/插图/参考图片/` 的 7 张 PNG

### 1.3 已完成的前两轮清理摘要

| 轮次 | 主要清理项 | 释放规模 | 核验结果 |
| --- | --- | --- | --- |
| 第一轮 | `natural_dataset/{exiD,inD,rounD}/maps/` 下 `30` 个 `.osgb`/`.fbx` + `2` 个 `.url`；`braking/{early,student/coverage}` 瘦身（−840 文件）；`33` 份零引用旧冲突表；`results/evt/highD/risk_validation/execution/`（−7,720 文件）；`colab_runner.py` 移除 `exp1`–`exp10`；`.git repack -d` | 约 **1.50 GB**（−8,725 文件） | `submission_audit` 9/9、8 条只读复算、`frozen_exclusions`、1,234 项测试全通过 |
| 第二轮 | `search_controlled_ablation/{traces,progress.pkl}`（−13,146 文件，Drive `p0_6` 已备）；`search_to_handback_conversion/shards/`（−11,669 文件，Drive `p1_2` 已备）；`highD/rounD` 旧输入 `768` 份；`highD` 重复配置 `3` 份；`highD` 交通世界逐帧冗余 `438` 份；四域 `paired_*` `32` 份；`diffusion` 旧表 `4` 份；Numba 缓存 `74` 份 | 约 **1.19 GB + 67.4 MiB** | `submission_audit` 9/9、12 项只读检查逐字节一致、1,234 项测试全通过、`Lean 4.36.0` 临时副本通过 |

> **既有复现限制**　 `P1-3`（`avoidability_library_audit/roster_manifest.json`）记录的脚本摘要 `4829f997…` 与当前 [avoidability_library_audit.py](../ads/comparison/avoidability_library_audit.py)（`79a9e44e…`）不同，直接运行 `summarize` 会停在版本校验；冻结名单、803 份逐例记录与五套策略汇总计数已单独核对一致。

---

## 2. 清理原则与七条绝对保留红线（R1–R7）

1. **严格按版本替代与依赖关系删留**（[INVARIANTS.md](INVARIANTS.md) §19）：严禁按单指标好坏筛选或删除同一最新正式版本内的对照、权衡与停止依据；确认无用的冗余直接删除，不换名留存、不建转发（[CLEAN.md](CLEAN.md) §3.2）。
2. **保护论文机制图、现有数据图与版式**（[INVARIANTS.md](INVARIANTS.md) §20）：涉及 `manuscript/`、`figures/` 的任何删除、归档或替换动作（即下述 **Tier 2**），均须由用户逐项明确授权。
3. **混合目录只拆不留**：不因少量活跃文件有用而整批保留无关中间产物。
4. **防新旧数据冲突**：已被最新权威源取代且零运行依赖的旧口径汇总优先清理，避免后续写作或审稿复核误引。

| 红线 | 绝对保留资产 | 锁定依据 |
| --- | --- | --- |
| **R1** | 正式白名单九表及其只读复算输入，含 `highD_support306/training/weights.pth` | [ads/README.md](../ads/README.md) 9 条 `--verify` 命令 |
| **R2** | `results/ads/*/*/closed_loop/{discovery,supply}/` 下 `progress.pkl` 与 `traces/*.pkl.gz` | `receipt.json` SHA-256 锁定（`closed_loop_discovery_report.py`、`discovery_alignment.py`、`search_lineage.py`、`search_allocation.py`） |
| **R3** | 策略排序对照权重：highD `official/conservative/early/recent`、`braking/student/B/candidate.pth`；exiD `base.pth`、`Natural-Keep-Only`、`Pure-Weight Tail-Repaired`、`imitation/Full`；inD `candidate.pth`、`weights_{400,800}.pth`；rounD `natural_keep`、`tail_repaired` | `hierarchical_world_model/comparison/deepening_pillars.py` L683–730 |
| **R4** | 运行时冻结权重与观测：`ads/*/artifacts/*.pth`（`108.5 MiB`）、四域 M1 Flow/Diffusion 权重、`results/normalizing_flow/{exiD,inD}/observations/`（`116.0 MiB`）、M2 权重、`highD/bridge/intervention_traces.npz` | `curved_flow.py`、`curved_consistency.py`、`curved_qualification.py`、`cross_domain_seal.py` |
| **R5** | [external_resources/](../external_resources/)、[HighwayEnv/](../HighwayEnv/)、[lean4/](../lean4/) | `tools/upstream_source.py` 树哈希、3 个有效符号链接与形式化核验源码 |
| **R6** | [frozen_exclusions/](../results/ads/dataset_comparison/closed_loop/frozen_exclusions/)（`83.35 MiB`，5 文件）及其 `manifest.json` 登记的 **8,221 个来源文件**（`exiD` 3,077 / `highD` 2,940 / `inD` 1,124 / `rounD` 1,095） | `python -m ads.comparison.frozen_exclusions verify`（高占比锁定子树：`exiD/carl/repair` 2,254、`highD/diffusion_planner/closed_loop` 1,624、`highD/carl/closed_loop` 1,050、`rounD/flow_planner/closed_loop` 897、`inD/vector_planner/closed_loop` 838、`exiD/carl/closed_loop` 632、`risk_quota/*_conditional_knots` 256、`inD/base_admission` 99、`rounD/diagnostic_search` 81、`exiD/diagnostic_search` 79、`highD/safety/discovery` 57、`highD/diffusion_planner/repair` 59、`inD/diagnostic_search` 36、`inD/repair` 35、`highD/carl/repair` 23、`inD/base_adaptation` 22） |
| **R7** | 活跃代码与测试直接读取的输入与权重：`inD/vector_planner/repair/20260926/*/weights_250.pth`、`inD/vector_planner/base_adaptation/{train_inputs,recovery_inputs}/`（`630.40 MiB`）、`rounD/flow_planner/repair/observed_routes/joint_sequence_refit/training_batches.npz` + `handback/native/replay/`、`highD/safety/retention/`（`196.37 MiB`）、`style_takeover/benchmark_b_4domain.csv` | `development.py`、`handback_training.py`、`joint_sequence_refit.py`、`handback_native.py`、`retention.py`、`test_style_takeover.py` |

---

## 3. 第三轮清理总览

| 层级 | 处理范围 | 移除文件 | 文件长度合计 |
| --- | --- | ---: | ---: |
| Tier 0 | Python 缓存、过时汇总与计时记录 | 583 | 4.05 MiB |
| Tier 1 | 已核对的归档分片及重复中间数据 | 2,245 | 558.10 MiB |
| Tier 2 | 保留全部稿件、科研图、回放、文档与独立子仓库。在图件索引补登记两张已有正文图 | 0 | 0 |
| Tier 3 | 保留源码、原始数据、权重、正式对照、关键负结果及复核依赖 | 0 | 0 |

合计按原始字节计算。空目录及根仓库 Git 对象重打包另计。

## 4. Tier 0｜已清理的缓存、过时文件与空目录

### 4.1 Python 字节码缓存（577 文件 / 4.04 MiB）

| 顶级目录 | `.pyc` 文件数 | 体积 | 清理方式 |
| --- | ---: | ---: | --- |
| `ads/` | 232 | 1,734.2 KiB | 删除 `**/__pycache__/`（可再生，`.gitignore` 已屏蔽） |
| `external_resources/` | 111 | 546.7 KiB | 同上 |
| `hierarchical_world_model/` | 92 | 994.3 KiB | 同上（注意后续跑测试时设 `NUMBA_CACHE_DIR=/tmp/numba_cache` 防 `.nbc`/`.nbi` 再生） |
| `normalizing_flow/` | 62 | 289.7 KiB | 同上 |
| `HighwayEnv/` | 32 | 289.5 KiB | 同上 |
| `process_dataset/` | 23 | 144.9 KiB | 同上 |
| `diffusion/` | 13 | 94.7 KiB | 同上 |
| `tools/` | 12 | 44.3 KiB | 同上 |

### 4.2 已删除的过渡表与计时记录（6 文件 / 4.2 KiB）

| 文件路径 | 体积 | 处置 | 核对依据 |
| --- | ---: | --- | --- |
| `results/ads/dataset_comparison/generated_panel_failure_enrichment.csv` | 0.9 KiB | 已删除 | 早期面板不能替代独立核心层。正式配对取[投稿统计](../results/ads/dataset_comparison/closed_loop/paired_score_statistics.csv)，旧表无读取依赖 |
| `results/hierarchical_world_model/dataset_comparison/handover_deepening/convergence/style_seam_comparison.csv` | 2.5 KiB | 已删除 | 历史风格对照的派生输出。保留[联合验证](../results/hierarchical_world_model/dataset_comparison/handover_deepening/integrated/)和仍由程序读取的基线表 |
| `results/hierarchical_world_model/dataset_comparison/handover_deepening/conformal_audit/highD/timing_chunk_0000.csv` | 0.2 KiB | 已删除 | 按批次生成的计时记录，不参与结果汇总 |
| `results/hierarchical_world_model/dataset_comparison/handover_deepening/conformal_audit/exiD/timing_chunk_0000.csv` | 0.2 KiB | 已删除 | 同上 |
| `results/hierarchical_world_model/dataset_comparison/handover_deepening/conformal_audit/rounD/timing_chunk_0000.csv` | 0.2 KiB | 已删除 | 同上 |
| `results/hierarchical_world_model/dataset_comparison/handover_deepening/conformal_audit/inD/timing_chunk_0000.csv` | 0.2 KiB | 已删除 | 同上 |

### 4.3 空目录与 Git 无损重打包

移除 96 个清空的 `__pycache__/` 和无源文件引用的空目录 `manuscript/my_ieee_paper/myfigures/`。根仓库执行 `git repack -d` 后，松散对象从 1,634 个降至 1,261 个。全部 28,480 个对象 ID 及引用前后一致，`git fsck --full --no-dangling` 通过。未清理不可达对象或改写历史。

---

## 5. Tier 1｜逐项核验与处理结果

归档位置与匹配池复算命令见[补充实验分片的恢复与复核](../results/README.md#补充实验分片的恢复与复核)。每个匹配池的 207 个文件均已归档，保留本地协议、两套准入名单、计费表及封存回执。复算匹配池需恢复原始批次，程序继续逐批验证其 SHA-256。

| 项目 | 核查范围 | 移除文件 | 去留依据 |
| --- | --- | ---: | --- |
| T1-1 | [highD 支持内 306 例验证池](../results/ads/dataset_comparison/closed_loop/matched_scale_repair_verification/highD_support306/pool/) | 200 | 长尾、自然各 100 个输入批次。归档回读和 SHA-256 核对通过。保留训练权重、选材记录和评价分片 |
| T1-2 | [rounD 匹配保持对照](../results/ads/dataset_comparison/closed_loop/matched_scale_repair_verification/rounD_keep_verify/pool/) | 200 | 同上。两池本地合计减少 501.15 MiB |
| T1-3 | `results/ads/highD/safety/scenarios/` | 0 | 3,072 个 NPZ 逐个匹配[封存摘要](../results/ads/highD/safety/streams.csv)。[开发门控](../ads/comparison/natural_repair_dev_gate.py)和[机制对照](../ads/comparison/highD/traffic_modes.py)按实例读取，测试期间也读取了这些场景。另有标定、结点对照各 256 个文件在本轮开始前已缺失 |
| T1-4 | [四域受控反事实](../results/hierarchical_world_model/dataset_comparison/handover_deepening/conformal_audit/) | 1,024 | 逐个核对归档中的分片和四份冻结协议。从云端恢复后复算的 8 张 CSV 与本地逐字节一致。保留协议和全部表 |
| T1-5 | [五套 ADS 动作库](../results/ads/dataset_comparison/closed_loop/avoidability_library_audit/) | 803 | 按相对路径、长度和 Drive MD5 核对 813 个文件。原始动作 JSON 已归档，保留其余 10 份文件。按名单核对 803 条结局与五组统计，既有脚本版本差异见第 1 节 |
| T1-6 | `results/normalizing_flow/rounD/baselines/single_stage_flow/` | 0 | [分布与固定初态对照](../normalizing_flow/rounD/compare_flows.py)直接校验两套权重和资产清单。等参数对照的研究问题不同，四份文件均保留 |
| T1-7 | [highD 历史交互验证](../results/hierarchical_world_model/highD/evidence/) | 3 | 删除 `candidate_events.csv`、`natural_population_factual_cdf.csv`、`current_road_maneuver_events.csv`。已核实 43,078 个候选的 108 行分组统计与 282 条入选记录，复核两组各 9,841 个场景的误差分布、逐录像换道率与形态分布样本数。保留 167 份文件，包括冻结输入、文档直链和原始动作分布 |
| T1-8 | `results/evt/*/source_ranking/` | 12 | 从 exiD 扩展到其余三域。四域 `selected.csv` 均保留对应候选字段及全部执行窗口，[跨域合表](../results/evt/dataset_comparison/source_yields.csv)覆盖 51 条汇总，最大数值差小于 10⁻¹⁴。删除各域 `candidates.csv`、`yields.csv` 和 exiD、rounD 的 `history.csv.gz`、`pressure_windows.csv.gz`。保留逐例结局、对照、分层、拒绝记录和协议 |
| T1-9 | `results/evt/{exiD,inD}/execution/` | 0 | 126 个文件全部被测试读取，并与[槽位提取](../process_dataset/exid_ind/curved_slots.py)的冻结摘要逐一匹配。[重拟合](../process_dataset/comparison/refit_evt.py)也直接读取。两域全量标定、留出校准与四域汇总均在临时目录复算通过 |
| T1-10 | `results/hierarchical_world_model/exiD/qualification/repair_keep_qualification/` | 3 | [历史排重](../ads/common/cross_domain_materials.py)读取 `natural.json` 和 `natural_instances.json`，896 对身份与历史排除集逐一相符。保留二者，移除旧准入尝试表、分布表和参考轨迹。原准入面板已无法直接重放。[现行 CaRL 保持样本](../ads/carl/exiD/highway_materials.py)与开发面板不受影响 |

> **注（明确不列入 Tier 1 的大目录）：** `results/ads/dataset_comparison/risk_quota/{base,natural_base}/`（`44.49 MiB` / 7,500 文件）被 `quota_report.py` 与 `quota_spectrum.py` 读取，暂保留；`results/ads/highD/diffusion_planner/repair/braking/`（`57.39 MiB`）含 R3 权重 `candidate.pth` 与 32 个 R6 排重文件，保留；`results/ads/highD/training_inputs/`（`66.89 MiB`）含 11 个 R6 排重文件并被 3 个脚本引用，保留。

---

## 6. Tier 2｜稿件、图件与文档逐文件清单（严守 `INVARIANTS.md §20`，须用户授权）

### 6.1 `manuscript/` 全部文件与目录（156.47 MiB，385 文件）

#### （a）活跃与必备源件（建议**全部保留**，共 24.69 MiB）

| 路径 | 体积 | 角色 |
| --- | ---: | --- |
| `manuscript/中文初稿+v10.docx` | 6.19 MiB | **当前活跃定稿**（内嵌 `image1..4.png` 为独有机制图，`image12` 对应下方参考图） |
| `manuscript/中文初稿+v9.docx` | 4.92 MiB | `INVARIANTS.md` §17 基线参照稿 |
| `manuscript/中文初稿+v9+补充材料.docx` | 8.23 MiB | 配套补充材料（引用 20 张仅补充材料 PNG） |
| `manuscript/论文修订意见.pdf` | 4.62 MiB | 作者修订意见原件 |
| `manuscript/插图/PPT插图.pptx` | 0.32 MiB | 原始可编辑机制图源文件（已恢复至 `HEAD`） |
| `manuscript/插图/参考图片/exid_handback_birdseye.png` | 0.33 MiB | **高危防误删！** 经 SHA-256 核实为 `v10.docx` `图 12`（`word/media/image12.png`）原图 |
| `manuscript/my_ieee_paper/` 核心源码（`main.tex`、`refs.bib`、`IEEEtran.*`、`sections/`、`authors/`、`IEEE-Transactions-LaTeX2e-templates-and-instructions/`） | 3.31 MiB | 英文 LaTeX 投稿工程源码 |

#### （b）历史完整草稿与记录（10 文件，26.10 MiB，全部可选归档至外部或删除）

| 文件路径 | 体积 | 说明 |
| --- | ---: | --- |
| `manuscript/中文初稿+v1.docx` | 3.01 MiB | 早期全稿，已被 `v10` 替代 |
| `manuscript/中文初稿+v2.docx` | 2.04 MiB | 同上 |
| `manuscript/中文初稿+v3.docx` | 1.43 MiB | 同上 |
| `manuscript/中文初稿+v4.docx` | 2.00 MiB | 同上（注意 git 跟踪的 `中文初稿_v4.docx` 已删，此处为 `+v4`） |
| `manuscript/中文初稿+v5.docx` | 3.41 MiB | 同上 |
| `manuscript/中文初稿+v6.docx` | 5.96 MiB | 同上 |
| `manuscript/中文初稿+v7.docx` | 3.92 MiB | 同上 |
| `manuscript/中文初稿+v8.docx` | 2.50 MiB | 同上 |
| `manuscript/中文初稿+v8_补充材料.docx` | 1.81 MiB | 旧版补充材料，已被 `v9+补充材料.docx` 替代 |
| `manuscript/研究记录.docx` | 0.04 MiB | 早期 Word 笔记 |

#### （c）`manuscript/分章节初稿/` 全部 23 文件（33.78 MiB，可选归档/删除）

| 文件名 | 体积 | 类别 |
| --- | ---: | --- |
| `文献调研+20260626.pdf` | 26.30 MiB | 早期文献调研大 PDF（占本目录 78% 体积） |
| `文献调研+20260830.pdf` | 0.37 MiB | 文献调研更新版 |
| `insights+20260911.pdf` | 0.80 MiB | 阶段研究笔记 PDF |
| `研究方案整理+20260626.pdf` / `研究方案整理+20260926.pdf` | 0.04 / 0.36 MiB | 早期方案 PDF |
| `研究方法框架+20260826.docx` | 0.06 MiB | 早期框架草稿 |
| `绘图参考.docx` | 1.96 MiB | 早期绘图风格参考 |
| `中文初稿+v3_引言重构_IEEE双栏修订.docx` / `中文初稿+v3_第2_3部分修订.docx` | 1.42 / 1.42 MiB | `v3` 局部修订副本 |
| `exprimental+v1.docx` ~ `exprimental+v5.docx`（5 文件） | 0.05/0.05/0.04/0.05/0.03 MiB | 早期实验草稿 |
| `introducion+v1.docx` ~ `introducion+v3.docx`（3 文件） | 0.16/0.04/0.04 MiB | 早期引言草稿 |
| `Method_Chain_2_Figure_Plan.docx` | 0.20 MiB | 旧绘图规划 |
| `Section_II_问题定义与全文符号表.docx` | 0.04 MiB | 早期符号草稿 |
| `交通仿真因果反应增强修改计划.docx` | 0.26 MiB | 阶段改造计划 |
| `方法论A_长尾交互事件挖掘_公式精简排版版.docx` | 0.03 MiB | 早期方法 A 草稿 |
| `方法论B_事实保持的交互式交通测试环境_精简修订版.docx` | 0.04 MiB | 早期方法 B 草稿 |
| `方法论_C_策略反馈驱动的多失效域搜索与闭环修复.docx` | 0.04 MiB | 早期方法 C 草稿 |

#### （d）外部参考 PDF 与 LaTeX 构建产物（59.46 MiB）

| 路径 | 体积 | 文件数 | 说明与建议 |
| --- | ---: | ---: | --- |
| `manuscript/10.1109_tits.2025.3649971.pdf` | 14.52 MiB | 1 | 外部 IEEE T-ITS 范文 PDF；如不再需本地留档可删 |
| `manuscript/my_ieee_paper/build/` | 13.43 MiB | 10 | 可再生 LaTeX 编译产物（`.pdf`/`.aux`/`.log` 等），可安全清空 |
| `manuscript/my_ieee_paper/.git/` | 31.51 MiB | 292 | 独立子仓库 Git 历史（已被根 `.gitignore` 屏蔽）；若需保留英文稿版本历史勿删 |

#### （e）`manuscript/插图/参考图片/` 其余 18 张参考 PNG（9.20 MiB，不含 `exid_handback_birdseye.png`）

- 大体积素材（5 张，8.10 MiB）：`随机噪声图.png`（`3.75 MiB`）、`cutin场景参考图.png`（`1.26 MiB`）、`灰色背景车.png`（`1.08 MiB`）、`cutin车辆.png`（`1.01 MiB`）、`ADS ego车辆.png`（`1.00 MiB`）——若无再绘制机制图需求可移至外部或删除。
- 小体积早期参考图（13 张，1.10 MiB）：`PCA分析重建场景与原始场景的一致性.png`（`68.2 KiB`）、`t-SNE分析重建场景与原始场景的一致性.png`（`39.0 KiB`）、`全文框架参考图1.png`（`170.4 KiB`）、`分析生成场景和原始场景的得分概率分布.png`（`34.6 KiB`）、`变道开始的时候原始速度和生成速度的状态分布.png`（`113.3 KiB`）、`变道结束的时候原始速度和生成速度的分布.png`（`106.2 KiB`）、`场景重建的指标分析.png`（`112.4 KiB`）、`扩散模型架构图.png`（`18.7 KiB`）、`框架图参考.png`（`132.4 KiB`）、`框架图参考2.png`（`101.6 KiB`）、`测试场景参考.png`（`32.1 KiB`）、`重建和原始场景的比较.png`（`185.8 KiB`）、`重建场景的速度和位置均方差.png`（`26.4 KiB`）。

---

### 6.2 `figures/` 全量 104 文件分类台账（80.24 MiB）

#### A 类：`v10` 正文现用原图（9 文件 / 3.60 MiB，**绝对保留**）

| `v10.docx` 槽位 | 仓库原图路径 | 体积 | 备注 |
| --- | --- | ---: | --- |
| `word/media/image5.png`（图 5） | `figures/evt/highD/highd_tail_interactions.png` | 240.2 KiB | 已登记 `figures/README.md` |
| `word/media/image6.png`（图 6） | `figures/normalizing_flow/rounD/round_conditional_futures.png` | 573.1 KiB | 同上 |
| `word/media/image7.png`（图 7） | `figures/hierarchical_world_model/handover_deepening/controlled_counterfactual_audit.png` | 153.4 KiB | 已登记 [图件索引](../figures/README.md#中文初稿-v10-新增引用) |
| `word/media/image8.png`（图 8） | `figures/hierarchical_world_model/handover_deepening/round_cascade_response.png` | 713.5 KiB | 已登记 |
| `word/media/image9.png`（图 9） | `figures/hierarchical_world_model/handover_deepening/highd_planner_ordering.png` | 266.5 KiB | 已登记 |
| `word/media/image10.png`（图 10） | `figures/ads/dataset_comparison/closed_loop/search_repeats.png` | 317.7 KiB | 已登记 |
| `word/media/image11.png`（图 11） | `figures/ads/inD/ind_search_diversity.png` | 830.1 KiB | 已登记 |
| `word/media/image13.png`（图 13） | `figures/ads/dataset_comparison/closed_loop/topology_paired_replays.png` | 442.3 KiB | 已登记 |
| `word/media/image14.png`（图 14） | `figures/ads/dataset_comparison/closed_loop/four_domain_repair_summary.png` | 146.8 KiB | 已登记 [图件索引](../figures/README.md#中文初稿-v10-新增引用) |

> 注：`v10.docx` 的 `image1..4.png` 为仅内嵌于 DOCX 的独有机制图（无仓库散图副本）；`image12.png` 对应 `manuscript/插图/参考图片/exid_handback_birdseye.png`。

#### B 类：`v9+补充材料.docx` 在用图（20 文件 / 8.65 MiB，建议保留）

`figures/normalizing_flow/highD/{highd_conditional_futures,highd_joint_motion,highd_neighborhood}.png` · `figures/ads/exiD/exid_search_diversity.png` · `figures/ads/highD/{highd_repair_mechanisms,highd_screening_quota,highd_search_allocation,highd_search_diversity,highd_search_lineage}.png` · `figures/ads/dataset_comparison/risk_quota/avoidable_failure_yield.png` · `figures/ads/dataset_comparison/closed_loop/{natural_repair_strata_12cell,repair_overlap,search_diversity}.png` · `figures/hierarchical_world_model/style_takeover/highd_style_response.png` · `figures/hierarchical_world_model/conformal_handover/{highd_factual_preservation,highd_selective_response}.png` · `figures/hierarchical_world_model/handover_deepening/{external_npc_comparison,highd_stimulus_response}.png` · `figures/evt/highD/highd_risk_tail.png` · `figures/evt/dataset_comparison/refit.png`

#### C 类：仅 `v9` 主稿曾用、`v10` 未选用图（5 文件 / 1.34 MiB，可选归档/删除）

| 文件路径 | 体积 | 说明 |
| --- | ---: | --- |
| `figures/ads/highD/highd_guidance_replay.png` | 348.7 KiB | `v10` 已改用 `exid_handback_birdseye.png` 展示交还案例 |
| `figures/ads/highD/highd_search_avoidability.png` | 504.1 KiB | `v10` 未嵌入 |
| `figures/ads/dataset_comparison/risk_quota/quota_yield.png` | 143.5 KiB | `v10` 未嵌入（数据保留在表 II） |
| `figures/ads/dataset_comparison/closed_loop/natural_repair_acceptance_core.png` | 171.0 KiB | `v10` 已改用 `four_domain_repair_summary.png` |
| `figures/hierarchical_world_model/handover_deepening/pillar3_stimulus_monotonicity.png` | 207.5 KiB | `v10` 已改用 `controlled_counterfactual_audit.png` |

#### D 类：阶段 10 固定 32 例旧口径静态图（4 文件 / 0.72 MiB，隔离或可选删除）

`figures/ads/dataset_comparison/closed_loop/` 下的 `acceptance_orthogonal_safety.png`（`226.8 KiB`）、`acceptance_risk_causal_matrix.png`（`184.7 KiB`）、`cross_world_robustness.png`（`167.0 KiB`）、`discovery_and_supply_curation.png`（`162.4 KiB`）。已于 `figures/README.md` 标明隔离；若确认不再回看阶段 10 旧图，可删除并同步 README。

#### E 类：已登记 `figures/README.md` 的单域/诊断备用 PNG（55 文件 / 15.73 MiB，默认保留）

- `figures/diffusion/`（16 文件）：`dataset_comparison/{paired_reference_accuracy,position_scores}.png`、`highD/{evaluation_diagnostics,training_curves}.png`、`{exiD,inD,rounD}/{evaluation_diagnostics,reference_reconstruction,sampling_diagnostics,training_curves}.png`
- `figures/evt/`（14 文件）：`highD/{evt_reliability,gpd_diagnostics,heldout_tail_diagnostics,joint_prior_reliability}.png`、`exiD/{evt_reliability,exid_risk_tail,exid_tail_interactions}.png`、`inD/{evt_reliability,ind_risk_tail,ind_tail_interactions}.png`、`rounD/{evt_reliability,round_risk_tail,round_tail_interactions,source_risk_and_evt}.png`
- `figures/normalizing_flow/`（10 文件）：`highD/method_comparison.png`、`exiD/{exid_conditional_futures,exid_joint_motion,exid_neighborhood}.png`、`inD/{ind_conditional_futures,ind_joint_motion,ind_neighborhood}.png`、`rounD/{round_joint_motion,round_neighborhood,source_distribution}.png`
- `figures/ads/`（10 文件）：`dataset_comparison/risk_quota/risk_exposure.png`、`dataset_comparison/closed_loop/{natural_repair_cross_world,repair_holdout}.png`、`highD/{highd_guidance_coverage,highd_handover_paths,highd_paired_replays,highd_search_efficiency}.png`、`exiD/exid_screening_quota.png`、`inD/ind_screening_quota.png`、`rounD/round_screening_quota.png`
- `figures/hierarchical_world_model/`（5 文件）：`style_takeover/{benchmark_b_seams_4domain,observability_contraction_4domain}.png`、`conformal_handover/horizon_sensitivity_4domain.png`、`handover_deepening/{coverage_and_cascade,pillar1_realism_matrix}.png`

#### F 类：GIF 动画（10 文件 / 50.10 MiB，全部已被 `.gitignore` 屏蔽）

| 组别 | 文件清单 | 体积 | 建议 |
| --- | --- | ---: | --- |
| 论文帧源 GIF（5 部） | `figures/ads/highD/{highD_CaRL,highD_Diffusion_Planner}.gif`、`exiD/exiD_CaRL.gif`、`rounD/rounD_Flow-Planner.gif`、`inD/inD_VectorPlanner.gif` | 23.01 MiB | **保留**（重绘事件帧底材） |
| 历史修复演示 GIF（5 部） | `exiD/tail_eliminated.gif`（`6.37 MiB`）、`inD/tail_eliminated_collision.gif`（`6.52 MiB`）、`rounD/tail_low_speed_rear_repaired.gif`（`6.21 MiB`）、`highD/tail_generated_carl_guided_tail_repaired_05604b4c8913.gif`（`4.12 MiB`）、`highD/tail_generated_rear_closing_repaired.gif`（`3.88 MiB`） | **27.09 MiB** | **高性价比可选删除项**（体积占 `figures/` 三分之一强） |

---

### 6.3 `doc/` 全部 8 个文件（272 KiB）

| 文件 | 体积 | 保护等级 | 建议 |
| --- | ---: | --- | --- |
| `doc/INVARIANTS.md` | 40.3 KiB | 需明确指令 | **保留**（含 §20 新规则） |
| `doc/RESEARCH.md` | 52.7 KiB | 需明确指令 | **保留** |
| `doc/EXPERIMENTS.md` | 27.3 KiB | 需明确指令 | **保留** |
| `doc/CLEAN.md` | 4.7 KiB | 需明确指令 | **保留** |
| `doc/CLEANUP_PLAN.md` | 本文件 | 维护文档 | **保留** |
| `doc/colab_workflow.md` | 31.9 KiB | 普通文档 | **保留**（远程 Colab 运维指南） |
| `doc/conference_paper_plan.md` | 21.3 KiB | 普通文档 | **保留**（顶会独立专篇与 MR-HIL 方案） |
| `doc/current_exp.md` | 44.0 KiB | 普通文档 | 阶段 13 补测 15/15 已完结；可保留作返修备选方案，不再作为日常待办 |

---

## 7. Tier 3｜代码目录与 `results/` 权威数据保护核对（防误删）

### 7.1 项目 Python 入口核对（不计 external_resources/ 中的 660 份上游文件，共 746 个 .py）

全仓非测试、非 `HighwayEnv/` 的 Python 文件中，共有 **15 个**没有被其他 `.py` 文件 `import`，逐一核查均在对应 `README.md` 登记为**独立命令行/绘图/重建入口**，全部保留：

- 独立训练/标定/构建（3）：`ads/carl/exiD/base_training.py`、`hierarchical_world_model/highD/calibrate_drivers.py`、`process_dataset/highD/run_risk_construction.py`
- 绘图入口（12）：`ads/comparison/{highd_dynamics,highd_evidence_figures,paired_replay_figures,plot_curved_futures,plot_repair_overlap,plot_risk_exposure}.py`、`ads/comparison/highD/{plot_guidance_coverage,plot_guidance_replay,plot_search_allocation,plot_search_avoidability}.py`、`diffusion/comparison/plot_evidence.py`、`process_dataset/comparison/plot_curved_interactions.py`

### 7.2 `results/ads/dataset_comparison/closed_loop/` 全部 40 个顶层文件角色速查

| 角色类别 | 数量 | 文件清单（全部保留） |
| --- | ---: | --- |
| **投稿白名单核心表（§18）** | 12 | `paired_score_statistics.csv`、`cross_world_score_statistics.csv`、`efficiency_summary.csv`、`risk_enrichment_across_worlds.csv`、`handback_intersection_summary.csv`、`observed_support_sensitivity.csv`、`round_b1_risk_decomposition.csv`、`round_b1_social_sensitivity.csv`、`strata_12cell_table.csv`、`discovery_alignment_run0_summary.csv`、`discovery_exid_round_3round_summary.csv`、`natural_repair_capacity.csv` |
| **主流程核验与配套表** | 22 | `acceptance_isolation.csv`、`discovery_development_{gate.json,isolation.csv,summary.csv,totals.csv}`、`guidance_coverage.csv`、`handback_pilot_{outcomes.csv,summary.csv}`、`natural_repair_acceptance_{outcomes.csv,paired_effects.csv,risk_causal_strata.csv}`、`natural_repair_cross_world_{outcomes.csv,paired_effects.csv}`、`natural_repair_dev_{gate.csv,isolation.csv}`、`repair_overlap.csv`、`search_avoidability.csv`、`search_diversity.csv`、`search_diversity_sites.csv`、`supply_capacity.csv`、`supply_isolation.csv`、`training_summary.csv` |
| **阶段 10 锁定旧口径表（`--verify` 读取，禁混作主表）** | 5 | `acceptance_{outcomes,paired_effects,risk_causal_strata}.csv`、`cross_world_{outcomes,paired_effects}.csv` |
| **历史台账参照（仅溯源）** | 1 | `handback_pilot_ablation.csv` |

### 7.3 四大保留重资产目录说明

- `natural_dataset/`（**16.40 GiB**，1,027 文件）：四域原始轨迹与地图，不可删。
- `results/hierarchical_world_model/{exiD/slots,inD/slots,rounD/execution}/`（**3.92 GiB**，303 文件）：供 `colab_bundle.py`、测试及返修新场景复验使用（Drive 另有副本，默认保留本地）。
- `results/ads/*/*/closed_loop/{discovery,supply}/`（受 R2 SHA-256 锁定）：包含 4 域首轮/三轮搜索与供给流。
- `results/ads/inD/vector_planner/base_adaptation/`（`636.62 MiB`）、`results/ads/highD/safety/retention/`（`196.37 MiB`）、`results/ads/rounD/flow_planner/{repair/observed_routes,handback,weights}/`（`318.33 MiB`）：受 R6/R7 锁定。

---

## 8. 清理复核与 Git 提交建议

### 8.1 第三轮复核范围

清理前后各执行一次第 8.2 节的命令。投稿九表共 420 行全部通过，12 个非测试进程的标准输出逐字节一致。四域排除集的来源计数和 SHA-256 均未变化，8,221 份冻结来源全部保留。P0-2、P0-7、P1-1 从云端恢复到临时目录后，复算的 12 张表均与封存表逐字节一致。

两次测试均为 **1,234 项通过**。清理后警告从 578 条增至 582 条，新增 4 条来自重新解析上游 Diffusion Planner 文档字符串时的转义警告。1,406 份 Python 文件均能解析。58 份 Markdown 的本地相对路径没有断链，3 个符号链接都能解析。

### 8.2 每次清理后必跑的 12 条只读守门命令

```bash
PY="conda run -n tread env PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 NUMBA_CACHE_DIR=/tmp/numba_cache python"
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

> 删除 `results/ads/` 下任何历史明细前，须先记录 `frozen_exclusions verify` 的四域 `source_count` 与 `sha256`，删后核对完全相等。

### 8.3 清理前既有修改的分组建议（本次未执行提交）

1. **规范与研究台账（5 项）**　`doc/{INVARIANTS,RESEARCH,EXPERIMENTS,CLEANUP_PLAN,current_exp}.md`
2. **定稿 `v10` 与新增正图（4 项）**　`manuscript/中文初稿+v10.docx`、`manuscript/论文修订意见.pdf`、`figures/ads/dataset_comparison/closed_loop/four_domain_repair_summary.png`、`figures/hierarchical_world_model/handover_deepening/controlled_counterfactual_audit.png`
3. **插图目录整理与旧稿删除（32 项）**　`manuscript/中文初稿_v4.docx` 删除、`manuscript/插图/` 24 项删除与 `参考图片/` 7 项新增迁入
