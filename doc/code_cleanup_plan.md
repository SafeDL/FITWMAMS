> 备注：除非明确指令，否则不允许自动更改。

# FITWMAMS 代码清理计划（第二轮）

本计划在首轮清理收口提交 `595d3e3f` 之上重新遍历全仓编制，与已完成的 `results/`、`figures/` 产物清理相互独立，维护 [RESEARCH.md](RESEARCH.md) 第 3.2–3.4 节的方法创新与 [EXPERIMENTS.md](EXPERIMENTS.md) 第 7–11 节的封存证据链，遵循 [INVARIANTS.md](INVARIANTS.md) 与 [CLEAN.md](CLEAN.md)。本文件仅为方案，本轮尚未执行第二轮删除或改动。

---

## 1. 首轮收口与当前工程基线

### 1.1 首轮清理已完成（已验证，无需重复）

| 提交 | 内容 |
| --- | --- |
| `12995cf3` | 第一批：删除 `75` 个无引用脚本（`74` 个死代码及 `trial_report.py`）、`2` 份 `results/evt/highD/risk_validation/source/` 历史源码快照与全部缓存，同步 [EXPERIMENTS.md](EXPERIMENTS.md) 第 210 行及 `process_dataset/README.md`；测试零改动。 |
| `b29d76ed` | 第二批 2A：删除 `77` 个阶段 1–6 已停止或被替代分支与 `2` 个纯历史测试，裁剪 `14` 个混合测试中依赖已删模块的用例并同步 `ads/README.md`、`figures/README.md`、`hierarchical_world_model/README.md`；完整保留 `9` 个可选文件与 `8` 个基础标定和外推回测模块。 |
| `595d3e3f` | 第四批：重命名 `hierarchical_world_model/comparison/conformal_evaluation.py`、`hierarchical_world_model/comparison/style_evaluation.py` 并同步全部 `13` 个调用方与 README；修复 `5` 处非锁定 `ruff` 缺陷；对 `421` 个安全文件执行 `I001` 导入排序；清理注释和 docstring 中残留的旧内部代号。 |

首轮量化结果：第一方源码与测试由 `697` 个文件 / `173,231` 行降至 **`543` 个文件 / `133,618` 行**（净减 **`154` 个文件 / `39,613` 行**，`-22.9%`）；六套全量测试 **`1,085 passed, 0 failed`**；`32` 个基础硬锁文件 SHA-256 零漂移；同口径第一方 `ruff` 诊断由 `1,030` 降至 **`629`**（`-38.9%`），`BLE001`、`PLW0127`、`PLC0414`、`RUF024`、`SIM114`、`PLR1704` 全部清零。

### 1.2 当前全仓遍历基线（`595d3e3f`）

| 包 | 文件数 | 行数 |
| --- | ---: | ---: |
| `process_dataset` | 41 | 9,199 |
| `normalizing_flow` | 33 | 5,985 |
| `diffusion` | 26 | 6,111 |
| `hierarchical_world_model` | 136 | 43,971 |
| `ads` | 293 | 66,767 |
| `tools` | 14 | 1,585 |
| **合计** | **543** | **133,618** |

其中业务模块 `456` 个（`113,737` 行）、测试 `54` 个（`19,832` 行）、`__init__.py` `33` 个（`49` 行）。

- **可达性与减重空间：** 以收敛方法 1–3、四套官方出版图件脚本与基础训练/推理入口做纯 AST 导入闭包分析，核心可达 `432` 个业务模块（`108,207` 行）；核心外仅剩 `24` 个（`5,530` 行），全部为明确保留项（`7` 个无入边可运行入口/标定/README 链接脚本 `1,185` 行、`9` 个用户指定保留的可选文件 `1,920` 行、`8` 个基础标定与 EVT 外推回测模块 `2,415` 行）。**核心之外已无无主死代码**；进一步精简完全来自核心内部 `4` 处单行寄生依赖卡点（见第 3.2–3.3 节）。
- **目录与卫生核查（[CLEAN.md](CLEAN.md) 第 2–3 节）：** 空目录 `0` 个；符号链接 `3/3` 有效（均位于 `external_resources/nuplan_workspace/third_party/`）；业务目录外零散 `.py` 为 `0` 个；运行时上游与外部目录全部完整（`HighwayEnv/` `488 KB`、`external_resources/` `7.7 MB`、`lean4/` `32 KB`、`normalizing_flow/nflows/`、`ads/carl/upstream/`、`ads/diffusion_planner/upstream/`、`ads/flow_planner/artifacts/nuplan_eval_packages/`）。
- **命名规范（[INVARIANTS.md](INVARIANTS.md) 第 15 条）：** 第一方源码中仅余 `1` 个临时后缀文件名 `ads/carl/exiD/handback_pilot.py`（因自哈希暂留）；`results/` 下含 `pilot` 字样的历史结果目录与 CSV 属冻结产物，不改名。
- **`figures/` 磁盘分布：** 共 `581 MB`，其中已入库的 300 dpi 官方 PNG 仅 `11 MB`，其余 **`570 MB`（`98.1%`）**为 `.gitignore` 忽略的本地历史阶段 3–4 回放动图（`figures/ads/` 下各 `paired_review/`、`publication/`、`challenge/`、`handback/` 的 `.gif`）。
- **链接核查：** `doc/` 与全部模块 `README.md` 零新增断链；仅存 `1` 处早于首轮清理的历史断链（[RESEARCH.md](RESEARCH.md) 第 4 节指向已不存在的 `cleanup_plan.md`）。
- **第一方 `ruff` 基线（`543` 文件，共 `629` 条）：** `C408` `429`（纯风格，默认不改）、`B023` `81`、`RUF046` `38`、`I001` `36`（分布在 `34` 个文件中：`6` 个一级硬锁、`28` 个非硬锁）、`RUF059` `9`、`B019` `6`、`SIM102` `5`、`B008` `5`、`C401` `5`、`PLC0206` `2`、`RUF009` `2`、`RUF012` `2`、`F401` `2`、`F841` `1`、`SIM401` `1`、`PERF402` `1`、`SIM117` `1`、`C413` `1`、`C409` `1`、`RUF007` `1`。

---

## 2. 创新保护边界与两级 SHA-256 哈希矩阵

### 2.1 核心创新与保留清单

| 类别 | 保护范围 | 策略 |
| --- | --- | --- |
| 方法 1（长尾风险控制与生成先验） | `process_dataset/{shared,highD,exid_ind,rounD}`、`normalizing_flow/{highD,exid_ind,rounD/staged_flow.py,shared}`、`diffusion/{highD,exid_ind,rounD,shared}`、`ads/comparison/quota_*.py`、`ads/comparison/acceptance_intake.py`、`ads/comparison/lane_acceptance.py` | 完整保留 |
| 方法 2（定向共形反事实移交与变分因果风格接管） | `hierarchical_world_model/src/{highway,composition,execution,qualification,takeover,frenet_conformal,style_encoder,style_autonomous,deepening_models,deepening_cascade,deepening_external_npc}.py`、`hierarchical_world_model/{exid_ind,rounD}`、`hierarchical_world_model/comparison/{conformal_*,style_*,deepening_*}.py` | 完整保留，仅拆离 `compliant_report.py` |
| 方法 3（失效发现、最短交还窗口、自然去重归集与多步走廊对齐修复） | `ads/comparison/{closed_loop_*,discovery_alignment,natural_repair_*,multistep_materials,matching_policy,cross_world_robustness}.py`、`ads/common/{counterfactual_world,handback,handback_fit,handback_lqr,handback_plan,anchored_handback}.py`、五套 ADS 的策略与基础训练 | 完整保留，仅解耦寄生依赖 |
| 官方图件与公共工具 | `ads/comparison/quota_figures.py`、`hierarchical_world_model/comparison/conformal_style_figures.py`、`hierarchical_world_model/comparison/deepening_figures.py`、`ads/comparison/natural_repair_figures.py`、`tools/`、`lean4/`、`HighwayEnv/` | 完整保留 |
| 用户指定保留的 `9` 个可选文件 | `ads/common/nuplan/export.py`、`diffusion/comparison/{distribution_score,eight_curves,eight_highd,matched_windows}.py`、`hierarchical_world_model/src/npc_experiments/frozen_road.py`、`normalizing_flow/rounD/{compare_flows,flow,matched}.py` | 完整保留 |
| 基础标定与 EVT 外推回测 `8` 个文件 | `hierarchical_world_model/src/maneuver_initialization.py`、`hierarchical_world_model/src/npc_experiments/{calibration,residual,road}.py`、`hierarchical_world_model/src/stochastic_drivers/lane_fit.py`、`process_dataset/comparison/{nested_evt,tail_extrapolation}.py`、`process_dataset/rounD/risk_comparison.py` | 完整保留 |

### 2.2 两级 SHA-256 源码哈希保护矩阵

依据 [CLEAN.md](CLEAN.md) 第 3.4 条及 `tools/artifact_paths.py` 中 `relocated_source_digest` 的实际覆盖情况，将含源码哈希的文件划分为两级：

- **一级硬锁（`42` 个，严禁改动任何字节，包括 `ruff --fix`、导入重排与注释修改）：**
  - 基础硬锁（`32` 个）：`ads/comparison/closed_loop_supply.py`、`ads/comparison/matching_policy.py`、`ads/comparison/closed_loop_training.py`、`ads/comparison/paired_mechanism.py`、`ads/comparison/highD/traffic_modes.py`、`ads/comparison/quota_knots.py`、`process_dataset/shared/risk_bands.py`、`ads/comparison/acceptance.py`、`ads/comparison/matching_search.py`、`ads/comparison/lane_acceptance.py`、`ads/comparison/highD/natural_keep.py`、`ads/comparison/highD/handback_training.py`、`ads/comparison/highD/continuation_modes.py`、`ads/comparison/highD/nominal_base_audit.py`、`ads/comparison/highD/retention.py`、`ads/comparison/highD/retention_pool.py`、`ads/comparison/highD/safety_stream.py`、`ads/flow_planner/rounD/traffic_modes.py`、`ads/flow_planner/rounD/handback_native.py`、`ads/common/cross_domain_evaluate.py`、`ads/common/cross_domain_seal.py`、`ads/common/cross_domain_search.py`、`ads/common/native_repair_world.py`、`hierarchical_world_model/exid_ind/curved_world.py`、`hierarchical_world_model/exid_ind/curved_qualification.py`、`ads/comparison/joint_mechanism.py`、`ads/comparison/discovery.py`、`ads/comparison/prior_controls.py`、`ads/comparison/search_support.py`、`ads/comparison/lane_mechanism.py`、`process_dataset/exid_ind/lanelet_graph.py`、`process_dataset/rounD/road.py`。
  - 实测补录硬锁（`10` 个，存在无容错 `sha256` 断言或封存协议路径绑定）：`ads/comparison/quota_spectrum.py`、`ads/comparison/quota_scale.py`、`ads/comparison/acceptance_intake.py`、`ads/comparison/protocol.py`、`ads/carl/exiD/handback_pilot.py`、`process_dataset/highD/run_risk_construction.py`、`process_dataset/shared/risk_construction.py`、`hierarchical_world_model/comparison/compliant_mechanism.py`、`hierarchical_world_model/comparison/compliant_factual.py`、`ads/diffusion_planner/front_brake_policy.py`。
- **二级容错与非锁定代码：** 经 `tools/artifact_paths.py` 的 `relocated_source_digest`、`recorded_protocol` 或 `read_experiment_json` 归一化源码摘要的文件（如 `ads/vector_planner/inD/admission.py`、`ads/vector_planner/inD/search.py`、`ads/vector_planner/inD/independent.py`、`hierarchical_world_model/exid_ind/curved_evaluation.py`、`hierarchical_world_model/rounD/followup_interaction_regression.py`、`normalizing_flow/exid_ind/curved_conditions.py`）及无源码哈希校验的文件，可安全执行静态卫生、导入排序与定向解耦。
- **核心文档红线：** 未经用户明确指令，不得修改 `AGENTS.md`、`doc/INVARIANTS.md`、`doc/RESEARCH.md`、`doc/EXPERIMENTS.md`、`doc/CLEAN.md`。

---

## 3. 第二轮针对性清理方案（A / B / C / D 四批）

每批独立验证、独立本地提交，任一批失败均可单独回滚。

### 3.1 批次 A｜零结构变动静态卫生收口（极低风险）

**A1. 修复非硬锁高/中优先 `ruff` 缺陷（零硬锁冲突）：**

- `ads/carl/repair_protocol.py:8`：`F401`（移除修复 `PLC0414` 后残留的未使用导入 `save_once`）。
- `ads/common/lanelet_witness.py:60`：`C409`（去除外层多余 `tuple(...)`）。
- `process_dataset/exid_ind/curved_slots.py:335`：`C413`（去除 `list(sorted(...))` 外层 `list`）。
- `ads/flow_planner/rounD/gate_a_panel.py:94`：`SIM401`（改用 `data.get("history", None)`）。
- `hierarchical_world_model/src/deepening_cascade.py:179`：`SIM117`（合并嵌套 `with` 语句）。
- `hierarchical_world_model/comparison/deepening_final.py:109`：`PERF402`（改用 `list.copy()`）。
- `ads/tests/test_search.py:1459`：`PLC0206`（改用 `.items()`）。
- `ads/tests/test_carl.py:342`、`ads/tests/test_curved_planners.py:209`：`RUF012`（规范化测试桩可变类属性）。
- `ads/vector_planner/inD/repair.py:461`、`process_dataset/shared/safety_envelope_risk.py:408`、`hierarchical_world_model/tests/test_compliant.py:170`：`B008`（避免默认参数函数调用）。
- `process_dataset/highD/natural_segments.py:49`：`RUF009`（改用 `dataclasses.field(default_factory=...)`）。
- `ads/carl/repair_samples.py`（`3` 处）与 `normalizing_flow/exid_ind/curved_conditions.py:234`：`B019`（评估改为实例级字典缓存或保留说明）。
- **明确跳过一级硬锁文件上的诊断：** `ads/comparison/highD/safety_stream.py`（`F401`）、`ads/comparison/quota_spectrum.py`（`F841`）、`ads/comparison/search_support.py`（`PLC0206`）、`hierarchical_world_model/exid_ind/curved_world.py`（`RUF009`、`B008`）、`hierarchical_world_model/exid_ind/curved_qualification.py`（`B008`）、`process_dataset/exid_ind/lanelet_graph.py`（`B019`）、`process_dataset/rounD/road.py`（`B019`）、`process_dataset/shared/risk_bands.py`（`RUF007`）。

**A2. 剩余非硬锁 `I001` 导入排序收口（`27` 个文件）：**

对以下 `27` 个通过容错或无哈希校验的文件执行 `ruff check --select I001 --fix`，同时严格排除全部 `42` 个一级硬锁文件（含 `ads/diffusion_planner/front_brake_policy.py`、`ads/common/cross_domain_seal.py`、`ads/common/native_repair_world.py`、`ads/comparison/highD/traffic_modes.py`、`ads/comparison/lane_mechanism.py`、`ads/comparison/search_support.py`、`ads/flow_planner/rounD/traffic_modes.py`）：

`ads/carl/exiD/diagnostic_search.py`、`ads/carl/exiD/highway_training.py`、`ads/carl/front_brake_policy.py`、`ads/common/cross_domain_gate_a.py`、`ads/diffusion_planner/label_tracking.py`、`ads/diffusion_planner/prepare_data.py`、`ads/flow_planner/rounD/diagnostic_search.py`、`ads/flow_planner/rounD/gate_a_panel.py`、`ads/tests/test_curved_planners.py`、`ads/vector_planner/inD/independent.py`、`ads/vector_planner/inD/panels.py`、`ads/vector_planner/inD/repair.py`、`hierarchical_world_model/exid_ind/curved_evaluation.py`、`hierarchical_world_model/highD/calibrate_error_trajectories.py`、`hierarchical_world_model/highD/evaluate_bridge.py`、`hierarchical_world_model/highD/evaluate_bridge_interventions.py`、`hierarchical_world_model/rounD/causal_response_validation.py`、`hierarchical_world_model/rounD/fixed_interaction_evaluation.py`、`hierarchical_world_model/rounD/followup_interaction_regression.py`、`hierarchical_world_model/rounD/interaction_evaluation.py`、`hierarchical_world_model/rounD/interaction_support.py`、`hierarchical_world_model/rounD/world_evaluation.py`、`hierarchical_world_model/src/stochastic_drivers/response_data.py`、`hierarchical_world_model/tests/test_round_world.py`、`normalizing_flow/exid_ind/curved_conditions.py`、`normalizing_flow/exid_ind/curved_flow.py`、`process_dataset/shared/source_ranking.py`。

**A3. `81` 处 `B023` 与 `429` 处 `C408` 策略：** 仅定向排查方法 1–3 活跃执行与训练脚本中的 `B023` 是否存在延迟求值闭包隐患（立即求值推导式标记无害）；纯风格 `C408` 明确不改，避免无收益扰动。

### 3.2 批次 B｜低风险精准解耦减重（释放 `13` 个文件，净减约 `3,000` 行）

**B1. 拆离 `compliant_report.py`（删除 `1` 个文件，净减约 `557` 行）：**

`hierarchical_world_model/comparison/conformal_evaluation.py` 仅从 `hierarchical_world_model/comparison/compliant_report.py`（`589` 行）引入 `DISPLAY_NAMES`、`DISPLAY_NAMES_ZH`、`divergence`（合计约 `32` 行），且无协议校验其源码哈希。迁出这 `32` 行后删除 `compliant_report.py`，并裁剪 `hierarchical_world_model/tests/test_compliant.py` 中对应旧用例；其余 `6` 个 `compliant_*` 模块（含 `compliant_validation.py`、`compliant_control.py`、`compliant_straight.py`、`compliant_spatial.py`、`compliant_mechanism.py`、`compliant_factual.py`）因阶段 8 基线执行钩子与路径哈希记录继续保留。

**B2. 切断 `discovery_tables.py` 寄生链（删除 `7` 个文件，`1,795` 行）：**

阶段 10–11 活跃脚本 `ads/comparison/closed_loop_discovery_report.py`、`ads/comparison/acceptance_report.py`、`ads/comparison/matching_report.py` 仅调用 `ads/comparison/discovery_tables.py` 的 `coverage`、`counts` 与 `RADII_M`（共约 `38` 行），却将整条阶段 5–6 诊断链拉入核心闭包。将 `coverage`、`counts` 直接并入 `ads/failure_search/trajectory_diversity.py` 并更新 `3` 个调用方后，可删除：

- `ads/comparison/discovery_tables.py`（220 行）
- `ads/comparison/diagnostic_tables.py`（571 行）
- `ads/comparison/execution_support.py`（89 行）
- `ads/comparison/joint_tables.py`（182 行）
- `ads/comparison/search_support.py`（161 行）
- `ads/comparison/source_support.py`（222 行）
- `process_dataset/shared/source_ranking.py`（350 行）

同步裁剪 `ads/tests/test_discovery_protocol.py`、`ads/tests/test_diagnostic_accounting.py`、`process_dataset/tests/test_process_dataset.py` 中仅测上述 `7` 模块的用例。注意：因 `ads/comparison/search_support.py` 位于基础硬锁清单，执行 B2 前须确认无任何活跃协议再校验 `search_support.py`；并**严格保留**被可选文件依赖的 `diffusion/comparison/case_evidence.py`、`diffusion/comparison/multidraw.py`、`diffusion/highD/evaluate.py`、`diffusion/exid_ind/evaluation.py`、`process_dataset/highD/run_risk_construction.py`。

**B3. 切断 `exiD` 阶段 3 开发评审寄生链（删除 `5` 个文件，`710` 行）：**

`ads/comparison/multistep_materials.py` 与 `ads/carl/exiD/handback_training.py` 仅复用 `ads/carl/exiD/highway_training.py` 的特征构造与多步损失原语，并不使用其顶层引入的阶段 3 开发评审流程。剥离顶层依赖后，可删除：

- `ads/carl/exiD/highway_development.py`（281 行）
- `ads/carl/exiD/highway_review.py`（267 行）
- `ads/carl/exiD/native_contact_transitions.py`（44 行）
- `ads/carl/exiD/native_interaction_strata.py`（46 行）
- `ads/carl/exiD/native_paired_evidence.py`（72 行）

同步裁剪 `ads/tests/test_carl.py` 中仅依赖 `native_interaction_strata.py` 的用例。

### 3.3 批次 C｜深度架构裁决项（需用户确认后执行）

1. **C1　阶段 2 MAP-Elites 引擎子树（`7` 个文件，`2,174` 行）：** `ads/diffusion_planner/repair_cohorts.py:15` 仅从 `ads/failure_search/repair_comparison_search.py` 引入 `SEED` 与 `SETTINGS` 两个常量，却挂接了整套阶段 2 搜索子系统：`ads/failure_search/repair_comparison_search.py`（246 行）、`ads/failure_search/paired_engine.py`（940 行）、`ads/failure_search/paired_mutation.py`（130 行）、`ads/failure_search/paired_resume.py`（207 行）、`ads/failure_search/paired_runtime.py`（179 行）、`ads/diffusion_planner/reached_states.py`（380 行）、`ads/carl/witness.py`（92 行）。可选：① 仅将常量内联至 `repair_cohorts.py` 完成解耦，保留文件与 `ads/tests/test_search.py` 作历史基线；② 解耦后整批退役 `7` 个模块及对应旧测试。
2. **C2　核心外现存 `7` 个无入边文件（`1,185` 行）：** 建议固定保留 `2` 个可运行入口与标定脚本（`hierarchical_world_model/exid_ind/__main__.py` `28` 行、`hierarchical_world_model/highD/calibrate_drivers.py` `140` 行）；其余 `5` 个仅被模块 `README.md` 引用的阶段 1–3 脚本待确认去留：`hierarchical_world_model/highD/evaluate_bridge.py`（367 行）、`normalizing_flow/comparison/plot_distribution_evidence.py`（231 行）、`normalizing_flow/exid_ind/curved_flow_evidence.py`（265 行）、`process_dataset/comparison/plot_cross_topology_evt_calibration.py`（64 行）、`process_dataset/comparison/plot_evt_refit.py`（90 行）。
3. **C3　唯一残留 `*_pilot.py` 与剩余 `6` 个 `compliant_*` 模块：** `ads/carl/exiD/handback_pilot.py`（192 行）因将自身路径与哈希写入 `sources` 暂留；其余 `6` 个 `compliant_*` 模块因基线 `val.gate` 钩子暂留。可选：① 维持冻结原样（零风险）；② 按 [CLEAN.md](CLEAN.md) 第 3.4 条统一迁入 `tools/artifact_paths.py` 的 `read_experiment_json` 容错后，再将 `handback_pilot.py` 语义重命名为 `handback_pool.py` 并精简剩余三态死函数。

### 3.4 批次 D｜工程外围体积与历史断链收尾（独立授权项）

1. **D1　`figures/` 本地被忽略历史回放动图（`570 MB`，占 `figures/` `98.1%`）：** `figures/ads/{highD,exiD,rounD,inD}/` 下各 `paired_review/`、`publication/`、`challenge/`、`handback/` 中的 `.gif` 及 `figures/ads/index.html` 均为 `.gitignore` 忽略的阶段 3–4 本地动图，对应生成脚本已在首轮清理中移除；所有入库 300 dpi 官方 PNG（`11 MB`）严禁触碰。确认不需要本地旧动图预览后即可删除以释放 `570 MB`。
2. **D2　[RESEARCH.md](RESEARCH.md) 历史断链同步（需显式授权）：** 第 4 节第 1 项仍链接已移除的 `cleanup_plan.md`，获显式授权后可更新为指向 [code_cleanup_plan.md](code_cleanup_plan.md) 并反映当前清理收口状态。

---

## 4. 验证门控与预期收益

每批执行后依次通过以下门控（全量测试须使用 `python -m pytest` 以保证仓库根在 `sys.path` 中）：

```bash
# 1. 一级硬锁文件字节不变（42 个，扣除 B2 中确认无协议引用的豁免项）
sha256sum -c /tmp/sha_hardlock_42.txt
# 2. 语法与字节码编译检查
conda activate tread && python -m compileall -q process_dataset normalizing_flow diffusion hierarchical_world_model ads tools
# 3. 六套全量回归
python -m pytest -q -p no:cacheprovider
# 4. 第一方同口径静态诊断（排除上游与 vendored 目录）
python -m ruff check --statistics $(git ls-files '*.py' | grep -vE '^(HighwayEnv/|external_resources/|normalizing_flow/nflows/|ads/(carl|diffusion_planner)/upstream/|ads/flow_planner/artifacts/nuplan_eval_packages/)')
# 5. 文档边界核查
git diff --name-only -- AGENTS.md doc/INVARIANTS.md doc/RESEARCH.md doc/EXPERIMENTS.md doc/CLEAN.md
```

| 批次 | 预期文件变动 | 预期代码/空间收益 | 风险 | 测试影响 | 硬锁影响 |
| --- | --- | --- | --- | --- | --- |
| 批次 A | 修改约 `40` 文件，零删除 | 清零非硬锁高/中优先 `ruff` 缺陷与 `27` 个 `I001` | 极低 | 无逻辑变动 | 零触碰 |
| 批次 B1–B3 | 删 `13` 文件 | 净减约 `3,062` 行（含 `B1` 约 `557`、`B2` `1,795`、`B3` `710`） | 低 | 裁剪 `4` 个混合测试 | 须复核 `search_support.py` |
| 批次 C1–C3 | 待裁决（至多 `12` 删 + `1` 改名） | 至多约 `3,191` 行 | 中 | 视决策裁剪 | 须先迁容错 |
| 批次 D1–D2 | 删本地 `.gif`；改 `RESEARCH.md` `1` 处 | 释放磁盘 `570 MB`；清零全仓断链 | 低 | 无 | 无 |

**执行前请确认：**

1. 是否执行批次 A（零结构变动静态卫生收口）与批次 B（B1–B3 精准解耦，其中 B2 前复核 `search_support.py` 锁定状态）。
2. 批次 C1（MAP-Elites `7` 模块）选“仅内联解耦保留”还是“解耦后退役”；C2 的 `5` 个仅 README 引用脚本保留还是删除；C3 的 `handback_pilot.py` 是否启用容错后改名。
3. 批次 D1 是否删除本地被忽略的 `570 MB` 历史回放 `.gif`（保留全部入库 `11 MB` 官方 PNG）。
4. 批次 D2 是否授权同步更新 [RESEARCH.md](RESEARCH.md) 第 4 节中对 `cleanup_plan.md` 的失效链接。
