> 备注：除非明确指令，否则不允许自动更改。

# FITWMAMS 代码清理计划

本计划只处理源码、测试与代码卫生，与已完成的 `results/`、`figures/` 产物清理相互独立。依据研究路线 [RESEARCH.md](RESEARCH.md) 第 3.2–3.4 节、长期约束 [INVARIANTS.md](INVARIANTS.md)、实验账本 [EXPERIMENTS.md](EXPERIMENTS.md) 阶段 7–11 与清理准则 [CLEAN.md](CLEAN.md) 编制。本文件仅为方案，尚未删除或改动任何源码。

---

## 1. 审计基线与保护红线

### 1.1 审计基线

仓库共有 `1,523` 个 `.py` 文件，其中第一方源码与测试 `697` 个（173,231 行），其余为受保护的外部与上游代码（`external_resources/upstream_code` 660 个、`ads/flow_planner/artifacts/nuplan_eval_packages` 59 个、`normalizing_flow/nflows` 42 个、`HighwayEnv/highway_env` 36 个、`ads/diffusion_planner/upstream` 23 个、`ads/carl/upstream` 4 个）。

| 包 | 文件数 | 行数 |
| --- | ---: | ---: |
| `process_dataset` | 47 | 11,089 |
| `normalizing_flow` | 33 | 5,969 |
| `diffusion` | 28 | 6,549 |
| `hierarchical_world_model` | 165 | 54,109 |
| `ads` | 410 | 93,928 |
| `tools` | 14 | 1,587 |

第一方文件中，业务模块 `608` 个（151,556 行）、测试 `56` 个（21,626 行）、`__init__.py` `33` 个。

以 108 个收敛入口（方法 1 至 3 的训练、评测与出版图件脚本，加五套 ADS 的基础训练与推理）为起点做纯 AST 导入可达性分析：

- 可达核心 `432` 个业务模块（108,063 行）。
- 不可达 `176` 个（43,493 行，占业务代码 28.7%），分为：
  - **完全无引用 `82` 个（21,037 行）**：核心与全部测试均不可达，其中 `74` 个可直接删除（19,542 行），`8` 个需保留审定（1,495 行）。
  - **仅被历史测试引用 `94` 个（22,456 行）**：停止或被替代的阶段 1–6 分支 `77` 个（18,121 行），可选子批 `9` 个（1,920 行），基础标定与外推回测模块 `8` 个（2,415 行，保留）。

静态卫生（`ruff 0.17.1`）：语法错误 `0`、裸 `except:` `0`、诊断共 `1,030` 条。其中高优先缺陷 `18` 条（`BLE001` 1、`F401` 4、`F841` 1、`PLW0127` 1、`B019` 6、`RUF024` 1、`SIM114` 2、`PLC0414` 1、`PLR1704` 1），另有 `I001` 导入未排序 `112` 条与 `B023` 循环变量闭包 `96` 条。仓库还有 `90` 个 `__pycache__` 目录、`4` 个 `*_pilot.py` 文件名（违反 [INVARIANTS.md](INVARIANTS.md) 第 15 条）、`10` 个活跃脚本仍含研发期内部代号。

### 1.2 五条保护红线

1. **文档边界：** 不得自动修改 `AGENTS.md` 与四份必读文档。`EXPERIMENTS.md` 第 1–6 节仍链接 `ads/comparison/trial_report.py`、`ads/comparison/acceptance_report.py`、`ads/comparison/highD/student_fit.py`、`ads/vector_planner/inD/repair.py`，在用户授权同步文档前一律保留。
2. **源码哈希锁：** 下列脚本在运行时对 `.py` 自身计算并校验 SHA-256，且未经 `tools/artifact_paths.py` 的 `relocated_source_digest` 容错，禁止编辑、格式化、重排导入或润色注释：`ads/comparison/closed_loop_supply.py`、`ads/comparison/matching_policy.py`、`ads/comparison/closed_loop_training.py`、`ads/comparison/paired_mechanism.py`、`ads/comparison/highD/traffic_modes.py`、`ads/comparison/quota_knots.py`、`process_dataset/shared/risk_bands.py`、`ads/comparison/acceptance.py`、`ads/comparison/matching_search.py`、`ads/comparison/lane_acceptance.py`、`ads/comparison/highD/natural_keep.py`、`ads/comparison/highD/handback_training.py`、`ads/comparison/highD/continuation_modes.py`、`ads/comparison/highD/nominal_base_audit.py`、`ads/comparison/highD/retention.py`、`ads/comparison/highD/retention_pool.py`、`ads/comparison/highD/safety_stream.py`、`ads/flow_planner/rounD/traffic_modes.py`、`ads/flow_planner/rounD/handback_native.py`、`ads/common/cross_domain_evaluate.py`、`ads/common/cross_domain_seal.py`、`ads/common/cross_domain_search.py`、`ads/common/native_repair_world.py`、`hierarchical_world_model/exid_ind/curved_world.py`、`hierarchical_world_model/exid_ind/curved_qualification.py`、`ads/comparison/joint_mechanism.py`、`ads/comparison/discovery.py`、`ads/comparison/prior_controls.py`、`ads/comparison/search_support.py`、`ads/comparison/lane_mechanism.py`。
3. **运行时依赖：** `HighwayEnv/`、`external_resources/`（`ads/flow_planner/policy.py`、`ads/flow_planner/rounD/gate_a_adapters.py`、`ads/common/lanelet_native.py`、`tools/upstream_source.py` 运行时读取）、`normalizing_flow/nflows/`、`ads/carl/upstream/`、`ads/diffusion_planner/upstream/`、`ads/flow_planner/artifacts/nuplan_eval_packages/`、`lean4/` 全部保留。
4. **收敛主线：** 方法 1 至 3 的核心骨架与四套出版图件脚本（`ads/comparison/quota_figures.py`、`hierarchical_world_model/comparison/conformal_style_figures.py`、`hierarchical_world_model/comparison/deepening_figures.py`、`ads/comparison/natural_repair_figures.py`）及 `tools/plot_style.py` 不得删除。
5. **直接删除：** 按 [CLEAN.md](CLEAN.md) 第 2.1、3.2 条，被删脚本不留转发层、不改名留存、不另建归档目录。

---

## 2. 研究需求与代码模块映射

| 研究内容 | 保留的核心模块 | 清理策略 |
| --- | --- | --- |
| 方法 1：长尾风险控制与生成先验 | `process_dataset/{shared,highD,exid_ind,rounD}`、`normalizing_flow/{highD,exid_ind,rounD/staged_flow.py,shared}`、`diffusion/{highD,exid_ind,rounD,shared}`、`ads/comparison/quota_*.py`、`acceptance_intake.py`、`lane_acceptance.py` | 删除仅作图的历史脚本，保留标定与配额链 |
| 方法 2：路线 Frenet 定向共形反事实移交与变分因果风格接管 | `hierarchical_world_model/src/{highway,takeover,frenet_conformal,style_*,deepening_*}.py`、`hierarchical_world_model/{exid_ind,rounD}` 世界与标定、`comparison/{conformal_*,style_*,deepening_*}.py` | 脱钩并删除已证伪的三态 `compliant_*`（第三批），重命名 `*_pilot.py` |
| 方法 3：等物理步发现、最短交还窗口、自然去重归集与多步走廊对齐修复 | `ads/comparison/{closed_loop_*,discovery_alignment,natural_repair_*,multistep_materials,matching_policy,cross_world_robustness}.py`、`ads/common/{counterfactual_world,handback*,anchored_handback}.py`、五套 ADS 的策略与基础训练 | 切断对阶段 3–4 训练主循环的寄生依赖（第三批） |
| 共享底座与形式化规约 | `tools/`、`ads/common/instances.py`、`HighwayEnv/`、`lean4/` | 仅做静态卫生（第四批） |
| 阶段 1–6 已停止或被替代分支 | 无 | 第一、二批删除 |

---

## 3. 四批递进清理方案

每批独立验收、独立提交，任一批失败可单独回滚。

### 3.1 第一批｜零风险直删（死代码、结果目录源码副本、缓存）

**1A. 完全无引用脚本直删（74 个，19,542 行）**，核心与全部测试均不可达，文档与模块 `README.md` 亦无引用：

- `ads/carl/`（2 个，761 行）
  - `ads/carl/repair_development.py`（577 行）
  - `ads/carl/repair_suffixes.py`（184 行）
- `ads/carl/exiD/`（14 个，2,781 行）
  - `ads/carl/exiD/handback_evaluation.py`（200 行）
  - `ads/carl/exiD/highway_demonstration.py`（156 行）
  - `ads/carl/exiD/highway_evaluation.py`（181 行）
  - `ads/carl/exiD/highway_label_audit.py`（133 行）
  - `ads/carl/exiD/highway_rebuild.py`（110 行）
  - `ads/carl/exiD/highway_seed_stability.py`（235 行）
  - `ads/carl/exiD/highway_uniform_search.py`（116 行）
  - `ads/carl/exiD/imitation.py`（273 行）
  - `ads/carl/exiD/imitation_development.py`（194 行）
  - `ads/carl/exiD/independent_imitation.py`（94 行）
  - `ads/carl/exiD/raw_tail.py`（183 行）
  - `ads/carl/exiD/response_pairs.py`（261 行）
  - `ads/carl/exiD/student_return.py`（356 行）
  - `ads/carl/exiD/teacher_support.py`（289 行）
- `ads/comparison/`（11 个，2,249 行）
  - `ads/comparison/corridor_audit.py`（184 行）
  - `ads/comparison/knot_execution.py`（344 行）
  - `ads/comparison/knot_replay.py`（293 行）
  - `ads/comparison/knot_scales.py`（160 行）
  - `ads/comparison/plot_challenge.py`（91 行）
  - `ads/comparison/plot_diagnostics.py`（424 行）
  - `ads/comparison/recorded_regression.py`（135 行）
  - `ads/comparison/run_knots.py`（26 行）
  - `ads/comparison/safety_table.py`（144 行）
  - `ads/comparison/search_diagnostics.py`（187 行）
  - `ads/comparison/source_outcomes.py`（261 行）
- `ads/comparison/highD/`（17 个，2,723 行）
  - `ads/comparison/highD/brake_audit.py`（161 行）
  - `ads/comparison/highD/brake_evidence.py`（83 行）
  - `ads/comparison/highD/brake_reference.py`（226 行）
  - `ads/comparison/highD/brake_support.py`（292 行）
  - `ads/comparison/highD/challenge_replays.py`（85 行）
  - `ads/comparison/highD/continuation_effect.py`（148 行）
  - `ads/comparison/highD/fixed_batch_replay.py`（106 行）
  - `ads/comparison/highD/flag_geometry.py`（93 行）
  - `ads/comparison/highD/funnel.py`（131 行）
  - `ads/comparison/highD/handover_risk.py`（128 行）
  - `ads/comparison/highD/knot_context.py`（74 行）
  - `ads/comparison/highD/physical_audit.py`（44 行）
  - `ads/comparison/highD/plot_challenge.py`（44 行）
  - `ads/comparison/highD/plot_search_and_repair.py`（604 行）
  - `ads/comparison/highD/root_timing.py`（202 行）
  - `ads/comparison/highD/source_control.py`（42 行）
  - `ads/comparison/highD/speed_bias.py`（260 行）
- `ads/diffusion_planner/`（6 个，1,146 行）
  - `ads/diffusion_planner/repair_following_suffixes.py`（219 行）
  - `ads/diffusion_planner/repair_isolation.py`（104 行）
  - `ads/diffusion_planner/repair_materials.py`（360 行）
  - `ads/diffusion_planner/repair_student_replay.py`（71 行）
  - `ads/diffusion_planner/repair_tracker_independent.py`（198 行）
  - `ads/diffusion_planner/repair_tracker_train.py`（194 行）
- `ads/flow_planner/rounD/`（3 个，2,313 行）
  - `ads/flow_planner/rounD/offroad_audit.py`（631 行）
  - `ads/flow_planner/rounD/offroad_diagnosis.py`（499 行）
  - `ads/flow_planner/rounD/offroad_mining.py`（1183 行）
- `diffusion/comparison/`（1 个，211 行）
  - `diffusion/comparison/plot_evidence.py`（211 行）
- `diffusion/highD/`（1 个，227 行）
  - `diffusion/highD/verify.py`（227 行）
- `hierarchical_world_model/comparison/`（3 个，523 行）
  - `hierarchical_world_model/comparison/exit_replay.py`（168 行）
  - `hierarchical_world_model/comparison/original_checks.py`（136 行）
  - `hierarchical_world_model/comparison/paired_bank.py`（219 行）
- `hierarchical_world_model/highD/`（5 个，3,427 行）
  - `hierarchical_world_model/highD/analyze_traffic_response_evidence.py`（38 行）
  - `hierarchical_world_model/highD/evaluate_traffic_response_evidence.py`（176 行）
  - `hierarchical_world_model/highD/plot_current_traffic_evidence.py`（2561 行）
  - `hierarchical_world_model/highD/plot_traffic_response_evidence.py`（159 行）
  - `hierarchical_world_model/highD/plot_traffic_validity.py`（493 行）
- `hierarchical_world_model/src/evaluation/`（1 个，82 行）
  - `hierarchical_world_model/src/evaluation/maneuver_completion.py`（82 行）
- `hierarchical_world_model/src/evaluation/response/`（4 个，1,209 行）
  - `hierarchical_world_model/src/evaluation/response/audit.py`（302 行）
  - `hierarchical_world_model/src/evaluation/response/behavior.py`（204 行）
  - `hierarchical_world_model/src/evaluation/response/handover.py`（411 行）
  - `hierarchical_world_model/src/evaluation/response/report.py`（292 行）
- `process_dataset/comparison/`（1 个，255 行）
  - `process_dataset/comparison/plot_topology_evt_diagnostics.py`（255 行）
- `process_dataset/highD/`（4 个，1,549 行）
  - `process_dataset/highD/audit_data_usage.py`（307 行）
  - `process_dataset/highD/audit_risk_construction.py`（268 行）
  - `process_dataset/highD/plot_risk_construction.py`（762 行）
  - `process_dataset/highD/risk_figure_data.py`（212 行）
- `process_dataset/rounD/`（1 个，86 行）
  - `process_dataset/rounD/plot_risk_comparison.py`（86 行）

**1A 保留审定的 8 个无入边文件（1,495 行，本批不删）：**

  - `hierarchical_world_model/exid_ind/__main__.py`（28 行）：命令行入口 `python -m hierarchical_world_model.exid_ind`，属可运行入口而非历史产物，需确认后再决定
  - `hierarchical_world_model/highD/calibrate_drivers.py`（140 行）：`highD` 基础微观驾驶模型标定入口，属可复现标定链
  - `ads/comparison/trial_report.py`（310 行）：被 `EXPERIMENTS.md` §6.2 链接，未获文档同步授权前保留
  - `hierarchical_world_model/highD/evaluate_bridge.py`（367 行）：被 `hierarchical_world_model/README.md` 引用
  - `normalizing_flow/comparison/plot_distribution_evidence.py`（231 行）：被 `normalizing_flow/README.md` 引用
  - `normalizing_flow/exid_ind/curved_flow_evidence.py`（265 行）：被 `normalizing_flow/README.md` 引用
  - `process_dataset/comparison/plot_cross_topology_evt_calibration.py`（64 行）：被 `process_dataset/README.md` 引用
  - `process_dataset/comparison/plot_evt_refit.py`（90 行）：被 `process_dataset/README.md` 引用

**1B. 结果目录源码快照与缓存：**

- `results/evt/highD/risk_validation/source/risk_construction.py`、`run_risk_construction.py`：两份历史源码副本，已与 `process_dataset/` 现行实现分叉。删除前先确认 `results/evt/highD/risk_validation/execution_source_manifest.json` 无活跃代码或测试读取，按 [CLEAN.md](CLEAN.md) 第 3.4 条只保留实验身份。
- 全部 `__pycache__/`（90 个目录）与 `.ruff_cache/`。

**验收：** 不改任何测试；六套 `pytest` 全部通过；`doc/` 与模块 `README.md` 零断链；受保护哈希文件校验和不变。

### 3.2 第二批｜停止或被替代分支及配套测试裁剪

**2A. 主清理清单（77 个，18,121 行）**，仅被历史测试引用，且对应 [EXPERIMENTS.md](EXPERIMENTS.md) 中已停止、被替代或已被阶段 7–11 取代的实验：

**2A-1　阶段 4.3 已停止的控制余量与挑战筛选（3 个，647 行）**

  - `ads/comparison/challenge_summary.py`（311 行）
  - `ads/comparison/highD/challenge_evidence.py`（246 行）
  - `ads/comparison/highD/challenge_repair.py`（90 行）

**2A-2　阶段 5.2 已停止的重分配与第三响应诊断（5 个，1,073 行）**

  - `ads/comparison/diagnostic_preflight.py`（120 行）
  - `ads/comparison/diagnostic_summary.py`（223 行）
  - `ads/comparison/reallocation.py`（300 行）
  - `ads/comparison/replay_search.py`（188 行）
  - `ads/comparison/third_response.py`（242 行）

**2A-3　阶段 6.1 已停止的 CAT 局部对手与切线修正消融（4 个，833 行）**

  - `ads/comparison/opponent_pilot.py`（248 行）
  - `ads/comparison/opponent_prior.py`（182 行）
  - `ads/comparison/recorded_tables.py`（110 行）
  - `ads/comparison/tangent.py`（293 行）

**2A-4　阶段 4.1 `highD Diffusion Planner` 早期复制与回执核对（6 个，1,025 行）**

  - `ads/comparison/highD/early_anchors.py`（157 行）
  - `ads/comparison/highD/early_final.py`（113 行）
  - `ads/comparison/highD/early_fit.py`（348 行）
  - `ads/comparison/highD/early_gate.py`（154 行）
  - `ads/comparison/highD/early_isolation.py`（46 行）
  - `ads/flow_planner/rounD/receipt_history.py`（207 行）

**2A-5　阶段 3–4 单域独立验收、旧修复训练与旧回放工具链（43 个，10,081 行）**

  - `ads/carl/exiD/handback_playback.py`（204 行）
  - `ads/carl/exiD/highway_history.py`（20 行）
  - `ads/carl/exiD/independent_evaluation.py`（354 行）
  - `ads/carl/exiD/independent_seal.py`（146 行）
  - `ads/carl/exiD/offroad_terminal_geometry.py`（174 行）
  - `ads/carl/repair_audit.py`（417 行）
  - `ads/carl/repair_cohorts.py`（66 行）
  - `ads/carl/repair_evaluation.py`（135 行）
  - `ads/carl/repair_independent.py`（550 行）
  - `ads/carl/repair_keep.py`（119 行）
  - `ads/carl/repair_materials.py`（471 行）
  - `ads/carl/repair_paper_evidence.py`（148 行）
  - `ads/carl/repair_train.py`（270 行）
  - `ads/comparison/execution_matrix.py`（330 行）
  - `ads/comparison/frozen_safety.py`（371 行）
  - `ads/comparison/handback_acceptance.py`（281 行）
  - `ads/comparison/handback_effects.py`（190 行）
  - `ads/comparison/highD/generated_distribution.py`（219 行）
  - `ads/comparison/highD/student_acceptance.py`（193 行）
  - `ads/comparison/highD/whole_traffic_metrics.py`（105 行）
  - `ads/comparison/paired_batch_audit.py`（138 行）
  - `ads/comparison/paired_replays.py`（550 行）
  - `ads/comparison/paired_safety.py`（360 行）
  - `ads/comparison/proposal_tables.py`（236 行）
  - `ads/comparison/publication_replays.py`（377 行）
  - `ads/comparison/recorded_offroad_attribution.py`（63 行）
  - `ads/comparison/replay_map.py`（458 行）
  - `ads/comparison/replay_scene.py`（123 行）
  - `ads/comparison/restore_replays.py`（170 行）
  - `ads/comparison/search_comparison.py`（217 行）
  - `ads/diffusion_planner/demonstrations.py`（87 行）
  - `ads/diffusion_planner/expert_materials.py`（204 行）
  - `ads/diffusion_planner/repair_evaluation.py`（84 行）
  - `ads/diffusion_planner/repair_paper_evidence.py`（633 行）
  - `ads/failure_search/repair_comparison_materials.py`（269 行）
  - `ads/flow_planner/rounD/cross_domain_gate.py`（36 行）
  - `ads/flow_planner/rounD/development_assessment.py`（66 行）
  - `ads/flow_planner/rounD/independent_artifacts.py`（343 行）
  - `ads/flow_planner/rounD/independent_evaluate.py`（246 行）
  - `ads/flow_planner/rounD/measured_history_evidence.py`（94 行）
  - `ads/flow_planner/rounD/native_regression.py`（115 行）
  - `ads/flow_planner/rounD/playback.py`（143 行）
  - `ads/vector_planner/inD/independent_report.py`（306 行）

**2A-6　阶段 1–5 交通世界单域评估、旧图件与响应审计（16 个，4,462 行）**

  - `hierarchical_world_model/comparison/compliant_figures.py`（392 行）
  - `hierarchical_world_model/comparison/paired_playback.py`（164 行）
  - `hierarchical_world_model/comparison/paired_report.py`（212 行）
  - `hierarchical_world_model/comparison/plot_topology_evidence.py`（194 行）
  - `hierarchical_world_model/comparison/response_tables.py`（293 行）
  - `hierarchical_world_model/highD/calibrate_bridge.py`（227 行）
  - `hierarchical_world_model/highD/evaluate_contextual_traffic_response.py`（746 行）
  - `hierarchical_world_model/highD/render_bridge_playbacks.py`（402 行）
  - `hierarchical_world_model/highD/support_resolution.py`（345 行）
  - `hierarchical_world_model/src/evaluation/diagnostics.py`（115 行）
  - `hierarchical_world_model/src/evaluation/logged.py`（133 行）
  - `hierarchical_world_model/src/evaluation/opportunities.py`（183 行）
  - `hierarchical_world_model/src/evaluation/response/data.py`（271 行）
  - `hierarchical_world_model/src/evaluation/response/execution.py`（286 行）
  - `hierarchical_world_model/src/evaluation/response/metrics.py`（75 行）
  - `hierarchical_world_model/src/evaluation/traffic.py`（424 行）

**同步测试处理：** 整文件删除 `ads/tests/test_early_replication.py`（157 行）与 `ads/tests/test_publication_replays.py`（108 行）；混合测试文件裁剪失效用例：`test_acceptance.py`、`test_carl.py`、`test_comparison.py`、`test_diagnostic_accounting.py`、`test_diffusion_planner.py`、`test_discovery_protocol.py`、`test_experiment_supplement.py`、`test_handback_supply.py`、`test_safety_protocol.py`、`test_compliant.py`、`test_highd_traffic_evaluation.py`、`test_npc_calibration_and_validation.py`、`test_plan_applicability_and_bridge.py`、`test_takeover.py`。同步清理 `ads/README.md`、`figures/README.md`、`hierarchical_world_model/README.md` 中对应旧条目。

**2B. 可选子批（9 个，1,920 行，待确认去留）：**

  - `ads/common/nuplan/export.py`（103 行）
  - `diffusion/comparison/distribution_score.py`（176 行）
  - `diffusion/comparison/eight_curves.py`（191 行）
  - `diffusion/comparison/eight_highd.py`（217 行）
  - `diffusion/comparison/matched_windows.py`（195 行）
  - `hierarchical_world_model/src/npc_experiments/frozen_road.py`（378 行）
  - `normalizing_flow/rounD/compare_flows.py`（233 行）
  - `normalizing_flow/rounD/flow.py`（163 行）
  - `normalizing_flow/rounD/matched.py`（264 行）

依据：扩散多抽覆盖消融与 `rounD` 单、三阶段 Flow 对比属阶段 5.3、6.1 的描述性对照；`export.py` 对应未继续的原生 `nuPlan` 闭环评测；`frozen_road.py` 为 120 s 辅助诊断，按 [INVARIANTS.md](INVARIANTS.md) 第 4 条不再扩展。

**2C. 明确保留的基础标定与外推回测模块（8 个，2,415 行）：**

  - `hierarchical_world_model/src/maneuver_initialization.py`（110 行）
  - `hierarchical_world_model/src/npc_experiments/calibration.py`（552 行）
  - `hierarchical_world_model/src/npc_experiments/residual.py`（93 行）
  - `hierarchical_world_model/src/npc_experiments/road.py`（1013 行）
  - `hierarchical_world_model/src/stochastic_drivers/lane_fit.py`（79 行）
  - `process_dataset/comparison/nested_evt.py`（128 行）
  - `process_dataset/comparison/tail_extrapolation.py`（125 行）
  - `process_dataset/rounD/risk_comparison.py`（315 行）

**验收：** 同第一批；另核对被裁剪测试对应的功能已无活跃调用方。

### 3.3 第三批｜解耦重构：斩断核心对历史巨型脚本的寄生依赖

核心模块经传递闭包拉入大量历史脚本，是继续精简的主要障碍。按风险从低到高：

1. **方法 2 三态遗留脱钩（收益最高，无哈希锁）：** `conformal_pilot.py`、`style_benchmark_b.py`、`deepening_upgrades.py` 仅借用 `compliant_*` 的评估支架与中文展示名映射。先将这部分抽到独立共享模块（拟新建，如 `handover_eval_harness.py`），再整体删除已证伪的三态模块 `compliant_{report,factual,spatial,mechanism,validation}.py`、`hierarchical_world_model/exid_ind/compliant_control.py`、`hierarchical_world_model/src/compliant_straight.py`（7 个，2,380 行）及 `hierarchical_world_model/tests/test_compliant.py`（558 行）。
2. **方法 3 多步材料与训练原语脱钩（无哈希锁）：** `multistep_materials.py`、`natural_repair_training.py` 复用 `ads/carl/exiD/{highway_materials,highway_training}.py`、`ads/flow_planner/rounD/joint_sequence_refit.py`、`ads/vector_planner/inD/repair.py` 的特征构造与多步损失。将所需函数下沉到轻量共享原语模块，切断对阶段 3–4 训练主循环的依赖；`inD/repair.py` 仍受 `EXPERIMENTS.md` 链接保护，只迁出函数，不删文件。
3. **`ads/comparison/protocol.py` 传递闭包瘦身：** 其第 11 行从 `ads/common/new_ads_cases.py` 引入纯 JSON 冻结函数 `freeze`，导致全仓 119 个调用方被动拉入约 60 个 `new_ads_*` 传递模块。将 `freeze` 下沉后切断。
4. **`ads/comparison/acceptance_intake.py` 脱钩：** 仅需 `risk_challenge.levels`，将其迁入 `ads/comparison/quota_scale.py` 或本文件。**严禁改动 `process_dataset/shared/risk_bands.py`**（被 `quota_knots.py` 的哈希断言锁定）。
5. **`ads/common/counterfactual_world.py` 轻量脱钩：** 只抽离未受哈希锁的纯辅助函数，不触碰 `ads/comparison/highD/traffic_modes.py`。
6. **哈希锁桥接文件豁免：** `closed_loop_supply.py`、`matching_policy.py`、`closed_loop_training.py`、`paired_mechanism.py`、`quota_knots.py`、`highD/traffic_modes.py` 维持原样。

**验收：** 每项重构后单独跑相关测试，再跑全量；重构前后已封存结果的关键读数（如 [EXPERIMENTS.md](EXPERIMENTS.md) 第 11 节核心配对差）不得因代码改动而变。

### 3.4 第四批｜静态卫生、语义命名与术语对齐

**4A. 语义命名（[INVARIANTS.md](INVARIANTS.md) 第 15 条）：** 全仓 4 个 `*_pilot.py`：`ads/comparison/opponent_pilot.py` 随第二批删除；`ads/carl/exiD/handback_pilot.py` 被 `handback_training.py` 引用，评估解耦后改名；`hierarchical_world_model/comparison/conformal_pilot.py`（2,248 行）与 `style_pilot.py`（881 行）在确认无源码哈希锁定后，改为 `conformal_evaluation.py` 与 `style_evaluation.py`，并同步 7 个与 9 个导入方。

**4B. `ruff` 缺陷与导入排序（[CLEAN.md](CLEAN.md) 第 1.2、1.4 条）：** 逐项修复高优先缺陷：`F401`（`ads/carl/exiD/independent_imitation.py`、`ads/comparison/highD/safety_stream.py`、`hierarchical_world_model/comparison/deepening_final.py` 两处）、`F841`（`ads/comparison/quota_spectrum.py:507`）、`PLW0127`（`ads/common/nuplan/prepare_data.py:23`）、`PLC0414`（`ads/carl/repair_protocol.py:4`）、`RUF024`（`ads/tests/test_curved_planners.py:508`）、`SIM114`（`tools/artifact_paths.py:103,105`）、`PLR1704`（`hierarchical_world_model/comparison/paired_bank.py:167`）、`B019`（`ads/carl/repair_samples.py`、`normalizing_flow/exid_ind/curved_conditions.py`、`process_dataset/exid_ind/lanelet_graph.py`、`process_dataset/rounD/road.py`）。其中 `ads/comparison/highD/safety_stream.py` 带哈希锁，`F401` 修复前须确认；`hierarchical_world_model/highD/plot_current_traffic_evidence.py` 的 `BLE001` 随第一批删除自然消除。导入排序只对白名单执行，且排除第 1.2 节哈希锁清单：`ruff check --select I001 --fix <白名单路径>`。

**4C. 活跃脚本遗留术语（[INVARIANTS.md](INVARIANTS.md) 第 8–10 条）：** 下列脚本的注释、docstring 或图内显示文本仍含研发期代号：`hierarchical_world_model/comparison/conformal_style_figures.py`、`deepening_figures.py`、`deepening_convergence.py`、`deepening_upgrades.py`、`deepening_final.py`、`deepening_external.py`、`deepening_pillars.py`，`ads/comparison/closed_loop_figures.py`、`closed_loop_discovery_report.py`、`discovery_alignment.py`。只改中文注释、docstring 与图内显示标签；已封存 CSV 的字段名与取值不改。整理后复检 24 张正式图件的 `"Ours"` 图例与低饱和度蓝橙配色。

---

## 4. 执行规程与验证门控

**执行前：** 当前 Git 工作区存在大量未提交改动，须先建立干净基线提交，再执行第一批，使每批可独立回滚。

每批执行后依次运行：

```bash
# 1. 哈希锁文件不变（批前批后各跑一次并比对）
sha256sum <第 1.2 节哈希锁清单> > /tmp/sha_after.txt && diff /tmp/sha_before.txt /tmp/sha_after.txt
# 2. 语法与导入完整性
python -m compileall -q process_dataset normalizing_flow diffusion hierarchical_world_model ads tools
# 3. 六套全量回归
conda activate tread && pytest -q process_dataset/tests normalizing_flow/tests diffusion/tests hierarchical_world_model/tests ads/tests tools/tests
# 4. 静态诊断对比
ruff check --statistics process_dataset normalizing_flow diffusion hierarchical_world_model ads tools
```

另需核对：`doc/` 与全部模块 `README.md` 的相对链接零断链；第四批触及图件脚本时，重绘并目检全部官方图件。

---

## 5. 预期收益与待确认事项

| 批次 | 删除文件 | 减少行数 | 风险 | 测试改动 | 哈希锁风险 |
| --- | ---: | ---: | --- | --- | --- |
| 第一批 | 74 + 2 | 19,542 | 低 | 无 | 无 |
| 第二批 2A | 77 | 18,121 | 中 | 整删 2、裁剪 14 | 无 |
| 第二批 2B（可选） | 9 | 1,920 | 低 | 少量 | 无 |
| 第三批 | 7 + 1 个测试 | 约 2,938 行起 | 中高 | 需回归 | 须规避 |
| 第四批 | 0 | 0（重命名与规范化） | 低 | 同步导入 | 须规避 |

**执行前请确认：**

1. 是否先建立干净基线 Git 提交。
2. 本次执行的批次深度（建议先第一批，再第二批 2A）。
3. 第二批 2B 的 9 个可选文件是保留还是清理。
4. 是否授权重命名 `conformal_pilot.py`、`style_pilot.py`，以及是否授权同步 `EXPERIMENTS.md` 第 1–6 节对 4 个历史脚本的链接以便后续清理。
