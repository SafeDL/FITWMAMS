> 备注：除非明确指令，否则不允许自动更改。

# FITWMAMS 代码与产物安全清理计划（第四轮：R1+R2 收口后）

本计划基于已完成并验证的第三轮（R1 + R2）收口提交 `f42c56b2` 重新核查全仓编制，维护 [RESEARCH.md](RESEARCH.md) 第 3.2–3.4 节的方法创新与 [EXPERIMENTS.md](EXPERIMENTS.md) 第 7–11 节的封存证据链，遵循 [INVARIANTS.md](INVARIANTS.md) 与 [CLEAN.md](CLEAN.md)。本文件仅为执行方案，当前尚未执行第四轮源码或 `results/` 删除。

---

## 1. 已完成清理台账与当前工程基线（`f42c56b2`）

### 1.1 前三轮清理收口摘要

| 轮次与提交 | 内容与量化结果 |
| --- | --- |
| 第一轮 + 第二轮（已推送 `origin/main` `eb46a37c`） | 第一方源码由 `697` 个文件 / `173,231` 行降至 `524` 个文件 / `128,805` 行；第一方 `ruff` 诊断由 `1,030` 降至 `541`；`figures/` 由 `581 MB` 降至 `12 MB`（删除 `570 MB` 非入库历史 GIF，保留全部 `72` 张 300 dpi PNG）。 |
| 第三轮 R1（`560ba124`） | 删除 `9` 个无引用 `.py` 文件与 `2` 个空目录，裁剪对应测试并同步 `ads/README.md`；`compileall` 与测试通过。 |
| 第三轮 R2-A（`d44a52ee`） | 解耦 `highD/__main__.py`、`cross_domain_gate_a.py`、`curved_evaluation.py`，删除 `7` 个文件与 `1` 个目录；全量 `pytest` `1,026 passed, 0 failed`。 |
| 第三轮 R2-B（`82e5ea66`） | 解耦 `repair_action_diagnostics.py`、`traffic_modes.py`、`safety_stream.py`、`continuation_modes.py`、`natural_repair_dev_gate.py`，将 `paired_mechanism.py` 与 `nominal_base_audit.py` 切至 `tools.artifact_paths.relocated_source_digest`，删除 `15` 个历史模块；定向验证与回归通过。 |
| 第三轮 R2-C（`bd7790c4`） | 内联 `paired()` 与 `precontact_states()` 并更新 `highD/discovery.py`，删除 `11` 个历史模块及对应测试；全量 `pytest` `956 passed, 0 failed`。 |
| 第三轮 R2-D（`f42c56b2`） | 内联 `_read_supply()`，删除 `closed_loop_handback.py` 与 `matching_report.py`（保留 `route_challenge.py` 与 `control_margin.py` 供 `route_execution.py` 使用），并清零 `7` 个已裁剪文件中残留的 `30` 处 `F401`/`F811`；全量 `pytest` `952 passed, 0 failed`，后置 7 套件复核 `235 passed, 0 failed`。 |

第三轮（R1 + R2）合计净变更 `73` 个文件、`+257 / -13,415` 行，当前本地 `main` 领先 `origin/main` `5` 个干净提交，尚未推送远端。

### 1.2 当前全仓实测基线（`f42c56b2`）

| 包 | `.py` 文件数 | 行数 |
| --- | ---: | ---: |
| `process_dataset` | 37 | 7,963 |
| `normalizing_flow` | 30 | 5,499 |
| `diffusion` | 26 | 6,111 |
| `hierarchical_world_model` | 129 | 42,397 |
| `ads` | 245 | 52,183 |
| `tools` | 13 | 1,494 |
| **合计** | **480** | **115,647** |

- **累计减重：** 相对首轮清理前（`697` 文件 / `173,231` 行），已累计净减 **`217` 个文件 / `57,584` 行（`-33.2%`）**；当前第一方目录 **`51`** 个，其中测试文件 **`54`** 个（`17,440` 行）。
- **测试与硬锁：** 六模块全量 `pytest` 基线 `952 passed, 0 failed`（修导入后 7 套件复核 `235 passed, 0 failed`）；`23` 个阶段 7–11 硬锁文件 SHA-256 `23/23` 零漂移。
- **第一方 `ruff` 基线（共 `501` 条）：** `F401=0`、`F811=0`；剩余分布为 `C408` `370`、`B023` `59`、`RUF046` `37`、`RUF059` `9`、`I001` `8`、`B019` `6`、`C401` `4`、`B008` `2`、`SIM102` `2`、`PLC0414` `1`、`F841` `1`、`RUF009` `1`、`RUF007` `1`。
- **`results/` 磁盘快照：** 总计 **`8,595.6 MB`（`123,790` 个文件）**，其中 Git 已入库 `2,532` 个文件，本地未追踪产物占 **`8,210.8 MB`（`121,258` 个文件）**。
- **文档链接与缓存现状：** [EXPERIMENTS.md](EXPERIMENTS.md) 已清除全部断链、文件夹超链接与易碎 `.py` 源码超链接；`results/` 内 `4` 份历史 README 仍含 `7` 条断链；工作区与子包尚存 `66` 个 `__pycache__` 目录及 `/tmp/r3_hardlock.txt`。

---

## 2. 核心创新保护边界与 `23` 文件硬锁清单

### 2.1 默认完整保留范围

- **方法 1（长尾风险控制与生成先验）：** `process_dataset/{shared,highD,exid_ind,rounD}`、`normalizing_flow/{highD,exid_ind,rounD/staged_flow.py,shared}`、`diffusion/{highD,exid_ind,rounD,shared}`、`ads/comparison/quota_*.py`、`ads/comparison/acceptance_intake.py`、`ads/comparison/lane_acceptance.py`。
- **方法 2（定向共形反事实移交与变分因果风格接管）：** `hierarchical_world_model/src/{highway,composition,execution,qualification,takeover,frenet_conformal,style_encoder,style_autonomous,deepening_models,deepening_cascade,deepening_external_npc}.py`、`hierarchical_world_model/{exid_ind,rounD}`、`hierarchical_world_model/comparison/{conformal_*,style_*,deepening_*}.py`。
- **方法 3（失效发现、最短交还窗口、自然去重归集与原生多步走廊对齐修复）：** `ads/comparison/{closed_loop_*,discovery_alignment,natural_repair_*,multistep_materials,matching_policy,cross_world_robustness}.py`、`ads/common/{counterfactual_world,handback,handback_fit,handback_lqr,handback_plan,anchored_handback}.py` 与五套 ADS 策略及基础训练模块。
- **外部对比基线与公共资产：** 抗漂移闭环行为克隆与严格因果局部滚动扩散背景车、类 LitSim 确定性冲突触发移交、全程自主背景交通、交叉熵搜索、`4` 套官方出版图件脚本、`tools/`、`lean4/`、`HighwayEnv/`，以及前期用户指定保留的 `9` 个可选文件（`ads/common/nuplan/export.py`、`diffusion/comparison/{distribution_score,eight_curves,eight_highd,matched_windows}.py`、`hierarchical_world_model/src/npc_experiments/frozen_road.py`、`normalizing_flow/rounD/{compare_flows,flow,matched}.py`）。

### 2.2 阶段 7–11 硬锁清单（`23` 个，严禁改动任何字节）

`ads/common/native_repair_world.py`、`ads/comparison/acceptance.py`、`ads/comparison/acceptance_execution.py`、`ads/comparison/acceptance_intake.py`、`ads/comparison/end_risk.py`、`ads/comparison/highD/retention.py`、`ads/comparison/lane_mechanism.py`、`ads/comparison/prior_controls.py`、`ads/comparison/quota_isolation.py`、`ads/comparison/quota_report.py`、`ads/comparison/quota_scale.py`、`ads/comparison/quota_spectrum.py`、`ads/comparison/quota_study.py`、`ads/diffusion_planner/front_brake_policy.py`、`ads/failure_search/risk_quota.py`、`ads/flow_planner/rounD/diagnostic_search.py`、`ads/vector_planner/inD/world.py`、`hierarchical_world_model/comparison/compliant_factual.py`、`hierarchical_world_model/comparison/compliant_mechanism.py`、`hierarchical_world_model/exid_ind/curved_world.py`、`process_dataset/exid_ind/lanelet_graph.py`、`process_dataset/rounD/road.py`、`process_dataset/shared/risk_bands.py`。

### 2.3 核心文档保护红线

未经用户明确指令，不得修改 `AGENTS.md`、`doc/INVARIANTS.md`、`doc/RESEARCH.md`、`doc/EXPERIMENTS.md`、`doc/CLEAN.md`。

---

## 3. 第四轮分级安全清理方案（A / B / C / D 四批）

各批相互独立，可按确认范围单独执行、独立验收与回滚；批次 C（本地未追踪产物瘦身）与代码提交分离。

### 3.1 批次 A｜零风险静态卫生、`results/` README 断链修复与运行缓存清理

1. **修复 `8` 处无硬锁与自哈希风险的 `ruff` 诊断：**
   - `I001`（`3` 处）：`ads/carl/repair_protocol.py`、`ads/comparison/highD/traffic_modes.py`、`ads/diffusion_planner/repair_cohorts.py`；
   - `PLC0414`（`1` 处）：`ads/carl/repair_protocol.py:8`（`save_once as save_once` 为供 `ads/carl/front_brake_policy.py` 使用的显式重导出，改为 `__all__` 声明或标准导入）；
   - `C401`（`2` 处）：`ads/carl/exiD/base_training.py:88`、`ads/comparison/highD/reference_risk.py:105`；
   - `SIM102`（`2` 处）：`hierarchical_world_model/rounD/reference_feasibility.py:49`、`tools/upstream_source.py:41`。
   - **明确跳过：** `23` 硬锁文件上的 `7` 条诊断（`native_repair_world.py` `I001`、`lane_mechanism.py` `I001/C401`、`quota_spectrum.py` `F841`、`front_brake_policy.py` `I001`、`curved_world.py` `RUF009/B008`、`risk_bands.py` `RUF007`）、仍保留早期自哈希约束的 `4` 个文件（`ads/common/cross_domain_seal.py`、`ads/flow_planner/rounD/traffic_modes.py`、`hierarchical_world_model/exid_ind/curved_qualification.py`、`process_dataset/highD/run_risk_construction.py`），以及纯风格或无缺陷项 `C408`、`B023`、`RUF046`、`RUF059`、`B019`。
2. **修复 `results/` 下 `4` 份历史 README 中的全部 `7` 条断链（均不在受保护 `doc/` 内）：**
   - `results/ads/dataset_comparison/README.md`（L66、L79、L93，指向已删除的 `challenge_summary.py` 与 `highD/challenge_repair.py`）；
   - `results/ads/highD/diffusion_planner/repair/paper_evidence/README.md`（L5，指向已删除的 `repair_paper_evidence.py`）；
   - `results/evt/highD/risk_validation/README.md`（L38 ×2，指向首轮已删除的 `source/run_risk_construction.py` 与 `source/risk_construction.py`）；
   - `results/hierarchical_world_model/highD/bridge/README.md`（L34，指向已删除的 `support_resolution.py`）。
3. **清理运行缓存与微型测试收拢：** 清理工作区与子包中的 `66` 个 `__pycache__` 目录及 `/tmp/r3_hardlock.txt`（待最后一次硬锁校验完成后移除）；可选将仅 `8` 行的单用例测试 `ads/tests/test_diagnostic_accounting.py` 并入 `ads/tests/test_curved_planners.py`。

### 3.2 批次 B｜低风险精准源码解耦（预计再减 `7–9` 个 `.py` 文件、约 `950–1,350` 行）

全部改动限定在非硬锁文件内，不影响阶段 7–11 任何核心实验脚本：

- **B1｜前共形静态配对可行性子树（`6` 个文件，`763` 行）：**
  - `hierarchical_world_model/comparison/paired_validation.py`（`318` 行，当前仅被 `compliant_validation.py` 与 `ads/comparison/paired_mechanism.py` 调用）；
  - `hierarchical_world_model/src/paired_straight.py`（`178` 行，当前仅被 `test_paired_trajectory.py` 调用）；
  - `hierarchical_world_model/src/paired_feasibility.py`（`113` 行）；
  - `hierarchical_world_model/src/paired_trajectory.py`（`55` 行，当前被 `hierarchical_world_model/exid_ind/paired_control.py` 调用）；
  - `hierarchical_world_model/tests/test_paired_feasibility.py`（`42` 行）与 `hierarchical_world_model/tests/test_paired_trajectory.py`（`57` 行）。
  - *前置步骤：* 先将 `compliant_validation.py`、`paired_mechanism.py`、`exid_ind/paired_control.py` 实际复用的少量公共辅助函数内联，再移除上述 `6` 个文件；不触碰任何硬锁文件。
- **B2｜单调用方微工具与零生产引用文件（`3` 项默认 + `1` 项可选，`241–546` 行）：**
  - `ads/common/physical_identity.py`（`52` 行，仅被 `ads/comparison/highD/discovery.py` 与 `ads/tests/test_common.py` 调用）→ 内联入 `highD/discovery.py` 并清理对应单测后删除；
  - `hierarchical_world_model/src/maneuver_initialization.py`（`110` 行，仅被 `test_takeover.py` 调用，无生产调用方）；
  - `hierarchical_world_model/src/stochastic_drivers/lane_fit.py`（`79` 行，仅被 `test_stochastic_drivers.py` 调用，无生产调用方）；
  - *可选：* `ads/comparison/closed_loop_figures.py`（`305` 行，阶段 10 极小配额旧图脚本，目前仅被 `natural_repair_figures.py` 复用 `3` 个分组常量并由 `test_closed_loop_acceptance.py` 覆盖；若不再重绘阶段 10 旧图，迁出常量后可删，否则保留）。

### 3.3 批次 C｜`results/`（`8,595.6 MB`）本地未追踪大文件安全瘦身

#### C1｜高确定性可释放缓存与已退役先导轨迹（约释放 `1,767.2 MB` / `29,724` 个未追踪文件）

仅删除本地未追踪的中间缓存与已退役先导轨迹，零影响全部 `pytest`、只读汇总表与全部官方图件重绘：

| 目标路径与范围 | 未追踪体量 | 活跃读取核查与保留边界 |
| --- | ---: | --- |
| `results/hierarchical_world_model/highD/conformal_handover/*_scores.npz` | `986.7 MB`（`18` 文件） | 仅在从头重跑阶段 8/9 校准脚本（`conformal_evaluation.py`、`deepening_upgrades.py`）时读写，可由已保留模型重算再生；不被报表、绘图或 `pytest` 读取。**严格保留**同目录内 `14` 个已入库 JSON/CSV/模型文件。 |
| `results/ads/exiD/carl/closed_loop/handback/` 未追踪文件 | `245.8 MB`（`22,718` 文件） | 对应先导脚本 `closed_loop_handback.py` 已在 R2-D 退役。**严格保留**同目录内 `31` 个已入库文件（含被 `closed_loop_acceptance.py` 读取的 `choices.csv.gz`）。 |
| `results/ads/highD/carl/repair/{materials,keep,inputs}/` | `231.1 MB`（`27` 文件） | 早期阶段 2–3 训练中间件，`0` 个活跃读取。**严格保留** `execution/training/final/**`（`30.4 MB`，被 `highD/traffic_modes.py` 读取）与 `independent/`（被 `highD/safety_stream.py` 读取）。 |
| `results/ads/exiD/carl/handback/` 未追踪文件 | `104.7 MB`（`5,388` 文件） | 阶段 4.2 已停止的两步交还预试轨迹。**严格保留**同目录内 `22` 个已入库汇总文件。 |
| `results/ads/rounD/flow_planner/handback/` 未追踪文件 | `73.7 MB`（`1,148` 文件） | 阶段 4.2 已停止的两步交还预试轨迹。**严格保留**同目录内 `3` 个已入库汇总文件。 |
| `results/ads/highD/training_inputs/` 中 `5` 个历史未追踪子目录（`full_budget_materials`、`full_budget_search`、`development_panel`、`prior_independent_panels`、`native_carl`） | `125.2 MB`（`425` 文件） | 早期阶段 2 输入缓存，无活跃读取。**严格保留** `used_holdouts.csv`（`1.86 MB`，虽未入库但被 `capability_materials.py` 主动读取！）、`baseline_corrections/`（`16.5 MB`，被 `repair_cohorts.py` 引用）以及已入库 `README.md`。 |

*明确排除出 C1（保持不动）：* `results/ads/highD/failure_search/`（`5.6 MB`，全部 `10` 个文件已入库且存在 `38` 处引用）；`results/ads/highD/challenge/`（`4.4 MB`，全部 `24` 个文件已入库且 `highD/safety_stream.py` 读取 `pool.csv` 与 `replication/pool.csv`）。

#### C2｜中度可选释放（确认不再重跑阶段 10 原始分片精炼或保留阶段 10 旧权重时执行，约释放 `1,653.1 MB` / `20,720` 个未追踪文件）

| 目标路径与范围 | 未追踪体量 | 保留边界与核验要求 |
| --- | ---: | --- |
| 五套 ADS `results/ads/*/closed_loop/discovery/` 未追踪原始搜索分片 | `987.4 MB`（`12,913` 文件） | `4,869` 例精炼轨迹已完整落盘于 `supply/`；**严格保留**全部 `117` 个已入库汇总文件，执行前核验 `closed_loop_discovery_report.py` 与 `discovery_alignment.py` 只读不报错。 |
| 五套 ADS `results/ads/*/closed_loop/training/` 未追踪阶段 10 旧权重 | `550.0 MB`（`87` 文件） | 阶段 11 正式修复权重保存于各域 `closed_loop/natural_repair/`；**严格保留** `24` 个已入库汇总文件。 |
| `results/evt/highD/risk_validation/execution/` 未追踪逐窗缓存 | `115.7 MB`（`7,720` 文件） | 阶段 1/3 风险校验已完成封存，无活跃读取。 |

#### C3｜严禁删除的核心封存与活跃依赖清单

- 全仓全部 **`2,532`** 个 Git 已入库 `results/` 文件；
- `results/ads/dataset_comparison/{risk_quota,closed_loop}/` 与 `results/hierarchical_world_model/dataset_comparison/{conformal_handover*,style_takeover*,handover_deepening}/`；
- 五套 ADS 的 `closed_loop/{supply,natural_repair,acceptance,cross_world}/`（含 `4,869` 例精炼轨迹 `minimal.npz` / `full.npz`、阶段 11 最终权重、核心 `5,000 + 5,000` 基线分片与跨世界结果）；
- 基础权重、对比检查点与活跃输入：`results/ads/inD/vector_planner/base_adaptation/`（`636.6 MB`）、`results/ads/rounD/flow_planner/weights/`（`109.5 MB`）、`results/ads/highD/diffusion_planner/repair/braking/`（含支柱四全部相关检查点）、`results/ads/exiD/carl/repair/{Natural-Keep-Only,Pure-Weight Tail-Repaired}/`、`results/ads/highD/safety/{streams.csv,retention/}`、`results/ads/highD/training_inputs/{used_holdouts.csv,baseline_corrections/}`、`results/{evt,normalizing_flow,diffusion}/` 冻结模型与标定资产。

### 3.4 批次 D｜可选深度“极简论文版”源码裁剪（默认不执行，留作用户显式裁决）

- **R3-1（收回前期保留的 `9` 个可选文件与早期回测，约 `19` 个文件 / `~5,637` 行）：** `diffusion/comparison/`（`9` 文件）、`normalizing_flow/rounD/{compare_flows,flow,matched}.py`、`hierarchical_world_model/src/npc_experiments/{frozen_road,road}.py`、`ads/common/nuplan/export.py`、`process_dataset/{comparison/*,rounD/risk_comparison.py,highD/run_risk_construction.py}`、`ads/common/batch_evaluation.py`。
- **R3-2（深切阶段 3–6 `ads` 旧搜索与早期面板，约 `30` 个文件 / `~6,500` 行）：** 需先为相关只读报表引入 `relocated_source_digest` 容错后，拆离旧版 `discovery_*`、`joint_*`、`nominal_mechanism`、`mechanism_tables`、`response_sensitivity`、`route_{challenge,execution}`、`control_margin`、`rounD` 早期搜索脚本及 `inD/{development,independent,admission,effective_search}`。
- **R3-3（深切 `hierarchical_world_model` 前共形早期消融链，约 `15` 个文件 / `~4,000` 行）：** 抽离场景读取接口后，退役旧版 `nominal`、`branches`、`working_points`、`bridge`、`evaluate_bridge_interventions`、`paired_control` 与 `rounD` 早期交互规则消融脚本。

---

## 4. 量化收益汇总与逐批验收门槛

| 批次 | 性质 | 预计收益 | 风险等级 | 验收门槛 |
| --- | --- | --- | --- | --- |
| 批次 A | 静态卫生、断链与缓存 | 修复 `8` 处 `ruff` + `7` 条 `results/` README 断链，清理 `66` 个 `__pycache__` | 极低 | `compileall`、`23/23` 硬锁、相关 `pytest` 通过、`F401/F811=0`、零新增断链 |
| 批次 B | 低风险源码解耦 | 再减 `7–9` 个 `.py` 文件、约 `950–1,350` 行 | 低 | `compileall`、`23/23` 硬锁、全量 `pytest` 通过、四套官方绘图模块可导入、`F401/F811=0` |
| 批次 C1 | 未追踪缓存瘦身 | 释放约 **`1,767.2 MB`**（`29,724` 个未追踪文件） | 低 | 零 Git 追踪文件变动、`pytest` 全通、核心表与图件脚本读取正常 |
| 批次 C2 | 阶段 10 中间分片与旧权重 | 追加释放约 **`1,653.1 MB`**（`20,720` 个未追踪文件） | 中低 | 核验 `117+24` 个入库汇总完好、只读报表无报错 |
| 批次 D | 极简论文版源码深切 | 可再减约 `~64` 个 `.py` 文件、`~16,000` 行 | 中高 | 每子批独立拆解、全量 `pytest` 与 `relocated_source_digest` 复验 |

---

## 5. 待确认执行选项

请直接回复所需范围（未收到明确指令前不执行任何删除）：

- **仅执行批次 A**（最保守：修 `8` 处 `ruff`、`7` 条历史 README 断链与缓存）；
- **执行批次 A + B**（进一步精简 `7–9` 个旧源码文件，不动 `results/`）；
- **执行批次 A + B + C1（推荐）**（同时释放约 `1.77 GB` 高确定性未追踪中间缓存，保留全部入库封存表、活跃输入与正式权重）；
- **在推荐项基础上追加 C2 或指定批次 D 子项（R3-1 / R3-2 / R3-3）**。
