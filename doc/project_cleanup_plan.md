# 工程目录清理与结构重构计划

逐目录核对论文三段方法链的实现、运行输入、开发选择材料与独立验收证据。先记录现有核验结果，再移除已退役入口、失效实验与重复文档。[长期约定](../AGENTS.md) · [编码规范](style.md) · [论文方法与证据](algorithm_design.md)

## 1. 工程结构与冻结约束

### 1.1 顶层与四域对称目录布局

| 层级 | 目录 | 职责与对称规范 |
| --- | --- | --- |
| 数据集 | [natural_dataset/](../natural_dataset/README.md) | 按 `highD/`、`exiD/`、`rounD/`、`inD/` 存放原始录像、航拍与 Lanelet2/OpenDRIVE 地图；保留 `highD/prepared/` 共享预处理特征。 |
| 方法链 1 | [process_dataset/](../process_dataset/README.md) · [normalizing_flow/](../normalizing_flow/README.md) · [diffusion/](../diffusion/README.md) | 通用实现置于各模块 `src/`（Flow 含运行依赖 `nflows/`），域入口按 `highD/`、`exiD/`、`rounD/`、`inD/` 对称组织，测试置于 `tests/`。 |
| 方法链 2 | [hierarchical_world_model/](../hierarchical_world_model/README.md) | 共享动力学、交接与评价核心置于 `src/`，域配置与入口置于 `highD/`、`exiD/`、`rounD/`、`inD/`，测试置于 `tests/`。 |
| 方法链 3 | [ads/](../ads/README.md) | `common/`（跨策略与曲域公共接口）、`search/`（等预算子集模拟与覆盖度量）、`comparison/`（四域汇总与绘图）、以及四类正式被测策略 `carl/`（`highD` 与 `exiD/`）、`diffusion_planner/`（`highD` 与 `nuplan`）、`flow_planner/rounD/`、`vector_planner/inD/`。**严禁正式模块反向依赖已退场基线目录。** |
| 仿真与外部资源 | [HighwayEnv/](../HighwayEnv/README.md) · [external_resources/](../external_resources/README.md) · [tools/](../tools/README.md) | `HighwayEnv/` 仅保留 36 个冻结运行 `.py` 文件、许可与引文；`external_resources/` 仅保留经 [checkouts.json](../external_resources/upstream_code/checkouts.json) 校验的上游运行源码与 `nuplan_workspace/` 启动脚本；`tools/` 统一管理路径解析、图件版式 QA 与绘图风格。 |
| 实验产物 | [results/](../results/README.md) | 五个阶段目录 `evt/`、`normalizing_flow/`、`diffusion/`、`hierarchical_world_model/`、`ads/` 下均对称设 `dataset_comparison/` 与 `highD/`、`exiD/`、`rounD/`、`inD/`（`ads/` 另含独立报告的 `nuplan/`）。 |
| 科研图件 | [figures/](../figures/README.md) | 按五阶段及四域组织 300 dpi PNG/JPG 和附逐帧 CSV 的 GIF，原生 nuPlan 核验图沿用冻结规格。 |
| 核心文档 | `doc/` | 仅保留 [style.md](style.md)、[algorithm_design.md](algorithm_design.md) 与本清理计划，删除已完成的过程执行计划。 |

### 1.2 三条刚性保护红线（防复核断裂）

1. **已封存证据字节零篡改：** 凡被冻结收据校验 SHA-256 的数据/协议文件，搬迁时保持原始字节不变，并在 [storage_migration.json](../results/storage_migration.json) 登记单跳 `path_mappings`，通过 [artifact_paths.py](../tools/artifact_paths.py) 的 `resolve_artifact_path` 解析。
2. **冻结源码摘要受控映射：** 修改任何被冻结 JSON 记录了源码摘要的 `.py` 文件前，须先确认其校验入口已接入 `relocated_source_digest(path, expected, dataset=...)`：
   - 严禁触碰被 [highD CaRL freeze.json](../results/ads/highD/carl/repair/independent/freeze.json) `sources` 直接锁定的 `HighwayEnv/` 与 `ads/common/` 基础文件（如 `ads/common/reporting.py`、`ads/common/instances.py`、`ads/common/control.py`）；新增曲域公共沉淀统一放入未被 `highD` 锁定的 [cross_domain_admission.py](../ads/common/cross_domain_admission.py)、[new_ads_adaptation_data.py](../ads/common/new_ads_adaptation_data.py) 或 [new_ads_admission.py](../ads/common/new_ads_admission.py)。
   - 修改 `ads/vector_planner/inD/*.py` 或 `ads/carl/exiD/*.py` 的 import 时，同步在 `storage_migration.json["domain_execution_sources"]` 登记 `recorded_sha256 -> installed_sha256`。
3. **上游源码工作树校验保护：** [upstream_source.py](../tools/upstream_source.py) 的 `verify_upstream_checkout` 对 `external_resources/upstream_code/{carl,flow_planner,nuplan-devkit}` 计算全目录 `tree_digest`（仅忽略顶层 `.git`、`*.egg-info` 与纯 `.pyc` 的 `__pycache__`），因此不得删改这三个子目录内的已登记文件与 `carl-workspace.patch`。

## 2. 保留各域复核所需的资产

- **四域源风险、Flow、Diffusion 与分层世界正式资产：** `results/{evt,normalizing_flow,diffusion,hierarchical_world_model}/{dataset_comparison,highD,exiD,rounD,inD}` 下的录像划分、POT 标定、模型权重、`slots/`、冻结回归报告与绘图源表；其中 [results/hierarchical_world_model/rounD/gate_a/](../results/hierarchical_world_model/rounD/gate_a/) 下的 `flow_backup_*.json` 被 `deployment.json["evidence_sha256"]`（`root_pool.py`）校验，予以保留；`results/hierarchical_world_model/highD/evidence/` 下的 `.zip` 冻结快照被 `verify_contextual_traffic_response.py` 校验，予以保留。
- **四域与原生 `nuPlan` 正式 ADS 证据：**
  - `results/ads/highD/`：双策略三子集搜索、保持池、纯权重与防松刹回退层归因（`evaluation/shield_attribution/`）、`training_inputs/`、`cost_matched_search/`、`root_conditioned_search/` 及 32 组配对 GIF 逐帧 CSV（`paper_evidence/`）；
  - exiD CaRL 保留 `base_adaptation/`、`base_admission/`、6 份等预算搜索结果、三臂修复和独立终测。三个训练种子的配对汇总还读取 [Base 逐窗执行协议](../results/ads/exiD/carl/independent/windows/Base/protocol.json)，用于核对终测面板和仿真执行器。
  - `results/ads/rounD/flow_planner/`：`audit/`、`witness_gate_observed_routes/`、`search/`、`repair/`、`weights/`、`independent/`（含 `measured_history/` 与 `traces/`）以及支撑 [algorithm_design.md](algorithm_design.md) 第 4.3 节越界机制归因的 `offroad_repair/` 数值证据；
  - `results/ads/inD/vector_planner/`：`base_adaptation/`、`base_admission/`、迁入后的 `cohorts/`、6 份等预算 `search/`（含 `historical_executions.csv`、`exclusions.json` 与 `prior_exclusions/`）、三臂三种子 `repair/`（含 `materials/`、`keep/`、`tail_keep/`、`development/`）及第 7 轮正式终测 `evaluation/`；
  - `results/ads/nuplan/`：项目内的 `data_protocol/`、`scenario_selection/` 与 `native_evaluation/`。完整原生仿真回放位于外盘工作区。

## 3. 清理顺序与去留依据

1. **先查依赖。** 递归检查代码导入、命令行和 Hydra 入口、实验清单、收据中的路径和摘要，以及软链接的实际目标。下节命令用于清理前后比对。原生 nuPlan 保留 Hydra 规划器及可编辑安装所用的 CaRL、devkit 元数据。
2. **归并代码。** 公共观测与执行算子归入 `ads/common/`，独有的采样、训练和验收归入所属数据集。exiD 从现行 Train 和 Val 队列重建 CaRL Base，训练输入处理与修复共用的批读取位于域内。inD 采用 VectorPlanner 的正式准入、搜索与验收入口。[exiD 重建](../ads/carl/exiD/highway_rebuild.py) · [exiD 训练输入](../ads/carl/exiD/training_inputs.py) · [inD 实验入口](../results/ads/inD/README.md)
3. **逐件拆分混合归档。** inD 的 4 份队列与 12 份历史暴露文件分别归入 [cohorts/](../results/ads/inD/vector_planner/cohorts/) 和 [prior_exclusions/](../results/ads/inD/vector_planner/search/prior_exclusions/)。保留三种子和选择预登记的候选权重、三臂对照以及第七轮独立终测。比较入口从逐例证据核验四域配对统计。[四域冻结清单](../results/ads/dataset_comparison/method_freeze.json)
4. **清理冗余。** 移除退役策略源码和试跑目录、过期的独立终测副本、无调用的试验表及搬迁快照。世界资格面板按各域冻结收据保留。上游工作树、highD 修复独立协议和几何核验文档均有内容摘要约束。[highD 协议](../results/ads/highD/carl/repair/independent/protocol.md) · [几何核验](../results/ads/highD/validation/road_geometry/README.md)
5. **同步入口并复核。** 路径迁移直达已落盘目标，冻结文件按原摘要校验。把独有结论和运行命令合入现有入口，在所有调用方切换后删除旧说明。删除空目录和运行缓存前核对写入方，闲置锁须确认没有持有者。

## 4. 验收命令

```bash
conda activate tread

# 1. 全套单元测试与模块导入核验（无退役模块残留引用）
python -m pytest -q

# 2. 四域执行矩阵、等预算搜索、独立安全统计与科研图件 QA 重建复核
python -m ads.comparison.execution_matrix
python -m ads.comparison.search_comparison
python -m ads.comparison.frozen_safety
python -m ads.comparison.plot_safety
python -m ads.comparison.plot_equal_budget_search

# 3. 方法链 1 与方法链 2 冻结资产及源码快照核验
python -m process_dataset.highD.audit_risk_construction
python -m normalizing_flow.highD verify
python -m normalizing_flow.exiD verify && python -m normalizing_flow.inD verify
python -m diffusion.highD.verify
python -m diffusion.exiD verify && python -m diffusion.inD verify
python -m hierarchical_world_model.highD.verify_contextual_traffic_response
python -m tools.upstream_source

# 4. 迁移表健康度、残留杂项与全仓 Markdown 断链零容忍审计
python - <<'PY'
import hashlib, json, re
from pathlib import Path
from tools.artifact_paths import PROJECT_ROOT, resolve_artifact_path

# (a) 确认退役目录与杂项已彻底清除
retired = [
    "ads/flow_planner/inD",
    "ads/common/cross_domain_witness_gate.py",
    "ads/tests/test_cross_domain_witness_gate.py",
    "ads/carl/native_conflict_sampling.py",
    "ads/common/native_base_adaptation.py",
    "ads/common/new_ads_base_adaptation.py",
    "ads/carl/exiD/carl_ramp_adaptation.py",
    "ads/common/nuplan/README.md",
    "results/ads/inD/flow_planner",
    "results/ads/inD/vector_planner/independent_evidence",
    "figures/ads/inD/vector_planner/independent_evidence",
    "results/hierarchical_world_model/exiD/qualification/background_pilot",
    "results/hierarchical_world_model/inD/qualification/background_pilot",
    "results/hierarchical_world_model/inD/qualification/vehicle_mix_pilot",
    "results/hierarchical_world_model/inD/qualification/repair_development_qualification",
    "results/hierarchical_world_model/inD/qualification/repair_keep_qualification",
    "external_resources/papers",
    "doc/ind_diffusion_repair_and_plotting_plan.md",
]
retired += [f"ads/carl/exiD/{name}.py" for name in (
    "base_selection", "development", "development_review", "repair_materials",
    "val_retention", "vector_admission", "vector_search", "vector_witnesses",
)]
retired += [f"results/ads/inD/vector_planner/repair/development/{name}.csv"
            for name in ("trials", "base_admission_trials")]
retired += [f"results/ads/exiD/carl/base_admission/protected_{name}.json"
            for name in ("before", "after_relocation", "pre_acceptance")]
for rel in retired:
    path = PROJECT_ROOT / rel
    assert not (path.exists() or path.is_symlink()), f"Retired path still exists: {rel}"

# (b) 确认 storage_migration.json 无多跳链且所有目标路径均真实存在
sm = json.loads((PROJECT_ROOT / "results/storage_migration.json").read_text())
sources = {Path(entry["source"]) for entry in sm["path_mappings"]}
for entry in sm["path_mappings"]:
    src, dst = entry["source"], entry["destination"]
    assert sources.isdisjoint((Path(dst), *Path(dst).parents)), f"Chained destination: {dst}"
    resolved = str(resolve_artifact_path(src))
    assert Path(resolved).exists(), f"Dead migration target: {src} -> {resolved}"
    if not dst.startswith("/media/hp/DATA/"):
        assert resolved == dst, f"Unflattened multi-hop mapping: {src} -> {dst} -> {resolved}"

for table in (sm["execution_sources"], *sm["domain_execution_sources"].values()):
    for name, pin in table.items():
        digest = hashlib.sha256((PROJECT_ROOT / name).read_bytes()).hexdigest()
        assert digest == pin["installed_sha256"], f"Installed source differs: {name}"

# (c) 确认全仓自有 Markdown 文档零断链
link_re = re.compile(r"\[([^\]]*)\]\(([^)]+)\)")
for md in sorted(PROJECT_ROOT.rglob("*.md")):
    if any(part in md.parts for part in (".git", ".pytest_cache", "upstream_code")):
        continue
    for match in link_re.finditer(md.read_text()):
        target = match.group(2).strip().strip("<>").split("#")[0]
        if not target or target.startswith(("http://", "https://", "mailto:")):
            continue
        if ":" in Path(target).name:
            target = str(Path(target).with_name(Path(target).name.split(":")[0]))
        resolved = (md.parent / target).resolve() if not target.startswith("/") else Path(target)
        assert resolved.exists(), f"Broken link in {md.relative_to(PROJECT_ROOT)}: {match.group(2)}"
print("ALL CLEANUP & INTEGRITY CHECKS PASSED")
PY
```

exiD 训练实现或输入目录调整后，在 `tread` 环境运行 `python -m ads.carl.exiD.highway_rebuild`。该入口在临时目录重建 Base 并比较样本、损失和权重。运行 `python -m ads.carl.exiD.highway_base` 复跑 128 个 Val 窗，运行 `python -m ads.carl.exiD.highway_seed_stability summarize` 从冻结分片复核三种子独立配对结果。

原生 nuPlan 基准使用 `nuplan_eval` 环境复核六组实测分数、场景索引、回放与核验图。

```bash
conda activate nuplan_eval
python external_resources/nuplan_workspace/tools/verify_results.py
```
