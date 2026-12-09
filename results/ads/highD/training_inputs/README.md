# highD 修复的训练与开发输入

本目录保存 highD 搜索、保持训练与修复的原始输入和隔离清单。[等费用搜索](../failure_search/README.md) · [Diffusion Planner 修复](../diffusion_planner/repair/README.md)

| 保留路径 | 当前用途 |
| --- | --- |
| `full_budget_search/` | 三次满预算搜索各继承 512 次 ADS 调用。`inherited_prefix/` 保存原始状态与账本，`inheritance.json` 保存前缀的正式核验。历史路径由[迁移清单](../../../storage_migration.json)解析。 |
| `full_budget_materials/` | `successful_keep.json` 记录 22,017 例成功实例，其中 21,021 例进入隔离后的[共享保持池](../diffusion_planner/repair/materials/keep_indices.json)。`training.json` 和 `validation.json` 保存子集 2 的训练与验证材料。 |
| `development_panel/` | 1,024＋1,024 开发面板与历史隔离身份清单 |
| `validation_roots/report.json` | 子集 2 已知危险留出集中 3 个专供验证保留根的溯源依据 |
| `prior_independent_panels/` | 历史独立评测身份清单（供现行隔离审计核验零重合） |
| `baseline_search/`、`baseline_corrections/` | 基础子集搜索和 682 例原始专家应对的可追溯输入。 |
| `retention_reference/` | 保持轨迹参考清单。 |
| [used_holdouts.csv](used_holdouts.csv) | 历史终测使用过的场景身份，用于排查重合。 |
