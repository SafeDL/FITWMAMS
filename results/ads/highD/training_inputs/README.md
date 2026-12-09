# highD 修复的训练与开发输入

本目录仅保留现行方法链第三部分仍直接读取的冻结原始输入与隔离清单；已退出且无活动依赖的早期探索试算、旧单模型微调权重与中间回放产物已清理。最新正式搜索见[等费用搜索对比](../failure_search/README.md)，最新安全修复见[Diffusion Planner 三长尾子集修复](../diffusion_planner/repair/README.md)。

| 保留路径 | 当前用途 |
| --- | --- |
| `full_budget_search/` | 子集 2（满预算自适应搜索集，`full_budget_adaptive`）3 次重复的继承前缀与协议快照（原始逐次 `repeat_{0,1,2}/search/` 尝试流水已清理，仅保留 `inherited_prefix/` 及协议清单） |
| `full_budget_search/repeat_{0,1,2}/inherited_prefix/` | 每次生产搜索继承的前 512 次 ADS 调用的原始协议、状态与审计清单。原路径由[迁移清单](../../../storage_migration.json)解析。 |
| `full_budget_materials/` | `successful_keep.json` 记录 22,017 例成功实例，其中 21,021 例进入隔离后的[共享保持池](../diffusion_planner/repair/materials/keep_indices.json)。`training.json` 和 `validation.json` 保存子集 2 的训练与验证材料。 |
| `development_panel/` | 1,024＋1,024 开发面板与历史隔离身份清单 |
| `validation_roots/report.json` | 子集 2 已知危险留出集中 3 个专供验证保留根的溯源依据 |
| `prior_independent_panels/` | 历史独立评测身份清单（供现行隔离审计核验零重合） |
| `baseline_search/`、`baseline_corrections/` | 基础子集搜索和 682 例原始专家应对的可追溯输入。 |
| `retention_reference/` | 当前读取的保持轨迹参考清单（已退出且无活动依赖的 `development_reference/` 已清理）。 |
| [used_holdouts.csv](used_holdouts.csv) | 历史终测使用过的场景身份，用于排查重合。 |
