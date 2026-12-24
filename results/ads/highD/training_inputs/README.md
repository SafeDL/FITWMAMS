# highD 修复的训练与开发输入

本目录保存 highD 搜索、保持训练与修复的原始输入和隔离清单。[等费用搜索](../failure_search/README.md) · [Diffusion Planner 修复](../diffusion_planner/repair/README.md)

| 保留路径 | 当前用途 |
| --- | --- |
| `full_budget_search/` | 三次满预算搜索各继承 512 次 ADS 调用。`inherited_prefix/` 保存原始状态与账本，`inheritance.json` 保存前缀的正式核验。 |
| `full_budget_materials/` | `successful_keep.json` 记录 22,017 例成功实例，其中 21,021 例进入隔离后的[共享保持池](../diffusion_planner/repair/materials/keep_indices.json)。`training.json` 和 `validation.json` 保存子集 2 的训练与验证材料。 |
| [development_panel/](development_panel/) | 开发面板的选取记录和历史隔离身份。原始执行实例的可用范围见[修复证据](../diffusion_planner/repair/README.md)。 |
| `validation_roots/report.json` | 子集 2 已知危险留出集中 3 个专供验证保留根的溯源依据 |
| `prior_independent_panels/` | 历史独立评测身份清单（供现行隔离审计核验零重合） |
| [baseline_corrections/](baseline_corrections/) | 基础子集的来源清单与 682 例专家应对核验。 |
| [native_carl/](native_carl/) | CaRL 原生保持样本及来源清单。 |
| [used_holdouts.csv](used_holdouts.csv) | 历史终测使用过的场景身份，用于排查重合。 |
