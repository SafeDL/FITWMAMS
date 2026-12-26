# highD 历史搜索、训练与隔离输入

本目录中的大部分材料由[忽略规则](../../../../.gitignore)排除，克隆仓库后需另备本地文件。冻结清单中的路径和标识用于关联旧批次，目录名中的重复编号保留实验原值。

需要核对 highD 的开发与机制场景时，按[随机流清单](../safety/streams.csv)的 `panel`、`shard` 和 `draw` 定位场景。`root` 表示种子场景，`instance` 标识具体实例，`file_sha256` 用于核验本地文件。

| 相对路径 | 取用方式 |
| --- | --- |
| `full_budget_search/repeat_*/` | 三次满预算搜索各继承 512 次 ADS 调用。每次的 `inherited_prefix/` 保存状态与账本，`inheritance.json` 记录前缀核验。 |
| `full_budget_materials/` | `successful_keep.json` 记录 22,017 例成功实例，21,021 例进入共享保持池。`training.json` 与 `validation.json` 对应满预算自适应搜索子集。 |
| `baseline_corrections/` | 基础子集的来源清单与 682 例专家应对核验。 |
| `native_carl/materials.json` | [CaRL 修复协议](../../../../ads/carl/repair_protocol.py)解析的原生保持样本清单。 |
| `development_panel/` | 开发集筛选、候选来源与隔离身份。 |
| `validation_roots/report.json` | 满预算自适应搜索子集中专供验证的 3 个种子场景。 |
| `prior_independent_panels/` | [Diffusion Planner 分组](../../../../ads/diffusion_planner/repair_cohorts.py)及[安全评价隔离](../../../../ads/comparison/highD/safety_stream.py)使用的历史身份。 |
| `used_holdouts.csv` | 既往独立评价使用过的场景身份，用于排查重合。 |

[早期等费用搜索](../failure_search/README.md) · [CaRL 三子集](../carl/repair/README.md) · [Diffusion Planner 三子集](../diffusion_planner/repair/README.md) · [当前选材与评价](../../dataset_comparison/README.md#等预算发现与策略参数微调)
