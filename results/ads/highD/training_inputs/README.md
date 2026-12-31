# highD 历史搜索、训练与隔离输入

本目录中的大部分材料由[忽略规则](../../../../.gitignore)排除，克隆仓库后需另备本地文件。冻结清单中的路径和标识用于关联旧批次，目录名中的重复编号保留实验原值。

按[随机流清单](../safety/streams.csv)的 `panel`、`shard` 和 `draw` 定位场景。`root` 表示种子场景，`instance` 标识具体实例。本地保留 `natural`、`tail`、`mechanism` 各 1,024 个场景，可用 `file_sha256` 核验。旧 `calibration` 与 `knots` 各 256 个场景仅保留身份和原文件摘要，供排重和[旧结点对照](../../../normalizing_flow/highD/knot_comparison/by_origin.csv)追溯。

| 相对路径 | 取用方式 |
| --- | --- |
| `historical_exclusions.csv` | [历史场景排重](../../../../ads/comparison/highD/retention_pool.py)按行读取的补充标识集。每行一个原始 64 位十六进制标识。该文件只补足其他材料中缺失的标识，不能单独用作全量名单或场景数统计。 |
| `full_budget_search/` | 保留旧协议、汇总及核验结果。三个重复的继承前缀和中间训练材料已清理。 |
| `baseline_corrections/` | 基础子集的来源清单与 682 例专家应对核验。 |
| `native_carl/materials.json` | [CaRL 修复协议](../../../../ads/carl/repair_protocol.py)解析的原生保持样本清单。 |
| `development_panel/` | 四组各 5,000 例的原始身份与顺序见 `*_identities.json`，筛选结果见 `selected_development_*.json`。旧逐例报告已缺失，四份路径索引已清理。报告摘要已计入 `historical_exclusions.csv`，`report.json` 保留当时的索引摘要。 |
| `prior_independent_panels/` | [Diffusion Planner 分组](../../../../ads/diffusion_planner/repair_cohorts.py)及[安全评价隔离](../../../../ads/comparison/highD/safety_stream.py)使用的历史身份。 |
| `used_holdouts.csv` | 既往独立评价使用过的场景身份，用于排查重合。 |

[早期等费用搜索](../failure_search/README.md) · [CaRL 三子集](../carl/repair/README.md) · [Diffusion Planner 三子集](../diffusion_planner/repair/README.md) · [当前选材与评价](../../dataset_comparison/README.md#等预算发现与策略参数微调)
