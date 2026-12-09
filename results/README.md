# 数据、模型资产与实验结果

| 研究阶段 | highD | exiD | rounD | inD |
| --- | --- | --- | --- | --- |
| 风险标定与事件 | [EVT](evt/highD/) · [独立验证](evt/highD/risk_validation/) | [EVT](evt/exiD/) | [EVT](evt/rounD/) | [EVT](evt/inD/) |
| 三阶段 Flow | [highD](normalizing_flow/highD/) | [exiD](normalizing_flow/exiD/) | [rounD](normalizing_flow/rounD/) | [inD](normalizing_flow/inD/) |
| 残差 Diffusion | [highD](diffusion/highD/) | [exiD](diffusion/exiD/) | [rounD](diffusion/rounD/) | [inD](diffusion/inD/) |
| 分层交通世界 | [highD](hierarchical_world_model/highD/) | [exiD](hierarchical_world_model/exiD/) | [rounD](hierarchical_world_model/rounD/) | [inD](hierarchical_world_model/inD/) |
| ADS 搜索与修复 | [CaRL](ads/highD/carl/) · [Diffusion Planner](ads/highD/diffusion_planner/) | [CaRL](ads/exiD/carl/) | [Flow-Planner](ads/rounD/flow_planner/) | [VectorPlanner](ads/inD/README.md) |

跨域标定和执行结果集中在各阶段的 `dataset_comparison/`。原始录像按域保存。图件、数值证据与源代码可通过对应结果入口查阅。[四域 EVT 校准](evt/dataset_comparison/calibration.csv) · [四域安全评价](ads/dataset_comparison/README.md) · [原始录像](../natural_dataset/README.md) · [图件](../figures/README.md)

在 ADS 结果中，先按数据集和策略定位，再按 `search/` 查费用与失效账本、按 `repair/` 查已复验示范与权重、按独立评价目录查封存与逐例结果。回放 GIF 与其逐帧 CSV 使用同名文件，分别存于图件和结果树。inD 的三种子终测共 82,691 次，主种子通过全部 20 项独立判据。[inD 配对结果](ads/inD/vector_planner/evaluation/paired_by_seed.csv) · [rounD 配对回放](ads/rounD/flow_planner/independent/README.md)

冻结协议沿用采集时的路径和哈希。读取既有证据的代码用 `read_experiment_json` 或 `resolve_artifact_path` 定位搬迁后的原始文件。新实验直接使用各阶段的本地路径。[路径映射](storage_migration.json) · [解析实现](../tools/artifact_paths.py)

`results/ads/nuplan/data_protocol/` 保留 `highD` `Diffusion-Planner` 所需的原生保持数据协议及来源清单。[数据协议](ads/nuplan/data_protocol/)
