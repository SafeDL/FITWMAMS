# 数据、模型资产与实验结果

| 研究阶段 | highD | exiD | rounD | inD |
| --- | --- | --- | --- | --- |
| 风险标定与事件 | [EVT](evt/highD/) · [独立验证](evt/highD/risk_validation/) | [EVT](evt/exiD/) | [EVT](evt/rounD/) | [EVT](evt/inD/) |
| 三阶段 Flow | [highD](normalizing_flow/highD/) | [exiD](normalizing_flow/exiD/) | [rounD](normalizing_flow/rounD/) | [inD](normalizing_flow/inD/) |
| 残差 Diffusion | [highD](diffusion/highD/) | [exiD](diffusion/exiD/) | [rounD](diffusion/rounD/) | [inD](diffusion/inD/) |
| 分层交通世界 | [highD](hierarchical_world_model/highD/) | [exiD](hierarchical_world_model/exiD/) | [rounD](hierarchical_world_model/rounD/) | [inD](hierarchical_world_model/inD/) |
| ADS 搜索与修复 | [CaRL](ads/highD/carl/) · [Diffusion Planner](ads/highD/diffusion_planner/) | [CaRL](ads/exiD/carl/) | [Flow-Planner](ads/rounD/flow_planner/) | [VectorPlanner](ads/inD/README.md) |

跨域标定和执行结果集中在各阶段的 `dataset_comparison/`。原始录像按域保存。图件、数值证据与源代码可通过对应结果入口查阅。[四域 EVT 校准](evt/dataset_comparison/calibration.csv) · [四域安全评价](ads/dataset_comparison/README.md) · [原始录像](../natural_dataset/README.md) · [图件](../figures/README.md)

在 ADS 结果中，`search/` 保存费用和失效账本，`repair/` 保存复验示范与权重，独立评价目录包含封存清单和逐例结果。GIF 与同名逐帧 CSV 分别位于图件和结果树。[四域配对结果](ads/dataset_comparison/paired_safety.csv) · [回放索引](../figures/README.md)

冻结协议已统一为当前目录路径与数据/权重摘要。[路径解析实现](../tools/artifact_paths.py)

纯原生 `nuPlan` 闭环仿真评测及协议归档已退出本仓库。
