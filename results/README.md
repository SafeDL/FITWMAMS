# 数据、模型资产与实验结果

| 研究阶段 | highD | exiD | rounD | inD |
| --- | --- | --- | --- | --- |
| 风险标定与事件 | [EVT](evt/highD/) · [独立验证](evt/highD/risk_validation/) | [EVT](evt/exiD/) | [EVT](evt/rounD/) | [EVT](evt/inD/) |
| 三阶段 Flow | [highD](normalizing_flow/highD/) | [exiD](normalizing_flow/exiD/) | [rounD](normalizing_flow/rounD/) | [inD](normalizing_flow/inD/) |
| 残差 Diffusion | [highD](diffusion/highD/) | [exiD](diffusion/exiD/) | [rounD](diffusion/rounD/) | [inD](diffusion/inD/) |
| 分层交通世界 | [highD](hierarchical_world_model/highD/) | [exiD](hierarchical_world_model/exiD/) | [rounD](hierarchical_world_model/rounD/) | [inD](hierarchical_world_model/inD/) |
| ADS 搜索与修复 | [CaRL](ads/highD/carl/) · [Diffusion Planner](ads/highD/diffusion_planner/) | [CaRL](ads/exiD/carl/) | [Flow-Planner](ads/rounD/flow_planner/) | [VectorPlanner](ads/inD/README.md) |

[自然驾驶轨迹与地图](../natural_dataset/README.md)按域保存。各阶段的 `dataset_comparison/` 收录同口径比较。[四域 EVT 校准](evt/dataset_comparison/calibration.csv) · [各阶段样本量](ads/dataset_comparison/execution_matrix.csv) · [四域安全评价与适用范围](ads/dataset_comparison/README.md)

四域交通世界的[定向共形移交](hierarchical_world_model/dataset_comparison/conformal_handover/)、[风格接管](hierarchical_world_model/dataset_comparison/style_takeover/)和[深化实验](hierarchical_world_model/dataset_comparison/handover_deepening/)分别汇总触发条件和移交后的响应。[实现与复核入口](../hierarchical_world_model/README.md#交接判据与信息边界)说明数据来源。

五套 ADS 的[核心层配对差](ads/dataset_comparison/closed_loop/natural_repair_acceptance_paired_effects.csv)、[风险与交互分层](ads/dataset_comparison/closed_loop/natural_repair_acceptance_risk_causal_strata.csv)和[跨交通世界复核](ads/dataset_comparison/closed_loop/natural_repair_cross_world_paired_effects.csv)使用[覆盖选材](ads/dataset_comparison/closed_loop/natural_repair_capacity.csv)。[固定 32 例对照](ads/dataset_comparison/closed_loop/acceptance_paired_effects.csv)单独报告。各域 `closed_loop/supply/cases/` 逐例表参与冻结复核。

早期批次见[策略参数微调独立配对表](ads/dataset_comparison/application.csv)及[取材与评价批次](ads/README.md)。另列[长尾富集](ads/dataset_comparison/generated_panel_failure_enrichment.csv)、[等预算搜索](ads/dataset_comparison/four_domain_equal_budget.csv)与[首批配对结果](ads/dataset_comparison/paired_safety.csv)。

## 回放与冻结证据

highD 的 [CaRL](ads/highD/carl/repair/independent/paper_evidence/README.md) 和 [Diffusion Planner](ads/highD/diffusion_planner/repair/paper_evidence/README.md) 保留逐帧 CSV。受控干预见[轨迹数组](hierarchical_world_model/highD/bridge/intervention_traces.npz)。自然事件按片段编号关联[事件表](evt/highD/natural_segments.csv)、[风险序列](evt/highD/natural_risk_traces.npz)和原始轨迹。

冻结清单记录执行时的文件身份，历史回放文件与部分原始场景已清理。当前可复算范围见 [ADS 复核入口](../ads/README.md#复核)，可用图件见[科研图索引](../figures/README.md)。

纯原生 `nuPlan` 闭环仿真评测及协议归档已退出本仓库。
