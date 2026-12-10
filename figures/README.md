# 科研图与场景回放

| 研究内容 | highD | exiD | rounD | inD | 跨域图 |
| --- | --- | --- | --- | --- | --- |
| 源风险与 POT-GPD | [拟合及留出诊断](evt/highD/) | [拟合及留出诊断](evt/exiD/) | [筛选、拟合及留出诊断](evt/rounD/) | [拟合及留出诊断](evt/inD/) | [五档留出标定](evt/dataset_comparison/four_topology_evt_calibration.png) |
| 条件 Flow | [分布、训练与五折测试](normalizing_flow/highD/) | [分布、训练与固定初态](normalizing_flow/exiD/) | [单阶段对照、训练与固定初态](normalizing_flow/rounD/) | [分布、训练与固定初态](normalizing_flow/inD/) | |
| 残差 Diffusion | [采样诊断](diffusion/highD/evaluation_diagnostics.png) · [训练曲线](diffusion/highD/training_curves.png) | [采样诊断](diffusion/exiD/sampling_diagnostics.png) · [重建对照](diffusion/exiD/reference_reconstruction.png) · [轨迹案例](diffusion/exiD/evaluation_diagnostics.png) | [采样诊断](diffusion/rounD/sampling_diagnostics.png) · [重建对照](diffusion/rounD/reference_reconstruction.png) · [轨迹案例](diffusion/rounD/evaluation_diagnostics.png) | [采样诊断](diffusion/inD/sampling_diagnostics.png) · [重建对照](diffusion/inD/reference_reconstruction.png) · [轨迹案例](diffusion/inD/evaluation_diagnostics.png) | [四域同窗重建对照](diffusion/dataset_comparison/paired_reference_accuracy.png) |
| 分层交通世界 | [事实回归和交接](hierarchical_world_model/highD/) · [受控干预回放](hierarchical_world_model/highD/bridge/intervention_playbacks/) | [准入、交接与回放](hierarchical_world_model/exiD/) | [准入与四模式对照](hierarchical_world_model/rounD/) | [准入、交接与回放](hierarchical_world_model/inD/) | [事实参考保持](hierarchical_world_model/dataset_comparison/factual_reference_preservation.png) · [空间负对照](hierarchical_world_model/dataset_comparison/spatial_handover_control.png) |
| ADS 失效发现与修复 | [搜索、修复及回放](ads/highD/) | [修复、独立评价及回放](ads/exiD/) | [独立评价](ads/rounD/flow_planner/independent/) · [配对回放](ads/rounD/flow_planner/independent/playbacks/) | [VectorPlanner 闭环结果](../results/ads/inD/README.md) · [第七轮配对回放](ads/inD/vector_planner/evaluation/playbacks/) | [长尾失效富集](ads/dataset_comparison/four_topology_failure_enrichment.png) · [等预算搜索](ads/dataset_comparison/four_topology_equal_budget_search.png) · [独立配对安全](ads/dataset_comparison/four_topology_comparison.png) |

所有科研图统一采用 IEEE 顶刊规格：双栏 `7.20 in`（`2160 px`）或单栏 `3.50 in`（`1050 px`）、`300 dpi` PNG、Times New Roman 字体、蓝橙配色，并通过子图对齐、字体及图元无碰撞审计。场景回放使用 GIF，逐帧 CSV 随实验结果保存。评价口径、区间和分母在对应结果源表中。[图形规范](../doc/style.md) · [数值证据](../results/README.md) · [inD 回放清单](../results/ads/inD/vector_planner/evaluation/playbacks/manifest.csv)

```bash
python -m ads.comparison.plot_safety
python -m ads.comparison.plot_equal_budget_search
python -m ads.comparison.highD.plot_search_and_repair
python -m ads.flow_planner.rounD.independent_artifacts --render
python -m process_dataset.highD.evt_diagnostics
python -m process_dataset.comparison.plot_cross_topology_evt_calibration
python -m process_dataset.comparison.plot_topology_evt_diagnostics
python -m process_dataset.rounD.plot_risk_comparison
python -m normalizing_flow.highD.evaluation
python -m normalizing_flow.comparison.plot_distribution_evidence
python -m diffusion.comparison.plot_evidence
python -m diffusion.comparison.plot_diagnostics
python -m hierarchical_world_model.highD.plot_current_traffic_evidence
python -m hierarchical_world_model.comparison.plot_topology_evidence
python -m hierarchical_world_model.exid_ind.replay.plot_annotation_audit
```
