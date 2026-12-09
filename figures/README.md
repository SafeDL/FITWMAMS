# 科研图与场景回放

| 研究内容 | highD | exiD | rounD | inD | 跨域图 |
| --- | --- | --- | --- | --- | --- |
| 源风险与 POT-GPD | [拟合及留出诊断](evt/highD/) | [拟合及留出诊断](evt/exiD/) | [筛选、拟合及留出诊断](evt/rounD/) | [拟合及留出诊断](evt/inD/) | [五档留出标定](evt/dataset_comparison/four_topology_evt_calibration.png) |
| 条件 Flow | [分布、训练与五折测试](normalizing_flow/highD/) | [分布、训练与固定初态](normalizing_flow/exiD/) | [单阶段对照、训练与固定初态](normalizing_flow/rounD/) | [分布、训练与固定初态](normalizing_flow/inD/) | |
| 残差 Diffusion | [采样诊断](diffusion/highD/evaluation_diagnostics.png) | [采样诊断](diffusion/exiD/sampling_diagnostics.png) · [重建对照](diffusion/exiD/reference_reconstruction.png) · [轨迹案例](diffusion/exiD/evaluation_diagnostics.png) | [采样诊断](diffusion/rounD/sampling_diagnostics.png) · [重建对照](diffusion/rounD/reference_reconstruction.png) · [轨迹案例](diffusion/rounD/evaluation_diagnostics.png) | [采样诊断](diffusion/inD/sampling_diagnostics.png) · [重建对照](diffusion/inD/reference_reconstruction.png) · [轨迹案例](diffusion/inD/evaluation_diagnostics.png) | [四域同窗重建对照](diffusion/dataset_comparison/paired_reference_accuracy.png) |
| 分层交通世界 | [事实回归和交接](hierarchical_world_model/highD/) · [受控干预回放](hierarchical_world_model/highD/bridge/intervention_playbacks/) | [准入、交接与回放](hierarchical_world_model/exiD/) | [准入与四模式对照](hierarchical_world_model/rounD/) | [准入、交接与回放](hierarchical_world_model/inD/) | [事实参考保持](hierarchical_world_model/dataset_comparison/factual_reference_preservation.png) · [空间负对照](hierarchical_world_model/dataset_comparison/spatial_handover_control.png) |
| ADS 失效发现与修复 | [搜索、修复及回放](ads/highD/) | [修复、独立评价及回放](ads/exiD/) | [独立评价](ads/rounD/flow_planner/independent/) · [配对回放](ads/rounD/flow_planner/independent/playbacks/) | [VectorPlanner 闭环结果](../results/ads/inD/README.md) · [第七轮配对回放](ads/inD/vector_planner/evaluation/playbacks/) | [长尾失效富集](ads/dataset_comparison/four_topology_failure_enrichment.png) · [等预算搜索](ads/dataset_comparison/four_topology_equal_budget_search.png) · [独立配对安全](ads/dataset_comparison/four_topology_comparison.png) |

数值证据与运行入口见[各域实验结果](../results/README.md)。原始航拍底图随[自然驾驶数据集](../natural_dataset/README.md)保存。

inD 独立评价的五组配对回放按 25 Hz 保存，每组对应逐帧 CSV。[四域配对数据](../results/ads/dataset_comparison/paired_safety.csv) · [回放清单与逐帧证据](../results/ads/inD/vector_planner/evaluation/playbacks/manifest.csv)

POT 拟合诊断使用 Train＋Val，留出诊断按整录像计算。exiD 和 inD 的 Flow 分布图比较投影后的观测拟合母集和闭环准入前的合法提案。固定初态图固定路线、活动时间和尺寸后重采样结点。Diffusion 的 PCHIP 对照使用同一窗口的观测位置结点。exiD 与 inD 每段 Test 录像确定性抽取 64 窗并各取一次冻结残差，rounD 使用全量固定回归，分别列出纯残差与地图回退。交通世界事实图沿用各自冻结面板。等预算搜索在各域、各 ADS 内配对比较。

四域 EVT 总图按五档显示目标和观测超越率。各档计数和按整段录像重采样得到的 95% 区间见[标定表](../results/evt/dataset_comparison/calibration.csv)。

出图使用 Times New Roman、蓝橙配色和 300 dpi PNG／JPG。禁用森林图（`forest_panel`）、横向分类散点图、同类点加区间图和误差棒线段图。类别对比用色块矩阵或从零起画的条形图，95% 区间可从图内数字或绘图源表读取。连续曲线的不确定性用色带。场景回放用 GIF，数值与事件标签留在所属实验结果目录。

四域 Diffusion 重建诊断按 IEEE 双栏宽度排版，统一展示同窗 PCHIP、固定首抽、八抽事后最优、逐窗误差分布和代表性案例。各域沿用冻结权重和留出窗口，坐标范围随各域数值调整。选窗和加权口径见 [Diffusion 说明](../diffusion/README.md)。

```bash
python -m ads.comparison.plot_safety
python -m ads.comparison.plot_equal_budget_search
python -m ads.comparison.highD.plot_search_and_repair
python -m ads.flow_planner.rounD.independent_artifacts --render
python -m process_dataset.scripts.plot_multi_topology_evt
python -m process_dataset.scripts.plot_evt_by_topology
python -m process_dataset.rounD.plot_risk_comparison
python -m normalizing_flow.src.plot_distribution_evidence
python -m diffusion.src.plot_reference_evidence
python -m diffusion.src.plot_reference_diagnostics
python -m hierarchical_world_model.highD.plot_current_traffic_evidence
python -m hierarchical_world_model.src.plot_topology_evidence
```
