# rounD 环岛闭环实验

由 Neuweiler 的自然驾驶录像标定源尾部风险。三阶段 Flow 抽样交通结构、合法初态与运动结点，残差 Diffusion 构造软参考，16 组经验误差轨迹支持可见约束触发的自主交接。Flow Planner 通过原生 nuPlan LQR 和 25 Hz HighwayEnv 执行。搜索在相同物理预算内发现并复验避让、保速和越界纠正。发布的纯权重策略在 5,000 长尾、5,000 常规及 4 段录像的 2,338 个固定窗口完成三臂配对评价。[风险与槽位](../../../results/evt/rounD/comparison/README.md) · [分层世界](../../../results/hierarchical_world_model/rounD/README.md) · [独立结果](../../../results/ads/rounD/flow_planner/independent/README.md)

| 环节 | 源码入口 |
| --- | --- |
| 冻结世界与原生执行 | [世界构建](gate_a.py) · [录像与场景读取](gate_a_panel.py) · [Lanelet2 和 LQR](gate_a_adapters.py) · [官方权重](../policy.py) |
| 物理审计、因果见证与等费用搜索 | [物理审计](audit.py) · [可见路线见证](observed_witness.py) · [成本感知搜索](observed_search.py) |
| 策略训练与开发验收 | [条件路由](conditional_repair_policy.py) · [联合序列训练](joint_sequence_refit.py) · [开发及原生保持](development_assessment.py) |
| 独立评价 | [封存面板](independent_panel.py) · [历史排除身份](independent_reservations.py) · [配对执行](independent_evaluate.py) · [统计与回放](independent_artifacts.py) |

```bash
conda activate tread
python -m ads.flow_planner.rounD.observed_search
python -m ads.flow_planner.rounD.development_assessment
python -m ads.flow_planner.rounD.independent_artifacts
python -m ads.comparison.frozen_safety

conda activate nuplan_eval
python -m ads.flow_planner.rounD.native_regression
```

三个运行权重位于 `results/ads/rounD/flow_planner/weights`。原生评测依赖与官方模型配置在`ads/flow_planner/artifacts`。[发布配置和权重身份](../../../results/hierarchical_world_model/rounD/gate_a/deployment.json)
