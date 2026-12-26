# highD 事实保持、配对干预与机动回归

该批历史回归比较冻结策略与[使用已观测横向运动初始化的候选](../../../../../hierarchical_world_model/src/maneuver_initialization.py)，两组共享场景、标称参考轨迹、公共随机数与积分步长。短时事实误差按物理事件等权，配对干预以场景自身的自然执行为对照，120 s 自主道路运行按录像等权。训练、验证和已用于开发诊断的 Test 分开统计。[执行身份](execution_identity.json) · [运行量](run_counts.json)

从[汇总结果](summary.json)定位各项统计。[原始输出清单](output_manifest.json)记录执行时的文件身份，历史源码归档未随本目录保留。

| 评价 | 分母与口径 | 数值证据 |
| --- | --- | --- |
| 参考与事实保持 | 仅未来时刻计 ADE/FDE，按源事件、参考条件与机动分层，区间按录像聚类 | [事实源表](factual_table_plot_data.csv) · [配对差](paired_factual_effects.json) |
| 干预响应 | 在同一实际前缀后核对可见约束、动作检出、首次接触和机会数 | [逐事件响应](response_event_runs_with_actual_opportunity.csv) · [绘图源表](response_table_plot_data.csv) |

本批短时评价使用约 6 s 测试窗。选例时同时保留扩散参考未稳定完成、通道释放后仅减弱制动及未达响应阈值的事件。[图件及数值索引](../figures/README.md) · [真实条件时序](../interaction/behavior_validation/README.md)
