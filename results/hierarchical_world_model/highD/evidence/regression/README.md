# highD 事实保持、配对干预与机动回归

在相同场景、参考、随机实现和积分步上比较冻结策略与使用已观测横向运动初始化的候选。短时事实误差按物理事件等权，配对干预以场景自身的自然执行为对照，120 s 自主道路运行按录像等权。训练、验证和已用于开发诊断的 Test 分开统计。[执行身份](execution_identity.json) · [运行量](run_counts.json) · [冻结执行源码](source_snapshot.zip)

| 评价 | 分母与口径 | 数值证据 |
| --- | --- | --- |
| 参考与事实保持 | 仅未来时刻计 ADE/FDE，按源事件、参考条件与机动分层，区间按录像聚类 | [事实源表](factual_table_plot_data.csv) · [配对差](paired_factual_effects.json) |
| 干预响应 | 在同一实际前缀后核对可见约束、动作检出、首次接触和机会数 | [逐事件响应](response_event_runs_with_actual_opportunity.csv) · [绘图源表](response_table_plot_data.csv) |
| 连续性 | 120 条 Test 交接检查一步积分残差与实际动作步变 | [逐交接核验](checks/all_test_handover_continuity.csv) |
| 自主道路辅助诊断 | 分别按车辆公里统计换道和暴露量，用固定分箱和 10 s 时间窗比较 JSD | [分布源表](road/analysis/window_jsd_plot_data.csv) · [录像等权结果](road/analysis/recording_equal_metrics.csv) |
| 机动完成 | 跨线和窗内稳定完成分别计数，保留方向、上下文和截断分母 | [识别口径与轨迹](maneuver_completion/README.md) |

正文图件使用约 6 s 测试窗。选例时同时保留扩散参考未稳定完成、通道释放后仅减弱制动及未达响应阈值的事件。[图件及数值索引](../figures/README.md) · [真实条件时序](../interaction/behavior_validation/README.md)
