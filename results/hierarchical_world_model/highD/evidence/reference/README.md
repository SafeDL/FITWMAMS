# highD 参考保持与干预响应评价

四种模式共用源场景与外生实现。实录给出已发生行为，始终参考与始终自主提供机制对照，完整模型依据当前可见约束选择交接。动作时刻按 `f × 0.04 s` 记录，执行后状态按 `(f+1) × 0.04 s` 记录。[总协议](protocol.json) · [短时协议](short_execution_protocol.json) · [长期协议](long_execution_protocol.json)

冻结资产的核对结果见 [validation.json](validation.json) 的 `frozen`。复用六车场景的一致性检查见 [reuse_verification.json](reuse_verification.json) 的 `six_vehicle_parity`。

| 实验 | 样本与统计单位 | 数值依据 |
| --- | --- | --- |
| 事实保持 | 175 个物理换道事件、1,225 次运行。先在事件内平均有效 NPC 与技术重复，再按事件等权统计。原全量 Test 有 10,151 个场景 | [事件队列](lane_cohort.csv) · [分层统计](lane_summary.csv) · 本地 `lane_error_timeseries.csv` |
| 干预与交接 | 加速与释放各 9 个规格，按同模式自然执行配对。动作差超过 0.2 m/s² 或偏航率差超过 0.01 rad/s 并持续三帧时检出。加速与释放的主响应计正向加速 | [逐例响应](intervention_event_runs.csv) · 本地 `intervention_timeseries.csv` · [交接连续性](intervention_handover_continuity.csv) |
| 120 s 自主层辅助诊断 | 9 段录像、2 个方向、16 次重复，共 288 次。先平均重复和方向，再按录像等权。JSD 采用自然对数，固定分箱含溢出质量 | [分布与分母](long_distribution_summary.csv) · [逐箱概率](long_marginal_bins.csv) · [暴露量](long_execution_runs.csv) |

区间按录像聚类重采样 2,000 次。动作检出时延只汇总首次接触前达到阈值的运行。事实 ADE/FDE 评价已观测轨迹的重建与参考保持。[定性案例](qualitative_examples.json) · [重放核验](replay.json) · [执行检查](validation.json) · [分析来源](analysis_provenance.json)
