# exiD 匝道场景与 CaRL 闭环评价

本目录记录 `exiD`（93 段 25 Hz 高速分合流录像）的风险、交通世界与策略修复实验。[提取配置](../../../process_dataset/exid_ind/configs.yaml) · [标定入口](../../../process_dataset/exid_ind/calibrate_topology_evt.py) · [独立评价](carl/independent/README.md)

## 当前选材与历史评价

当前 CaRL 的[选材名单](carl/closed_loop/natural_repair/selection/roster.csv)和[开发检查](carl/closed_loop/natural_repair/dev_gate/)位于 `carl/closed_loop/natural_repair/`。在[核心层投稿统计](../dataset_comparison/closed_loop/paired_score_statistics.csv)中筛选 `group=exiD`。

历史实测回放保留[接缝修复案例](../../hierarchical_world_model/exiD/world_evaluation/log_replay_gate/repaired_seam.csv)与[仍有驶离的案例](../../hierarchical_world_model/exiD/world_evaluation/log_replay_gate/remaining_departure.csv)。每例含 150 帧，按 `window_id` 和 `frame` 定位。

### 早期独立评价

CaRL 从 1,200 步冻结 Base 开始，完成等预算搜索、示范闭环复验、两组微调和三组独立评价。两个生成面板和固定录像的配对结果、常规碰撞变化及多种子复核见策略目录。[修复实验与重建入口](carl/README.md) · [独立终测](carl/independent/README.md)

## 基础数据与冻结交通世界

- [风险标定](../../evt/exiD/)保存广义安全包络风险抽取与整录像留出 POT-EVT 标定证据（[evt_test_calibration.csv](../../evt/exiD/evt_test_calibration.csv) · [recording_protocol.json](../../evt/exiD/recording_protocol.json)）。
- 93 段录像的风险特征缓存位于本地 `results/evt/exiD/execution/`。

`traffic_world_mapped_exits` 通过四项门禁。15 段固定录像共有 23,703 个有槽位窗口，其中 23,627 个为运动车窗口，62 个窗口的车身中心偏出机动车走廊超过 0.25 m，占 0.262%。严格全车框越界为 2,323 窗，占 9.80%，其中 898 窗在起始帧已压边，76 窗的最大速度低于 0.5 m/s。45 个登记出口均通过 HighwayEnv 实际步进。[四项门禁](../../hierarchical_world_model/exiD/world_evaluation/log_replay_gate/report.json) · [出口步进逐例](../../hierarchical_world_model/exiD/world_evaluation/log_replay_gate/exit_step_check.csv)

冻结世界独立重训长尾、常规三阶段 Flow，分别拟合 1,993、133,721 个窗口。Diffusion 用 64 段 Train 录像拟合、14 段 Val 录像选权重，NPC 与 16 组完整经验误差轨迹仅取 Train 观测。[长尾 Flow](../../normalizing_flow/exiD/tail_staged_flow.json) · [常规 Flow](../../normalizing_flow/exiD/natural_staged_flow.json) · [Diffusion](../../diffusion/exiD/assets.json) · [NPC 与误差库](../../hierarchical_world_model/exiD/world_assets/npc_train_fit.json)

长尾、常规各 448 个乘用车自车实例通过 149 步无 ADS 背景推进，覆盖 7 地点。长尾实例全部超过冻结 EVT 阈值，常规组保留 7 个超阈窗。按地点等权，长尾重车型的车队占比为 16.15%，同口径实测为 15.78%。长尾车框最近间距均值为 26.46 m，实测为 22.33 m。常规初始自车速度均值为 27.38 m/s，实测为 26.48 m/s。[长尾准入](../../hierarchical_world_model/exiD/qualification/gate_a_qualification/tail.json) · [常规准入](../../hierarchical_world_model/exiD/qualification/gate_a_qualification/natural.json) · [同口径实测与生成分布](../../hierarchical_world_model/exiD/qualification/gate_a_qualification/observed_generated_same_intake.csv)

在 14 段 Val 录像的 1,400 个窗口锁定交接阈值和 0.75 s 路界预演。空间负对照新增误交接 13/616，匝道进入、主线制动和侧向迫近的目标交接率分别为 20.29%、64.79% 和 61.56%。524 个具备配对参考的交接在首次接触前均满足连续性与道路约束，其中 522 个在全窗满足约束。[Val 选择收据](../../hierarchical_world_model/exiD/world_assets/causal_response_frozen.json)

15 段固定 Test 录像完成 23,703 个有效槽位窗口的四模式事实回归。背景 ADE/FDE 分别为实测回放 0/0 m、始终参考 1.024/2.538 m、始终自主 6.231/17.343 m、因果选择性控制权移交 1.052/2.640 m。匝道进入、主线制动和侧向迫近的可执行刺激分别引发 37/171、286/440 和 366/537 次目标交接，空间负对照新增交接 18/804。正向刺激下，676 个具备合法配对参考的交接在首次接触前均满足连续性与道路约束，其中 671 个在全窗满足约束。四项固定回归判据通过后封存世界。[Test 回归](../../hierarchical_world_model/exiD/world_evaluation/test_fixed/test_report.json) · [按机动和邻车情境分层的事实重建](../../hierarchical_world_model/exiD/world_evaluation/test_fixed/test_factual_maneuver_strata.csv) · [交接分层](../../hierarchical_world_model/exiD/world_evaluation/test_fixed/test_controlled_maneuver_strata.csv) · [世界封存](../../hierarchical_world_model/exiD/world_assets/frozen.json)
