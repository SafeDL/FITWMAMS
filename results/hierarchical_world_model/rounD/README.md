# rounD 交通世界与物理准入

当前论文使用[深化联合评价](../dataset_comparison/handover_deepening/integrated/benchmark_b.csv)。[首轮覆盖率](conformal_handover/coverage.csv)和[首轮风格接管](style_takeover/benchmark_a_test.csv)保留供回归核对。

复核离场前后的响应时，使用共同的[交互机会](response/opportunities.csv)与[背景车记录](response/background.csv)，再分别读取[原始响应](response/responses.csv)和[离场回放响应](response/exit_replay/responses.csv)。

## 经验误差移交与离场复核

**离场接触复核。** 对 37,698 次事实与脚本执行中可能出现离场的 23,898 次按原输入复跑。在 29,924 个车辆离场步直接读取后端接触对，发现 242 条离场背景接触记录，未涉及自车。4 个窗口共 32 次执行的有效前缀缩短。按新截止点重算[事实误差](response/exit_replay/factual.csv)、[分层结果](response/exit_replay/strata.csv)和[方向一致的动作检出](response/exit_replay/responses.csv)。在 3,357 次配对机会中，类 LitSim 确定性冲突触发移交的动作检出数由 237 降为 236，冻结 16 对经验误差移交基线仍为 65。计数反映脚本下的响应，不能解释为人类反应时间。本地 `response/exit_replay/` 下的 `coverage.csv.gz` 和 `departures.csv.gz` 分别记录执行覆盖与离场明细。

冻结世界使用 Val 选出的全角色因果交接，以及带地图可行性回退的结点平滑残差参考。IDM、残差和完整经验误差轨迹使用 Train 拟合。16 组误差轨迹保留多时刻的车辆位置与航向，交接根据当前可见的约束变化以及屏蔽自车前后的响应差异触发。[世界验证](world_evaluation/world_result.json) · [因果响应冻结](world_assets/causal_response_frozen.json) · [参考、动力学与误差库](world_assets/frozen.json)

四段留出录像的 3,154 个事实窗中，冻结 16 对经验误差移交基线保留 14,141 / 14,211 辆背景车的参考行为。全程参考轨迹跟踪、冻结 16 对经验误差移交基线、全程自主背景交通的观测 ADE 依次约为 0.650、0.653、5.590 m。ADE/FDE 的比较范围为事实观测与参考保持。对同一前缀的受控脚本分别记录刺激、可见约束变化、交接和动作检出。遗漏与尚未入场的邻车单列，具体方位按决策时可见状态记录。[事实比较](world_evaluation/causal_response_fixed/four_modes_factual.csv) · [受控情境](world_evaluation/causal_response_fixed/controlled_by_context.csv)

环内急刹条件的目标车接触由 63/884 降至 24/884，入环加速由 17/475 降至 16/475，空间负对照均为 12/1,130。空间负对照的刺激关联新增交接为零。结点平滑及地图回退把全窗无背景越界率从 84.40% 提升至 86.27%，背景 ADE 从 0.30146 m 降至 0.29038 m。固定录像回归和脚本刺激按各自证据口径解释。[受控配对效应](world_evaluation/causal_response_fixed/paired_controlled_effects.csv) · [残差和地图执行](../../diffusion/rounD/README.md) · 背景物理准入

## 无 ADS 背景物理准入

长尾与常规各 256 个接纳样本在新的 HighwayEnv 道路实例上逐一重跑，全窗背景无互撞且无越界率均为 100%，超过 92% 门槛。[三阶段 Flow 对照](../../normalizing_flow/rounD/README.md)记录了分布保真、初态合法率与固定初态重采样结果。

前后组来自同一顺序的三阶段候选流。前组取最先通过初态投影的 256 个候选，后组取最先通过完整准入的 256 个候选。两组共用 固定的残差 Diffusion 对照、校准跟踪参数和车道内参考调整。候选背景运动由本地 HighwayEnv 道路、车辆积分及车框碰撞工具链执行。背景预演移出自车，全窗核查背景旋转框道路占用、瞬时分离和一个 25 Hz 物理步的预测碰撞包络。自车只在开局前 5 帧做无 ADS 动力学可避让检查。发布软参考沿用同一套物理准入。

| 指标 | 长尾 | 常规 |
| --- | ---: | ---: |
| 全窗背景有效率，准入前 → 独立重跑 | 92/256 → 256/256 | 148/256 → 256/256 |
| 前 10 帧获证必撞下界，准入前 → 后 | 1/256 → 0/256 | 2/256 → 0/256 |
| 前 10 帧有限探针未找到无碰撞可行控制，准入前 → 后 | 17/256 → 1/256 | 8/256 → 5/256 |
| 原始抽样次数、通过率 | 727，36.04% | 522，49.43% |
| 每个接纳样本的并行墙时 | 0.122 s | 0.071 s |
| 准入所有候选的 HighwayEnv 物理步 | 98,191 | 73,010 |
| 接纳样本单独重跑的 HighwayEnv 物理步 | 38,144 | 38,144 |

前 10 帧必撞指标以名义背景轨迹为条件。证书保守上界化所有允许自车动作序列的状态变化，因此计数是下界。补充探针固定测试 100 组加速、转向组合，失败表示有限动作库未能提供可行证据。接纳条件只涉及 5 帧开局可行及全窗背景有效。两组共用同一原始抽样流，原始通过率包含最后一个批次中通过但超出目标数量的候选。

费用表记录原始抽样、残差推断、地图内参考调整、背景物理预演和筛后重跑。筛前每个样本的串行生成和参考构造费用为长尾 0.338 s、常规 0.268 s。筛后将所有拒收计入，对应的串行累计费用为 1.274 s、0.828 s。耗时为运行实测，跨硬件可用物理步和候选数复核。

主要拒收原因是背景预测撞击包络、背景互撞和背景越界。长尾依次涉及 378、377、157 次，常规依次涉及 221、219、86 次。原因可重叠。初态投影失败计入原始抽样次数和生成费用。[完整数值](qualification/qualification_comparison.json) · [长尾拒绝原因](qualification/tail_rejected_reasons.csv) · [常规拒绝原因](qualification/natural_rejected_reasons.csv)

## 官方 Flow Planner 部署

Neuweiler 环岛基线使用 MIT 许可的官方 Flow Planner 权重、静态 Lanelet2 适配和原生 nuPlan LQR。规划器输出在 25 Hz HighwayEnv 执行。开发诊断覆盖 256 长尾、256 常规与 2,338 个录像窗口。综合违规分别为 92、73、434 例，碰撞为 84、64、390 例，越界为 8、9、44 例。开发诊断与最终独立评价有各自的场景、统计和协议。[部署收据](gate_a/deployment.json) · [基线计数](gate_a/baseline_summary.csv) · [基线逐例](gate_a/flow_full_native_lqr_outcomes.csv) · [录像和生成窗面板](gate_a/panel.json) · [独立评价](../../ads/rounD/flow_planner/independent/README.md)

官方模型配置、权重身份与准入核对汇总于 [gate_a/deployment.json](gate_a/deployment.json)。
