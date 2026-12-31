# rounD Flow-Planner 策略参数微调与历史评价

当前[发现、交还与微调](../../dataset_comparison/README.md#等预算发现与策略参数微调)使用独立的封存批次。在[核心层投稿统计](../../dataset_comparison/closed_loop/paired_score_statistics.csv)中按 `group=rounD` 查阅。

[选材名单](closed_loop/natural_repair/selection/roster.csv)含主方案 463 例与固定一步对照 91 例。主方案覆盖 103 个种子场景，[训练回执](closed_loop/natural_repair/training/minimal_k_star_natural/receipt.json)记录 400 次更新。保持对照的权重来源和开发检查范围见[跨域说明](../../dataset_comparison/README.md#等预算发现与策略参数微调)。

## 早期搜索与独立评价

早期结点对照保留 256 个[起点身份](mechanism/knots/roots.json)、[准入记录](mechanism/knots/admission.csv)和[逐起点结果](../../../normalizing_flow/rounD/knot_comparison/by_origin.csv)。清单中的 `shared/` 路径只记录当时的场景位置。本地仍保留机制面板的 1,024 个场景。论文[条件结点统计](../../dataset_comparison/risk_quota/conditional_knots.csv)使用独立的 64 个起点，每个起点抽样 32 次。

官方 Flow-Planner 在相同世界中接受实测自由流速度、短时物理支持和接触方位核查。构造反事实安全示范时，用当前在场邻车的位姿和静态 Lanelet2 推断邻车路线，以同一物理前缀和原生 LQR 验证安全后缀。历史等费用搜索登记共享 80 个长尾种子场景，每个搜索方法每次登记 450,000 个 25 Hz 物理步，合并得到 868 个去重碰撞示范和 102 个独立种子场景。[物理审计](audit/audit_gate.json) · [反事实安全示范](witness_gate_observed_routes/witness_gate.json)

历史搜索记录中的部分协议摘要不一致，缺少逐行账本，三轮共用同一初始种子池，结果只作描述。

自然保持与长尾纠正使用相同可训练层、官方初始化和 1,000 次更新。纠正组用连续决策的执行指令与分支联合概率监督让行、保速响应。保持对照覆盖环岛常规安全驾驶和原生 nuPlan 录像。[保持对照协议](repair/observed_routes/conditional_repair/training_protocol.json) · [保持对照权重](repair/observed_routes/conditional_repair/weights.json) · [原生保持回归](repair/observed_routes/conditional_repair/native_Natural-Keep-Only.csv) · [联合序列训练与开发验收](repair/observed_routes/joint_sequence_refit/development_gate.json)

独立评价使用 5,000 个长尾、5,000 个常规和 4 段录像的 2,338 个固定窗口。相对官方原版，长尾综合违规由 1,854 降至 1,613，常规由 1,307 降至 1,098。采用实测窗前历史的录像回归由 437 降至 306。[独立终测报告](independent/README.md) · [当前 ADS 复核范围](../../../../ads/README.md)

本批越界专项已停止。[权重收据](repair/observed_routes/joint_sequence_refit/weights.json) · [新增越界](../../dataset_comparison/rounD_added_events.csv)

## 环岛早期碰撞与慢行审计

官方 Flow-Planner 的 2,338 个真实录像窗全部通过 15 步与 20 步无 ADS 控制复验。生成开发长尾 249/256、246/256 通过，常规 253/256、253/256 通过。延长至 20 步后，1 个生成长尾窗的原始后方碰撞发生于第 7 步，背景按冻结参考跟踪时可证明至第 8 步存在所有受限自车动作都无法避免的接触。第一个共同在场帧的后车与自车速度差约 9.24 m/s。另有 12 个生成窗在 20 步内没有找到安全脚本，保留其资格。该可达界以固定名义背景为条件。搜索仅可排除具有对应短时名义碰撞界的生成初态，交接模型保持冻结。

按自车车头方向前后各 ±45° 划分，官方策略开发长尾 86 起碰撞中前／后／侧为 20／45／21，开发常规 52 起为 10／21／21，真实录像 390 起为 93／105／192。改变后向扇区至 ±60° 时相应后撞计数为 55、26、155。逐例表保留连续角度和速度。采用 ±45° 时，官方策略无交接的 41 例长尾后向接触中，39 例在至少一个决策点已有名义经验样本支持接触，34 例曾满足跟驰角色。余下情况同时涉及未形成同走廊跟驰、角色支持与触发时序。宽松走廊检查与原规则出现边界差异，现有证据不足以确认纯几何代码遗漏。接触方位用于描述几何。

真实自由流筛选要求前 1.52 秒实测无遗漏或未入场上下文、共同观测时车框间距至少 5 m、各决策点无可见前后车或环内冲突。四段录像共筛出 49 窗，官方首帧预测前 1.5 秒的后轴路径平均速度为 4.78 m/s，同窗口量测为 7.64 m/s，四段录像均呈负差。全 2,338 窗的闭环平均通行进度为 24.59 m，同窗人类为 36.97 m。核查确认限速使用 m/s、自车位姿为后轴局部坐标、官方轨迹以 20 点动作片段和 10 点重叠取平均。速度差在进入跟踪器之前已出现，支持将官方权重在该域的慢行作为双向修复靶点。

[物理审计收据](audit/audit_gate.json) · [逐窗接触审计](audit/contacts.csv) · [物理支持汇总](audit/physical_support_summary.csv) · [自由流逐录像差值](audit/flow_free_flow_summary.csv)

## 邻车可见路线与反事实安全示范

自车使用任务路线。邻车路线由当前在场位姿、航向和静态 Lanelet2 连通性推断，未知环内出口按继续环行估计，随后随观测更新。每个纠正后缀从同一物理前缀经原生 LQR 重跑，逐值核对指令、状态和在场掩码。

| 来源 | 官方失败窗 | 安全且可复验 | 到达状态后缀 | 起点回退 |
| --- | ---: | ---: | ---: | ---: |
| 生成长尾 | 92 | 56 | 48 | 8 |
| 生成常规 | 73 | 48 | 42 | 6 |
| 四段录像固定回归 | 421 | 375 | 350 | 25 |

生成长尾复验率 60.9%，到达状态后缀率 52.2%。25 个后撞与 27 个前撞／侧撞窗恢复，满足反事实安全示范准入条件。每个合格后缀都从相同物理前缀复验，逐值核对指令、状态和在场掩码。单元测试修改隐藏邻车路线和未在场车辆状态，验证可见路由估计保持一致。[准出](witness_gate_observed_routes/witness_gate.json) · [逐例结果](witness_gate_observed_routes/gate_a_recoveries.csv) · [物理步计费](witness_gate_observed_routes/gate_a_attempt_steps.csv) · [协议](witness_gate_observed_routes/protocol.json)

## 可见路线的等费用搜索

求解器依据当前在场位姿与 Lanelet2 推断邻车路线。三种搜索方法共用 80 个长尾种子场景，各做三次技术重复。初筛共 384 个候选，排除既往搜索、修复和开发身份。九份回执各登记 450,000 个 25 Hz 物理步，逐步支付情况无法复核。计费包括共同准入、ADS 闭环、应对尝试和原生 LQR 复验。

| 搜索方法 | 每轮平均去重碰撞示范 | 每轮平均独立种子场景 | 每轮平均已知情境 | 五尺度平均几何覆盖 |
| --- | ---: | ---: | ---: | ---: |
| 均匀子集 | 242.33 | 27.33 | 9.00 | 106.93 |
| 基础自适应 | 289.67 | 25.33 | 9.00 | 139.80 |
| 完整等费用自适应 | 290.67 | 46.00 | 10.00 | 144.93 |

完整组在五个几何尺度均提升。合并去重得到 868 个碰撞示范、102 个独立种子场景。最大单种子占比 10.03%，在第二次重复中完整组以更多独立种子场景和情境获得较少碰撞示范。三轮汇总通过全部事前准出标准。

[历史等费用对比](../../dataset_comparison/four_domain_equal_budget.csv)

## 已到达状态的联合序列训练

71 条可复验安全序列覆盖 27 个决策及 23 个种子场景。双周期序列的后一个观察取自首周期的实际执行，由原生 LQR 核对控制与状态。先抽取种子场景，同一种子场景的同一决策优先双周期，再按配对通行进度选取。续训的 200 次更新使用与无失效纠正保持对照匹配的总预算、可训练层和保持样本配额。100 次更新替换了 260 个纠正位置，长尾让行、长尾保速、常规让行分别为 87、100、73 个。[训练协议](repair/observed_routes/joint_sequence_refit/training_protocol.json) · 本地批次 `repair/observed_routes/joint_sequence_refit/training_batches.npz` · [训练账本](repair/observed_routes/joint_sequence_refit/training.csv) · [权重收据](repair/observed_routes/joint_sequence_refit/weights.json)

| 开发 | 综合违规 | 碰撞 | 越界 | 后向碰撞 | 前向及侧向碰撞 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 长尾 256 窗 | 80 → 69 | 69 → 58 | 11 → 11 | 38 → 38 | 31 → 20 |
| 常规 256 窗 | 71 → 55 | 64 → 50 | 7 → 5 | 26 → 25 | 38 → 25 |

共同安全的常规开发窗中通行进度增加 0.164 m。2,979 个原生 nuPlan 窗的 1.5 s ADE 漂移为 +0.02925 m。开发证据满足准入条件，冻结权重通过独立终测。[开发准入](repair/observed_routes/joint_sequence_refit/development_gate.json) · [配对统计](repair/observed_routes/joint_sequence_refit/metrics.csv) · [原生回归](repair/observed_routes/joint_sequence_refit/native_Tail-Repaired.json) · [独立结果](independent/README.md)

训练源程序直接读取封存入批样本、原生监督和外部提供的初始化权重，并校验其 SHA-256。发布权重、原生回归和独立结果可直接复核。[续训源码](../../../../ads/flow_planner/rounD/joint_sequence_refit.py)
