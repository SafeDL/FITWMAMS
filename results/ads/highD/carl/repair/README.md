# CaRL 三子集对称验证

CaRL 在三个互斥长尾子集上共享保持训练与独立评价协议。三个子集为基础搜索 `baseline_subset`、满预算自适应搜索 `full_budget_adaptive` 和等费用自适应搜索 `equal_cost_adaptive`。[ADS 方法与实现](../../../../../ads/README.md) · [三子集跨算法一致性](../../../README.md#三个训练子集的修复一致性)

从 12,000 个保持候选中筛得 11,811 个安全实例，9,448 个用于训练，2,363 个用于验证。三个子集共用长尾与常规各 1,024 条开发基线轨迹。[保持实例与执行记录](inputs/keep/materials.json) · [固定开发面板](../../training_inputs/development_panel/)

暂停前第二对所提组有 712 次完整 ADS 提交。第 713 次按原预留计入 1 次 ADS 调用和 149 个物理步，合格输出和反馈均为零。实际耗时缺失，墙钟与 CPU 分别按同臂暂停前完整 ADS 调用的最大观测值 1.468 s 和 1.470 s 计入。恢复前重新核查原提交费用、资源账本及反馈，审计通过。[恢复核算](root_conditioned_search/carl/repeat_1/allocated/recovery.json)

已重标全部 11,811 个既有安全保持实例。训练集含 142,681 个跟驰制动锚点、42,538 个横向保持锚点、87,577 个屏蔽纵向克隆的自由流锚点。前两层允许重叠。固定锚点与闭环开发面板用于比较原生表征与零初始化交互投影，开发通过后进入跨库训练与独立评价。[新版保持材料](keep/contextual_materials.json)

本轮全量 ADS 回归校验通过。使用一条正式搜索材料复核三项资格、示范张量与同一时刻的因果上下文，30 个动作锚点中有 23 个符合纠正标注条件，其中 7 个位于关键窗口。当前程序按三对等费用搜索、两库追加采集、资格与隔离校验、开发定型、跨库训练和独立评价顺序推进。

正式搜索按已冻结的官方策略源码与模型摘要运行。新版学生的交互投影和前车制动配置接入独立的训练、加载及部署路径，保持搜索续跑的源码身份可核验。原始搜索账本随对应子集保存，保留的物理实例与执行张量由冻结路径解析后读取。[交互投影](../../../../../ads/carl/repair_interaction.py) · [新版部署](../../../../../ads/carl/front_brake_policy.py)

子集 2（满预算自适应搜索库，`full_budget_adaptive`）开发验证对原生表征、交互投影各拟合学生。跟驰留出锚点的目标加速度差中位数允许上移至 0.15 m/s²，横向避让锚点的转向幅值中位比要求在 0.8 至 1.2 之间，原策略过度制动的自由流锚点要求目标加速度差中位数为正。闭环要求长尾碰撞和越界均低于官方、常规前车碰撞及联合事件不高于官方。表征选择先看开发条件是否通过，再依次比较长尾碰撞、常规前车碰撞、长尾越界，同分采用原生表征。

## 搜索多样性增强机制与三子集材料采集

> **与首轮统一协议搜索的分工说明：** 论文主实验表统一采用 [search_source_and_carl](../../failure_search/README.md) 中与 Diffusion Planner 同协议的首轮等费用搜索对比（CaRL 去重合格失效均值 `298.33 → 448.00`，**+50.17%**；1 m 轨迹覆盖 `27.00 → 50.33`，**+86.41%**）。本节记录针对 CaRL 低基准失效率（易在终端阶段锁死于少数最早碰撞根）专项引入**终端未失效新根探索槽位、按根分位数推进与同根同情境对数衰减**后的多样性增强机制实验，以及据此采集的 CaRL 三互斥训练子集。

六个作业均已完成并通过执行审计。表中数量按所提组／传统组报告。

| 技术重复 | 共同费用（s） | 去重合格失效 | 独立根 | 规则组合 |
| --- | ---: | ---: | ---: | ---: |
| 0 | 3,295.979 | 392／315 | 5／2 | 33／16 |
| 1 | 3,630.998 | 471／604 | 3／1 | 15／18 |
| 2 | 3,551.707 | 275／619 | 4／3 | 16／43 |

所提组平均产量为 379.33，传统组为 512.67，下降 26.01%。规则组合均值为 21.33／25.67。所提组每对均覆盖更多独立根，五个距离尺度的覆盖数均值均增加，其中 4 m 尺度三对均增加。子集 3（等预算自适应搜索库，`equal_cost_adaptive`）在复核材料资格与身份划分前有 1,138 条输出、12 个根。子集 2（满预算自适应搜索库）与子集 1（基础子集搜索库）按计划继续采集。[共同费用汇总](root_conditioned_search/carl/comparison/report.json) · [五尺度覆盖](root_conditioned_search/carl/comparison/trajectory_geometry.json) · [等预算自适应库原始数量](root_conditioned_search/carl/comparison/material_feasibility.json)

按共同费用内的首次合格输出追溯，终端探索分别在 3、2、1 个此前未失效的根上首次发现合格失效。三次重复的终端探索共访问 76、92、87 个根。[逐根与父代角色复核](root_conditioned_search/carl/comparison/root_search_diagnostics.json) · [行为覆盖](root_conditioned_search/carl/comparison/behavior_coverage.csv)

已逐条复核子集 3（等预算自适应搜索库）的 1,138 条材料，全部通过官方失效、专家安全执行和 CaRL 命令安全执行的资格核验。库内有 12 个身份连通分量。[已核验的等预算自适应材料](materials/matched_verified.json)

子集 2（满预算自适应搜索库）三次采集共完成 5,000 次 ADS 执行，执行审计均通过。逐条复核得到 1,667 条合格执行，按物理失效去重后为 1,159 条，来自 12 个独立根和 12 个身份连通分量。[满预算库重复 0](acquisition/root_conditioned/expanded/repeat_0/report.json) · [重复 1](acquisition/root_conditioned/expanded/repeat_1/report.json) · [重复 2](acquisition/root_conditioned/expanded/repeat_2/report.json) · [已核验的满预算自适应材料](materials/expanded_verified.json)

子集 1（基础子集搜索库）也完成 5,000 次 ADS 执行，三个审计均通过，重复 0、1、2 分别得到 8、17、21 条去重合格失效。三库完成联合隔离与标注，七项身份及完整外生实现均无重叠。[基础子集搜索材料](materials/guided_verified.json) · [联合划分与锚点统计](materials/annotated_split.json) · [原始轨迹迁移核验](materials/storage.json)

| 纠正库（论文命名／冻结键） | 训练实例／独立根 | 留出实例／独立根 | 训练合格锚点 | 其中关键窗口锚点 |
| --- | ---: | ---: | ---: | ---: |
| 子集 1：基础子集搜索（`baseline_subset` / `carl_guided_tail`） | 31／14 | 4／3 | 295 | 136 |
| 子集 2：满预算自适应（`full_budget_adaptive` / `carl_adaptive_expanded_tail`） | 982／10 | 70／2 | 10,694 | 4,704 |
| 子集 3：等预算自适应（`equal_cost_adaptive` / `carl_adaptive_matched_tail`） | 575／10 | 34／2 | 7,128 | 2,401 |

主动横向避让训练锚点在子集 1、2、3 中分别为 0、47、0。四类机动按实际有样本的类别取样，缺失类别在材料统计中保留。

子集 2 初始学生完成 250 步训练。使用该学生在 256 个保持训练根上查询到达状态，得到 13 条经全窗安全验证的跟驰制动后缀及 57 个可训练锚点。[初始训练](training/initial/native_features/carl_adaptive_expanded_tail.json) · [后缀证据](suffixes/materials.json) · [保持材料隔离](materials/keep_isolation.json)

## 开发对照与配方调整

原生表征开发对照中，官方与子集 2 学生的长尾碰撞为 8 → 5，越界为 15 → 14，常规碰撞为 7 → 1。学生在已知危险留出集完成 41／70 个全交通安全修复，分布于 1／2 个根。固定横向避让锚点的转向幅值中位比为 0.621，自由流过度制动锚点的目标加速度中位差为 −0.075 m/s²。原生表征组未通过开发条件。[原生表征开发对照](development/native_features/comparison.json)

交互投影组固定锚点的横向避让转向幅值比为 0.563，过度制动自由流加速度中位差为 −0.032 m/s²。追加开发对照使用交互投影，关键保持配额固定为 6 个跟驰制动和 6 个横向避让锚点，关键保持损失权重为 0.75。安全后缀仅施加纵向监督，权重为 0.125。使用同一纠正批内已验证的自由流解除制动锚点额外计算同权纠正损失。保持材料、学习率、步数、分轴掩码和开发判据沿用原对照。[交互投影固定锚点](development/interaction_projection_carl_adaptive_expanded_tail_anchors.json)

均衡保持组通过全部固定观测判据。学生的长尾碰撞为 6，长尾越界为 15（与官方相同）。梳理 5 个新增越界后，均定位在左侧外边缘。进一步的开发对照从原有安全保持训练根提取 1,278 个边缘回正锚点，向外横向速度至少 0.15 m/s、车身距外边缘至多 1.25 m，且官方转向朝内。横向保持配额中的 3 个锚点来自这类情境，已验证自由流解除制动的额外权重从 0.25 调到 0.50。[均衡保持对照](development/interaction_projection_balanced_retention/comparison.json) · [边缘回正锚点](keep/road_edge_retention.json)

边缘回正组的官方与学生长尾碰撞为 8 → 4，学生长尾越界为 6，常规碰撞为 2。固定横向避让锚点的转向幅值中位比为 0.728，低于预先设定的 0.8。下一轮开发训练在相同边缘回正配方上增加相对转向误差项。该项只作用于关键保持批内原策略转向幅值至少 0.025 的成功锚点，使用相对于官方转向幅值的有符号误差平方，权重为 0.25，并进入纯关键保持目标。[边缘回正开发对照](development/interaction_projection_road_edge_retention/comparison.json)

相对转向保持配方通过并冻结。开发长尾碰撞由官方 8 降至学生 5，学生越界从官方 15 降到 10。常规碰撞从 7 到 2，常规联合事件从 11 到 6，常规前车跟踪碰撞为 0。固定避让转向幅值中位比为 0.808，跟驰及过度制动自由流的目标加速度中位差为 −0.190 与 +0.046 m/s²。子集 2 已知危险留出集的全窗修复为 33／70，涉及 1／2 个根。现按相同配方零调参训练其余两个纠正库。[通过的开发核验](development/interaction_projection_relative_steering_retention/gate.json) · [配方冻结](development/recipe_freeze.json)

子集 1（基础子集搜索库）和子集 3（等预算自适应搜索库）按冻结配方完成训练。已知危险留出集中，子集 1 学生全窗修复 4／4 例（覆盖 3／3 个根），子集 3 学生修复 32／34 例（覆盖 2／2 个根）。子集 3 训练曾发生一次 Python 段错误，从已保存的第 150 步恢复，按原优化器和采样状态训练至第 250 步。四策略检查通过后生成新独立面板。[子集 1 留出](development/carl_guided_tail_known_danger.json) · [子集 3 留出](development/carl_adaptive_matched_tail_known_danger.json) · [新面板生成契约](cohorts/contract.json)

所有冻结模型使用同一批保持留出观测。加速度差、转向幅值比均为中位数。原生误差是相对官方请求的逐步 MAE，按留出根等权统计。

| 策略 | 跟驰加速度差（m/s²） | 避让转向幅值比 | 自由流过度制动锚点加速度差（m/s²） | 原生加速度 MAE（m/s²） | 原生横摆率 MAE（rad/s） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 子集 1：基础子集搜索 | −0.294 | 0.879 | −0.052 | 0.0097 | 0.00056 |
| 子集 2：满预算自适应 | −0.189 | 0.808 | +0.046 | 0.0097 | 0.00120 |
| 子集 3：等预算自适应 | −0.260 | 0.696 | +0.008 | 0.0115 | 0.00076 |

逐锚点记录见三个开发诊断文件。[子集 1 学生](development/interaction_projection_relative_steering_retention_carl_guided_tail_anchors.json) · [子集 2 学生](development/interaction_projection_relative_steering_retention_carl_adaptive_expanded_tail_anchors.json) · [子集 3 学生](development/interaction_projection_relative_steering_retention_carl_adaptive_matched_tail_anchors.json)

## 独立评价

独立长尾和常规自然总体各含 5,000 个实例及 5,000 个独立根。封存前的策略执行数为 0，历史用途审计涵盖 60 组记录与 9 份使用账本。10,000 个实例、独立根和完整外生实现与历史材料零重叠。四策略（官方原版与三个子集修复版）完成全部 40,000 次配对闭环执行，缺失执行、无效执行和与训练材料的物理轨迹重复均为 0。[新面板封存](cohorts/sealed.json) · [隔离审计](independent/isolation.json) · [执行和统计冻结](independent/freeze.json) · [逐条执行审计](independent/execution_audit.json)

| 策略 | 长尾碰撞 | 长尾越界 | 长尾碰撞或越界 | 常规碰撞 | 常规越界 | 常规碰撞或越界 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 官方原版（`official`） | 35 | 57 | 92 | 18 | 35 | 53 |
| 子集 1：基础子集搜索（`baseline_subset`） | 18 | 10 | 28 | 10 | 10 | 20 |
| 子集 2：满预算自适应（`full_budget_adaptive`） | 24 | 45 | 69 | 10 | 26 | 36 |
| 子集 3：等预算自适应（`equal_cost_adaptive`） | 19 | 27 | 46 | 9 | 12 | 21 |

三组修复策略在独立长尾与常规面板上的碰撞数、越界数及联合事件数**全部低于官方原版**：
- **独立长尾面板（5,000 例）：** 子集 1（基础子集搜索）与子集 3（等预算自适应）相对官方的长尾联合事件率差分别为 −1.28 和 −0.92 个百分点，双侧 95% 区间分别为 [−1.758, −0.794] 和 [−1.463, −0.374]（单侧 95% 上界 −0.853 和 −0.440 个百分点）；长尾纯碰撞从 35 起降至 18 和 19 起（单侧 95% 上界 −0.055 和 −0.015 个百分点，均获得统计支持）。子集 2（满预算自适应）相对官方的长尾联合事件从 92 降至 69（率差 −0.46 个百分点，双侧区间 [−0.999, +0.081]），纯碰撞从 35 降至 24。
- **独立常规面板（5,000 例）：** 三组修复策略将常规综合违规从官方 53 起一致降至 20／36／21 起（3/3 子集单侧 95% 上界均严格小于 0），常规纯碰撞从 18 起一致降至 10／10／9 起（消除了首轮常规前车碰撞回升）。所有策略均无新增避让停车；三组学生在同一个常规实例因全窗安全减速跟驰被记为 1 例停滞（官方在该实例第 112 物理步碰撞终止）；在官方原本全交通安全的常规实例上，三组行驶进度中位差分别为 −1.602、−0.538 和 −0.973 m。[独立统计报告](independent/report.json) · [配对效应与区间](independent/paired_effects.csv) · [碰撞情境](independent/collision_context.csv) · [通行进度](independent/progress.csv) · [全部逐例配对](independent/paired.csv)

已导出两个面板的 16 组配对 GIF 和逐帧物理 CSV，覆盖修复、保持、持续失效和新增回归。完整逐例表保留了所有失效类型转换。[回放与逐帧数值索引](independent/paper_evidence/README.md)

## 搜索协议沿革与复核依据

当前实现包括终端阶段四个尚未发现失效的根探索槽位、同根同情境收益衰减、关键窗口及动作分层采样、零初始化交互上下文投影、纯保持梯度投影以及基于请求目标加速度的因果前车制动保持。

保持池复用了原有 11,811 个已验证安全实例，训练／验证仍为 9,448／2,363。新标注覆盖跟驰制动与横向动作；[材料清单](keep/materials.json)记录实际分层数量。标注不增加任何安全执行样本。

首轮多样性增强等完整费用搜索（`cost_matched_search/`）使用预先冻结的协议、三个技术重复及配对根流。六个正式作业均通过执行审计。按各对共同完整费用前缀汇总如下；表中数量均为“所提／传统”：

| 技术重复 | 共同费用（s） | 合格去重失效 | 产量变化 | 独立根 | 规则组合 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 3,575.874 | 426／338 | +26.04% | 7／4 | 48／28 |
| 1 | 3,795.934 | 380／479 | −20.67% | 5／1 | 46／26 |
| 2 | 3,316.612 | 453／444 | +2.03% | 5／4 | 37／17 |

合格失效均值为 419.67／420.33（−0.16%），规则组合均值为 43.67／23.67（+84.51%）。等数量抽样时规则组合为 43／28、46／24、37／17。五个距离尺度的 15 项比较中 14 项覆盖增加，重复 0 的 4 m 尺度为 22／25；五尺度的重复均值均增加。规则组合数表示固定行为—上下文分类的组合覆盖，不表示新增失效机理种类。[正式汇总](cost_matched_search/carl/comparison/report.json) · [五尺度数值](cost_matched_search/carl/comparison/trajectory_geometry.json)

所提组每次重复的最大单根占比为 25.59%／22.37%／30.24%，传统组为 47.63%／100%／95.27%；所提组三次合计覆盖五类基础行为，传统组覆盖三类。该结果支持根集中程度降低及覆盖扩大。[行为覆盖与根集中程度](cost_matched_search/carl/comparison/behavior_coverage.csv) · [可行性依据](materials/matched_feasibility.json)

日志复核定位到两个实现口径：探索分位数原按全部变体计权，使新根被同根的重复变体挤出候选范围；探索父代虽未碰撞，算子反馈仍使用全局碰撞阈值。三次共同费用前缀中有 59／40／64 次严格风险提升未获推进奖励，遗漏弱奖励合计约 0.0442。相同已保存状态按实例／按根计权时，候选资格数分别为 12／82、15／83、12／79；这些资格重算不代表实际发现了相应数量的新失效。[逐根数值](cost_matched_search/carl/comparison/root_search_diagnostics.csv) · [诊断定义与汇总](cost_matched_search/carl/comparison/root_search_diagnostics.json)

修正按根分位数与探索父代局部反馈后的正式复核独立冻结于 [root_conditioned_search/search_protocol.json](root_conditioned_search/search_protocol.json)：六个作业、三个新配对种子流，每臂 ADS 上限仍为 1,667／1,667／1,666，完整费用约束不变。子集 3（`equal_cost_adaptive`）读取 `root_conditioned_search/` 的共同费用前缀结果，子集 1（`baseline_subset`）与子集 2（`full_budget_adaptive`）使用 `acquisition/root_conditioned/` 的采集链。[所提组重复 0 报告](root_conditioned_search/carl/repeat_0/allocated/report.json) · [传统组重复 0 报告](root_conditioned_search/carl/repeat_0/uniform/report.json) · [所提组重复 1 报告](root_conditioned_search/carl/repeat_1/allocated/report.json) · [传统组重复 1 报告](root_conditioned_search/carl/repeat_1/uniform/report.json) · [所提组重复 2 报告](root_conditioned_search/carl/repeat_2/allocated/report.json) · [传统组重复 2 报告](root_conditioned_search/carl/repeat_2/uniform/report.json)
