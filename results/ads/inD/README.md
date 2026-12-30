# inD 无信号交叉口与 VectorPlanner 评价

33 段 25 Hz 录像按整段划分为 21 段 Train、6 段 Val、6 段 Test。[录像划分](../../evt/inD/recording_protocol.json)

当前[选材名单](vector_planner/closed_loop/natural_repair/selection/roster.csv)含主方案 435 例与全程教师对照 229 例。主方案覆盖 83 个种子场景，更新 250 次。[训练回执](vector_planner/closed_loop/natural_repair/training/minimal_k_star_natural/receipt.json) · [开发检查](vector_planner/closed_loop/natural_repair/dev_gate/) · [核心层投稿统计](../dataset_comparison/closed_loop/paired_score_statistics.csv)（`group=inD`）

历史实测回放保留[接缝修复案例](../../hierarchical_world_model/inD/world_evaluation/log_replay_gate/repaired_seam.csv)与[仍有驶离的案例](../../hierarchical_world_model/inD/world_evaluation/log_replay_gate/remaining_departure.csv)。每例含 150 帧，按 `window_id` 和 `frame` 定位。

## 源风险与冻结交通世界

- **源风险标定**　广义旋转安全包络风险与整录像留出 POT-GPD 标定完成，五档概率平均绝对标定误差 `0.110` 个百分点。[标定表](../../evt/inD/evt_test_calibration.csv) · [录像划分](../../evt/inD/recording_protocol.json)
- **可执行范围。** 2,734 个源尾窗中，750 个保留了尾部风险和峰值交互，占 27.43%。焦点车辆静止停放、焦点路线不可达和峰值交互遗漏分别占 1,909、24 和 51 个窗。下游结果适用于纳入的机动车交互。[筛选统计](../../hierarchical_world_model/inD/slots/coverage.json)
- **交通世界。** 六段 Test 录像共 1,813 窗。实测回放、始终参考、始终自主和因果选择性控制权移交的背景 ADE 依次为 0、0.567、2.552 和 0.598 m。空间负对照新增交接为 0/218。23 个登记出口通过 HighwayEnv 实测步进。[事实回归](../../hierarchical_world_model/inD/world_evaluation/test_fixed/test_report.json) · [实测回放门禁](../../hierarchical_world_model/inD/world_evaluation/log_replay_gate/report.json) · [世界封存](../../hierarchical_world_model/inD/world_assets/frozen.json)
- **交接与准入。** 可比交接在早期让行 78/78、无保护进入 149/149 两组中通过接触前道路合法性检查。因果选择性控制权移交模式在 15,918 个已接管 NPC 车帧中修正 1,348 帧。Gate A 通过长尾和常规各 320 个实例。[Diffusion 门禁](../../diffusion/inD/reference_test_protocol.json) · [长尾准入](../../hierarchical_world_model/inD/qualification/gate_a_qualification/tail.json) · [常规准入](../../hierarchical_world_model/inD/qualification/gate_a_qualification/natural.json)

## VectorPlanner 准入、搜索与纠正材料

现行 Base 采用单层邻车注意力及当前时刻可见性掩码，保留 `τ = 0.8 s` 衰减解码、真实路缘约束的回正增强与五步物理 LQR 执行对齐。单层复现沿用 21 段非尾 Train 的 2,600 窗、15,600 锚点和独立的 96 窗 Val 准入面板。工程采用预登记的原始单层权重，经重载和闭环回放复核，四项准入检查均通过。同一训练材料上的两次复训权重与损失日志逐字节一致，复训结果随训练收据记录。[训练收据](vector_planner/base_adaptation/training.json) · [Base 冻结收据](vector_planner/base_admission/base_decision.json) · [Val 详情](vector_planner/base_admission/revalidation/admission.json) · [训练与准入队列](vector_planner/cohorts/)

| 96 窗 Val 指标 | 现行单层 Base |
| --- | ---: |
| 综合违规／碰撞／越界 | 24／7／17 |
| 站点 3 右转越界 | 0/2 |
| 软件回退 | 0 |
| 无约束进度中位数 | 各机动均落入 Train P10–P90 |

### 等预算搜索与执行示范

**第七轮修复所用的历史搜索。** Adaptive 与 Uniform 各运行三轮，每轮执行 450,000 个 25 Hz 物理步，每轮共享 70 个初始种子场景。Adaptive 分别复验 213、235、231 例失效，Uniform 分别复验 203、268、185 例。综合失效合计 679 对 656，碰撞合计 155 对 238。Adaptive 在三轮分别覆盖 34、31、29 个种子场景，Uniform 为 23、29、18。Adaptive 的最大单种子占比平均低 29.00 个百分点。

500 例纠正材料含 155 例碰撞和 345 例纯越界。越界案例的反事实安全示范沿用 Base 实际到达的物理前缀，以 `0、−0.5、+0.5、−1.4、−3.0 m/s²` 的顺序闭环复验，各档成功 122、57、2、57、107 例。双次复验软件回退为零。常规保持池有 443/640 个合格窗、3,987 个执行锚点。本地 `vector_planner/repair/` 下的 `materials/tail.json` 记录纠正材料，`keep/materials.json` 记录自然驾驶保持池。

长尾安全保持池由冻结 Base 在 640 个合格长尾场景中筛出 350 个全窗安全实例，提供 3,148 个五步执行锚点。保持池、开发面板和既有执行身份均计入独立封存前的排除清单。[长尾保持材料](vector_planner/repair/tail_keep/materials.json)

### 移除独立 reference 提议后的配对诊断

历史搜索使用零潜变量解码。仅改变参考种子不改变标称参考轨迹，Adaptive／Uniform 各有 207／544 次该类提议，消耗 48,882／123,114 步，无新合格产出。上述历史表保留全部已付成本。

另以主种子 20260926 派生三个独立随机流。每对共享初始的 70 个种子场景，按账本逐行核对共同前缀。两种方法均以 0.25 的概率独立先验采样，无父节点时也从先验抽取。对父节点的提议固定 0.20 为联合扰动，其余 0.80 在结构、初态和结点间均分或按原自适应机制分配。冻结策略、世界及生成模型均与历史搜索同哈希。六次运行各计满 450,000 物理步，包含背景准入、策略执行、反事实安全示范复验及截断。付费行的种子场景和外生标识与历史排除集、开发筛选及第七轮独立生成面板均无重合，三对之间也无重合。

| 轮次 | 搜索 | 有效失效的独立种子数 | 1 m 覆盖 | 合格失效 | 碰撞 | 越界 | 最大单种子占比 | 墙钟秒 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | Uniform | 20 | 111 | 216 | 88 | 128 | 27.78% | 1,490.09 |
| 0 | Adaptive | 25 | 134 | 216 | 67 | 149 | 14.81% | 1,337.41 |
| 1 | Uniform | 24 | 137 | 291 | 80 | 211 | 48.11% | 1,031.79 |
| 1 | Adaptive | 32 | 133 | 274 | 91 | 183 | 20.80% | 1,271.47 |
| 2 | Uniform | 31 | 108 | 235 | 106 | 129 | 25.96% | 1,572.39 |
| 2 | Adaptive | 40 | 140 | 242 | 55 | 187 | 12.40% | 1,251.71 |

Adaptive 三轮多覆盖 5／8／9 个种子场景，最大单种子占比均更低。1 m 覆盖变化为 +23／−4／+32，合格失效变化为 0／−17／+7。三轮合计 Adaptive／Uniform 为 732／742 起，其中碰撞 213／274、越界 519／468，无同时发生的案例。墙钟从模型加载完成后起计，包含场景生成及执行，指标汇总另列于 `with_metrics_s`。六次运行并行且与 highD 共享设备，不推断速度优势。三对技术重复仅作描述，不并入历史主表，不用于训练、解释旧纠正材料或重开第七轮终测。

## 因果后向筛选与执行对齐修复

仅在当前可见后车沿自车走廊逼近且前方畅通时保留后向碰撞监督。后向锚点从 47 例的 196 个筛至 11 例的 28 个，统一应对家族后保留 26 个。路由器加入八维扇区运动学特征，`pace` 专家限幅为 `0.25`。中性路由监督对未扰动 Train、Natural-Keep 和 Tail-Safe-Keep 三路等权，Train 中前方有车的锚点采用两倍采样权重。250 步候选一次通过五项开发门禁。长尾综合违规由 Base 的 151 例和保持对照的 153 例降至 139 例，双对照的共同安全进度变化为 −0.301／−0.365 m。Val 预测漂移为 0.01825 m，96 窗的 `P(pace)` 均低于 0.10。[现行冻结收据](vector_planner/repair/development/release.json) · [开发配对](vector_planner/repair/development/20260926/250/decision.json) · [训练协议](vector_planner/repair/20260926/protocol.json)

冻结训练协议的 `router_supervision` 文本沿用了第六轮描述。第七轮实际执行的三路等权配方由 `neutral_balance` 字段记录，训练代码和定向测试均可复核。[中性监督 `neutral_loss`](../../../ads/vector_planner/inD/repair.py) · [定向测试](../../../ads/tests/test_curved_planners.py)

[开发放行复核](../../../ads/vector_planner/inD/development.py)读取[搜索隔离回执](vector_planner/search/verification.json)和四个检查点的逐例结果。独立评价使用第 250 步权重，[跨环境排序](../../../hierarchical_world_model/comparison/deepening_pillars.py)另用第 400 和 800 步权重。第 600 步保留[开发判定](vector_planner/repair/development/20260926/600/decision.json)、原始评价和训练回执。重新执行这一候选需要恢复两组权重。

第七轮开发判定可从封存结果复算。重开该轮[独立评价](vector_planner/evaluation/seal.json)还需原来的六份搜索执行表、四份历史隔离输入和 `evaluation/references.npz`。这些文件在本地已缺失。

## 已发布独立评价

第七轮冻结权重后一次封存长尾、常规各 5,000 个独立生成测试实例。种子场景和外生随机流均与前三次终测的 30,000 个生成实例、搜索、开发及两组保持面板零重合。六段固定留出录像的 1,813 窗用于回归。主种子执行 35,439 次，三种子共执行 82,691 次，均采用纯权重推理，软件回退为零。固定录像本轮执行 12,691 次，VectorPlanner 历次累计执行 50,764 次，归档外部策略另有 1,813 次。[独立封存](vector_planner/evaluation/seal.json) · [固定录像清单](vector_planner/cohorts/recorded_panel.json)

| 主种子面板 | 综合违规 Base／保持对照 → 修复组 | 相对 Base 净变化及 95% CI（百分点） | 相对保持对照净变化及 95% CI（百分点） | 碰撞 Base／保持对照 → 修复组 | 越界 Base／保持对照 → 修复组 | 共同安全进度相对 Base／保持对照（m） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 长尾生成 | 2,154／2,138 → 2,085 | −1.38 [−2.21, −0.54] | −1.06 [−1.89, −0.23] | 1,115／1,112 → 1,105 | 1,041／1,028 → 983 | −0.228／−0.213 |
| 常规生成 | 1,506／1,499 → 1,391 | −2.30 [−3.05, −1.54] | −2.16 [−2.89, −1.42] | 417／417 → 414 | 1,090／1,083 → 978 | −0.216／−0.219 |
| 固定录像 | 802／787 → 767 | −1.93 [−4.00, −0.71] | −1.10 [−2.86, −0.32] | 148／147 → 147 | 654／640 → 621 | −0.185／−0.195 |

主种子通过 20/20 项硬判据，`model_accepted: true`。三个种子在三个面板相对双对照的综合违规率均下降，六组比较的 95% 区间在各个种子中均低于零，共同安全进度均达标。固定录像采用整录像聚类区间。按主种子判据复核两个补充种子，`20260927` 通过 20/20，`20260928` 通过 19/20，后者的常规生成碰撞相对 Base 为 417 → 420。[独立接纳判定](vector_planner/evaluation/completion.json) · [逐种子配对](vector_planner/evaluation/paired_by_seed.csv) · [四域独立配对汇总](../dataset_comparison/paired_safety.csv)

固定录像相对 Base 消除 43 例综合违规并新增 8 例，消除 4 例碰撞并新增 3 例。30 号录像的综合违规净减 9 例，碰撞净增 1 例。[按录像配对](vector_planner/evaluation/20260926/per_recording.csv) · [逐场景与邻车分层](vector_planner/evaluation/20260926/paired_strata.csv)

走廊只读复验覆盖 192 个实例及其三组共 576 个窗执行。固定录像的地图上下文审计覆盖 5,439 个窗执行。在真人车身全程位于走廊内的 1,249 窗中，修复组相对 Base 的越界由 213 降至 185 例，碰撞均为 126 例。[走廊复验](vector_planner/evaluation/corridor_audit_summary.csv) · [地图上下文计数](vector_planner/evaluation/offroad_map_context_summary.csv)

本批历史复核范围见[跨域结果索引](../dataset_comparison/README.md#早期实验与停止依据)。

三组独立配对共用主种子的 Base 逐例结果，见本地 `vector_planner/evaluation/20260926/Base.csv`。各随机种子的修复组输出和配对收据保存在各自目录。
