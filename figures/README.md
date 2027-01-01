# 科研图与数值来源

本目录含 **93 张静态图**。其中 21 张分别展示 exiD、rounD 和 inD 的长尾场景证据。另存 5 组历史与论文版 GIF。静态图为 300 dpi PNG，单栏 3.50 英寸（1,050 像素），双栏 7.16 英寸（2,148 像素）。采用 Times New Roman，主要刻度和图例为 9.5 pt，轴标题为 10.5 pt。按对应栏宽插入论文，双栏图缩到单栏会使字号接近减半。

[共享样式](../tools/plot_style.py)使用雾蓝、陶土橙和中性灰。方法对照中深蓝突出 Ours，结果图中颜色与线型、角标或位置共同区分方向，具体含义见图例。论文表格用[源数据](../results/README.md)直接编排。图内仅保留必要标注，遵循[绘图规范](../doc/INVARIANTS.md)。

## 中文初稿 v10 新增引用

以下两张双栏 PNG 与[正文](../manuscript/中文初稿+v10.docx)中的嵌入图逐字节一致。

| 图号与原图 | 取数与核对 |
| --- | --- |
| 图 7 [四域受控干预中的冲突检出与两跳传播](hierarchical_world_model/handover_deepening/controlled_counterfactual_audit.png) | 每域 1,024 例。检出率、精确率和提前时间见[检测器表](../results/hierarchical_world_model/dataset_comparison/handover_deepening/conformal_audit/detectors.csv)，单跳与两跳的同场景差异见[配对表](../results/hierarchical_world_model/dataset_comparison/handover_deepening/conformal_audit/paired.csv)。 |
| 图 14 [关闭外部安全护盾后的四域配对结果](ads/dataset_comparison/closed_loop/four_domain_repair_summary.png) | 以原策略为参照，分开核对[核心层](../results/ads/dataset_comparison/closed_loop/paired_score_statistics.csv)与[跨环境复测](../results/ads/dataset_comparison/closed_loop/cross_world_score_statistics.csv)。highD 斜线柱使用专用制动分支 DP-B，另查[核心层执行分片](../results/ads/highD/diffusion_planner/closed_loop/acceptance/DP-B/)与[跨环境执行分片](../results/ads/highD/diffusion_planner/closed_loop/cross_world/DP-B/)。 |

## 论文选图顺序

全文围绕长尾场景测试展开。用 highD 说明组件，用其他路网检验适用范围。下表的图号对应中文初稿 v7，正文栏列出建议优先使用的图，补充栏保留不同对照或分母。方法总览、实验数据图和历史回放分别引用。

| v7 图号与问题 | 正文优先 | 补充材料与取数边界 |
| --- | --- | --- |
| 图 1、2、10　测什么，怎样测 | [highD 两种冲突](ads/highD/highd_paired_replays.png)引出问题。总览按场景构建、交互仿真、自适应搜索展开，策略修复单列为下游验证 | 原图 2 将搜索与修复画在同一阶段。图 1 和[四域回放](ads/dataset_comparison/closed_loop/topology_paired_replays.png)共用一例 DP，均为历史策略 |
| A · 图 3–5、11　风险从哪里来，能否调节 | [自然长尾](evt/highD/highd_risk_tail.png) → [联合运动](normalizing_flow/highD/highd_joint_motion.png) → [同初态多未来](normalizing_flow/highD/highd_conditional_futures.png) → [合规与交付](ads/highD/highd_screening_quota.png) → [失效暴露](ads/dataset_comparison/risk_quota/risk_exposure.png) | [留出标定](evt/highD/evt_reliability.png)和[邻车分布](normalizing_flow/highD/highd_neighborhood.png)补充可信度。表 III 按各域最大规模，[配额对照](ads/dataset_comparison/risk_quota/avoidable_failure_yield.png)统一每组 600 例。图 5 的速度差正方向改为自车接近前车 |
| B · 图 6、7、12–14　保留哪些条件，哪些车辆应响应 | 原图 6 解释移交机制。[原场景保持](hierarchical_world_model/conformal_handover/highd_factual_preservation.png) → [选择性移交](hierarchical_world_model/conformal_handover/highd_selective_response.png) → [两跳传播](hierarchical_world_model/handover_deepening/round_cascade_response.png) → [版本排序](hierarchical_world_model/handover_deepening/highd_planner_ordering.png) | [刺激强度](hierarchical_world_model/handover_deepening/highd_stimulus_response.png)和[逐车风格响应](hierarchical_world_model/style_takeover/highd_style_response.png)检验行为。表 V、VI 保留四域对照及并列排序。传播消融固定预测器和校准，两跳的 37 例与完整方法的 35 例分开报告 |
| C · 图 15　预算如何分配，能找到什么失效 | [搜索分支](ads/highD/highd_search_lineage.png) → [算子分配](ads/highD/highd_search_allocation.png) → [等预算效率](ads/highD/highd_search_efficiency.png) → [轨迹多样性](ads/highD/highd_search_diversity.png) → [替代行为复验](ads/highD/highd_search_avoidability.png) | 表 VII 保留单轮产量。[跨路网覆盖](ads/dataset_comparison/closed_loop/search_diversity.png)与[三轮同源复核](ads/dataset_comparison/closed_loop/search_repeats.png)分别解释来源集中度与重复性。输入风险范围见[分项统计](#搜索发现的失效有多少落在实录风险范围内) |
| D · 图 8、9、16–18　失效能否用于策略改进 | [短时指导](ads/highD/highd_guidance_replay.png) → [示范筛选](ads/highD/highd_guidance_coverage.png) → [独立评测](ads/dataset_comparison/closed_loop/repair_holdout.png)。表 VIII、IX 并列报告交还通过数和训练后的安全、通行变化 | [仅保持训练对照](ads/dataset_comparison/closed_loop/natural_repair_acceptance_core.png)、[分层变化](ads/dataset_comparison/closed_loop/natural_repair_strata_12cell.png)和[跨环境重合度](ads/dataset_comparison/closed_loop/repair_overlap.png)用于解释差异。表 X 和[原图 18](ads/dataset_comparison/closed_loop/natural_repair_cross_world.png)各环境单独计有效对，重合度只看共同有效场景 |

**同一个案例串联三个问题。** highD CaRL 第 291 号提议在 C1 中演示搜索如何找到碰撞，C5 从起点换用替代动作，D1 在 2.60 s 只修正一次决策。三个视角复用一个实例。该例未进入最终 1,898 条示范，不能用它说明训练后的改善。原图 8 的 exiD 历史回放与 D1 的 highD 交还时刻不同。

## 四域长尾场景图索引

highD 说明方法，另外三域检验相同方法在匝道、环岛与路口中的表现。下表直接链接 300 dpi 原图。

| 实验问题 | highD | exiD | rounD | inD |
| --- | --- | --- | --- | --- |
| 自然风险分布与切点 | [highD](evt/highD/highd_risk_tail.png) | [exiD](evt/exiD/exid_risk_tail.png) | [rounD](evt/rounD/round_risk_tail.png) | [inD](evt/inD/ind_risk_tail.png) |
| 峰值交互与距离 | [highD](evt/highD/highd_tail_interactions.png) | [exiD](evt/exiD/exid_tail_interactions.png) | [rounD](evt/rounD/round_tail_interactions.png) | [inD](evt/inD/ind_tail_interactions.png) |
| 阈值与留出验证 | [highD](evt/highD/evt_reliability.png) | [exiD](evt/exiD/evt_reliability.png) | [rounD](evt/rounD/evt_reliability.png) | [inD](evt/inD/evt_reliability.png) |
| 邻车空间分布 | [highD](normalizing_flow/highD/highd_neighborhood.png) | [exiD](normalizing_flow/exiD/exid_neighborhood.png) | [rounD](normalizing_flow/rounD/round_neighborhood.png) | [inD](normalizing_flow/inD/ind_neighborhood.png) |
| 联合运动分布 | [highD](normalizing_flow/highD/highd_joint_motion.png) | [exiD](normalizing_flow/exiD/exid_joint_motion.png) | [rounD](normalizing_flow/rounD/round_joint_motion.png) | [inD](normalizing_flow/inD/ind_joint_motion.png) |
| 固定初态与三种未来 | [highD](normalizing_flow/highD/highd_conditional_futures.png) | [exiD](normalizing_flow/exiD/exid_conditional_futures.png) | [rounD](normalizing_flow/rounD/round_conditional_futures.png) | [inD](normalizing_flow/inD/ind_conditional_futures.png) |
| 筛查与风险配额 | [highD](ads/highD/highd_screening_quota.png) | [exiD](ads/exiD/exid_screening_quota.png) | [rounD](ads/rounD/round_screening_quota.png) | [inD](ads/inD/ind_screening_quota.png) |

[四域风险分档与违规率](ads/dataset_comparison/risk_quota/risk_exposure.png)与[统一 600 例的配额对照](ads/dataset_comparison/risk_quota/avoidable_failure_yield.png)已覆盖五组 ADS，详见[失效暴露](#长尾风险与自动驾驶失效)。

### 另三域的取数与复算

**自然风险与留出。** [全量事件库](../results/evt/)中，exiD、rounD、inD 分别有 2,005/157,559、1,663/16,861、2,734/79,989 窗严格超过各自拟合阈值。合图按录像划分，左列展示阈值扫描与超额分位数，右列展示拟合、留出生存曲线、各留出录像在 1% 切点的实测比例和五档标定。数值见[四域留出表](../results/evt/dataset_comparison/calibration.csv)。在仓库根目录激活 `tread` 后运行 [`python -m process_dataset.comparison.plot_evt`](../process_dataset/comparison/plot_evt.py) 可重绘。

**实录交互。** [实录绘图脚本](../process_dataset/comparison/plot_curved_interactions.py)只使用可由模型槽位表示的长尾窗口，按保留车辆的整窗得分 `slot_risk` 与全量切点分档。三域按较低、升高、极端风险顺序的窗数分别为 342/1,483/168、1,166/141/14、114/482/154。峰值帧取瞬时风险最大的时刻，橙车为该帧侵入得分最高的邻车。各列取车心距最接近本档中位数的窗口。俯视图使用实录位置和 Lanelet2 地图，三列等比例。直方图用车心距，highD 的跟驰案例使用纵向净间距。rounD 只计实录可见帧，并按原始评分规则将未保留邻车的轨迹贡献设为零。运行 `python -m process_dataset.comparison.plot_curved_interactions` 可复算。

**三组初态。** 三域依次比较自然先验拟合所用的可表示训练与验证窗口、长尾先验拟合所用的全部可表示实录尾窗，以及原始长尾提议中通过初态投影的生成场景。三组样本量在 [exiD](../results/normalizing_flow/exiD/proposal_protocol.json) 为 133,721、1,993、1,902，在 [rounD](../results/normalizing_flow/rounD/flow_comparison.json) 为 13,496、1,321、2,748，在 [inD](../results/normalizing_flow/inD/proposal_protocol.json) 为 10,089、750、1,540。三域自然组的范围小于全量事件库。生成组分别来自 2,048、3,000、2,048 次提议。[重建代码](../normalizing_flow/shared/curved_consistency.py)验证冻结权重，按原种子和批次重建位置，逐条核对投影结果、车数以及自车速度或投影位移。此处尚未执行扩散解码和物理筛查。

空间图以自车为中心，向上为前方。只计首帧在场的车辆。热图分母含视野外邻车，按 0.25 m × 0.5 m 分格，高斯核标准差为 0.75 m × 1.5 m。虚线圈标出半径 20 m，横纵轴分别标尺。下排分母含零邻车场景。联合图上排每个有邻车的场景取最近一辆，下排取所有同时可见的邻车无序对。沿两车连线的接近速度为正时距离缩短。各组分别归一化，ρ 为 Spearman 秩相关。运行 [`python -m normalizing_flow.shared.plot_curved_consistency`](../normalizing_flow/shared/plot_curved_consistency.py) 使用 CUDA 重建并重绘。模型在不同路网中的拟合程度不同，例如 inD 最近邻的接近速度与车心距在实录尾窗中的 ρ 为 0.53，生成组为 0.25。

**固定初态。** 按冻结顺序取首帧至少三车、每档至少三个合规入档样本的首个初态。三域分别取 [015](../results/ads/dataset_comparison/risk_quota/exiD_conditional_knots/015.csv)、[000](../results/ads/dataset_comparison/risk_quota/rounD_conditional_knots/000.csv)、[033](../results/ads/dataset_comparison/risk_quota/inD_conditional_knots/033.csv)。各档取风险排序的中位样本，偶数取下中位，同分保持原抽样顺序。四列为共同初态与三条标称参考在各自瞬时风险峰值处的局部地图，保持原朝向及等比例，视窗随交互位置平移。中排跟踪所有在场邻车与自车的车心距，入场前和离场后不画。重采样后自车与邻车都按各自路线运动。64 个初态各抽 32 次，覆盖至少两档的初态分别为 34、35、22 个，覆盖三档分别为 15、12、11 个。原始[覆盖汇总](../results/ads/dataset_comparison/risk_quota/conditional_knots.csv)包含被筛除和未入档的抽样。

[逐帧重建](../ads/comparison/curved_futures.py)只复放各域选定初态的 32 次抽样，核对初态标识、解码随机数、合规性、物理步数和风险得分。运行 `python -m ads.comparison.curved_futures` 可重建 [exiD](../results/ads/dataset_comparison/risk_quota/exiD_conditional_futures.csv)、[rounD](../results/ads/dataset_comparison/risk_quota/rounD_conditional_futures.csv)、[inD](../results/ads/dataset_comparison/risk_quota/inD_conditional_futures.csv) 的逐帧表。直接重绘用 [`python -m ads.comparison.plot_curved_futures`](../ads/comparison/plot_curved_futures.py)。

**筛查和交付分属两批实验。** 三域图（a–b）使用各自 2,048 次固定初态抽样，全部有筛查前风险，分别通过 868、464、521 次。柱图中各档百分比为档内剔除率。（c–e）使用另行抽样的[正式候选池](../results/ads/dataset_comparison/risk_quota/quota_pool.csv)，每域通过 7,500 例，其中 7,295、7,475、7,408 例在观测支持内。正式池的[批次账本](../results/ads/dataset_comparison/risk_quota/quota_admission.csv)只有拒绝数，无法从中反推被拒样本的风险分布。按[实际名单](../results/ads/dataset_comparison/risk_quota/quota_roster.csv)每种配额交付 600 例，相邻配比在各站点合计替换 100 例。三档配额的平均输入风险在 exiD 为 0.959、1.018、1.073，在 rounD 为 0.820、0.938、1.049，在 inD 为 0.820、0.894、0.967。highD 的独立方法示例沿用每组 1,200 例。四域统一规模比较见[综合违规率](ads/dataset_comparison/risk_quota/avoidable_failure_yield.png)。运行 [`python -m ads.comparison.plot_curved_screening`](../ads/comparison/plot_curved_screening.py) 可重绘。

**其他对照。** [rounD 单阶段与三阶段基线](normalizing_flow/rounD/source_distribution.png)单列。各域训练损失、固定初态的 Frenet 轨迹均方根差、分位数和基线统计仍在 [Flow 原始报告](../results/normalizing_flow/)中。早期风险分档的[可避免失效](../results/ads/dataset_comparison/risk_quota/quota_bands.csv)、[站点标准化分解](../results/ads/dataset_comparison/risk_quota/quota_band_decomposition.csv)和[全谱系](../results/ads/dataset_comparison/risk_quota/quota_full_spectrum.csv)保留各自分母及参照世界。

## highD 的长尾事件与风险分档

**长尾场景从哪里来？** highD 的 60 段录像共提供 [96,055 个六秒窗口](../results/evt/highD/natural_segments.csv)，其中 79,616 个窗口的安全包络侵入得分为零。环图给出全体构成，直方图只画正分窗口，等宽区间左开右闭，底部短线标出各正分窗口的位置。严格超过拟合阈值 $u$ 的 [2,964 个窗口](../results/evt/highD/manifests/evt_tail_all.csv)组成尾部事件库，供后续 Flow 学习场景分布。

[![highD 自然驾驶窗口的得分分布与尾部拟合](evt/highD/highd_risk_tail.png)](evt/highD/highd_risk_tail.png)

**如何分档？** 根据形状参数的稳定性选取拟合阈值 $u\approx0.535$，再对超出阈值的部分拟合[广义帕累托分布](../results/evt/highD/evt_model.json)。图（b）的超越概率以全部窗口为分母。模型的 1% 和 0.1% 切点分别约为 0.782 和 1.100，实测严格超过切点的窗口分别为 975 和 91 个。图中用 Lower risk、Elevated risk、Extreme risk 表示相对较低、升高和极端三个风险档。按未取整切点划分，三档各有 95,080、884、91 个窗口，其中属于尾部事件库的分别有 1,989、884、91 个。最高档截至实测最大值。曲线展示全量拟合，分录像验证见[留出标定](evt/highD/evt_reliability.png)。

**不同档位的实录交互有何差别？** 在 2,349 个尾部窗口中，瞬时风险达峰时与自车交互得分最高的邻车是窗口起点的同车道前车。三列分别保留 1,537、728、84 个窗口，各列标题下给出得分区间。第一列只含较低风险档中超过 $u$ 的窗口。直方图按各列样本量归一化，每箱 1 m。峰值帧的纵向净间距中位数依次为 12.75、10.18、7.94 m。

[![highD 同道前车交互、风险累积与净间距分布](evt/highD/highd_tail_interactions.png)](evt/highD/highd_tail_interactions.png)

各列从[实录轨迹](../natural_dataset/highD/prepared/sequence_cache/)中选取净间距最接近本档中位数的窗口，按厘米计算，并列时取源表中最早的一行。对应窗口依次为 `nat_31_000199_002552`、`nat_33_001154_013953`、`nat_36_002054_024885`。上排按相同物理比例绘制峰值帧的车辆位置、尺寸和车道，标注车速与净间距。中排橙点标出取帧时刻，蓝线将截至该帧的瞬时风险最大值与累计暴露项（浅蓝色带）相加，末帧得到窗口得分。三条曲线均逐帧核对[归档风险序列](../results/evt/highD/natural_risk_traces.npz)。

在仓库根目录激活 `tread` 后运行 `python -m process_dataset.highD.plot_natural_tail`，可用[绘图脚本](../process_dataset/highD/plot_natural_tail.py)重绘这两张图。

**换一批录像，分级还能反映风险的稀有程度吗？** [独立标定](../results/evt/highD/risk_validation/README.md)用 51 段录像的 85,904 个窗口拟合，阈值约为 0.532，超阈 2,668 个。左列将平均超额、形状参数、0.1% 风险水平和 200 次重选结果对齐到同一阈值轴。右列展示尾部拟合、分位数对照、逐录像超阈率和独立留出校准。在其余 9 段录像的 10,151 个窗口中，目标为 1% 和 0.1% 时分别观测到 122 和 9 次超越。

[![highD 阈值诊断、尾部拟合与留出验证](evt/highD/evt_reliability.png)](evt/highD/evt_reliability.png)

## highD 生成场景与实录尾窗的分布对照

两图依次比较[自然总体及其中的实录尾窗](../natural_dataset/highD/prepared/scenario_conditions/dataset.npz)和[长尾 Flow 生成的场景条件](../results/normalizing_flow/highD/samples/generated_samples.npz)。自然总体含 96,055 窗。模型用全部 2,964 个实录尾窗拟合，按[固定种子 20261006](../results/normalizing_flow/highD/reports/evaluation_summary.json)生成 2,964 个样本。两图检验生成合规性检查前的分布拟合。

**换一批录像，模型对实录尾窗的拟合如何？** [按录像分组的五折验证](../results/normalizing_flow/highD/reports/cross_validation.json)中，初态与位置结点的平均负对数似然（NLL，越低越好）分别为 Flow 89.70、对角高斯 88.32、八分量对角高斯混合模型 82.20。Flow 的数值为两个连续项之和，不含离散槽位掩码项。Flow 在此项评测中落后于两种基线。[全量拟合的采样对照](normalizing_flow/highD/method_comparison.png)另行比较生成样本与实录尾窗的分布差异，详见[分项评测](../results/normalizing_flow/highD/reports/evaluation_summary.json)。

**图一　邻车空间分布、数量与初始风险。**（a–c）以自车为原点，向上为前方，向左为横向正方向。每窗记录本车道及左右相邻车道各自最近的前车和后车，最多六辆。三组分别有 263,386、8,459、8,479 个有效邻车位置。密度按各组邻车总数归一化。生成组有 98 个场景的 104 个位置超出实录选车范围，其中前方 51 个、后方 53 个，均计入分母。蓝色和白色等密度线分别对应 0.1 和 0.5 %/m²。

[![highD 三组场景的邻车位置密度、邻车数量、近距离共现与初始风险](normalizing_flow/highD/highd_neighborhood.png)](normalizing_flow/highD/highd_neighborhood.png)

（d–f）各组均按全部场景计数，包含零邻车场景。图（e）给出自车前后指定纵向范围内至少有两辆邻车的场景占比。以虚线所示的前后 20 m 为例，三组依次为 14.5%、37.8%、36.4%。图（f）给出首帧安全包络侵入得分 $s_0$ 的严格超越比例，三组中位数依次为 0、0.337、0.340。实录尾窗仍按六秒整窗得分 $R_{\mathrm{SEI}}$ 选取。

**图二　跟驰状态与邻车相对运动的联合分布。**（a–c）初始存在同道前车的场景中，横轴为自车纵向速度减去前车纵向速度，正值表示接近，与初稿图 5 的速度差方向相反。纵轴为纵向车心距。（d–f）在每条车道内将起点处的前、后邻车配对，横轴为后车初始纵向速度减去前车初始纵向速度，纵轴为后车在 5.96 s 内的纵向位移减去前车同期位移。保持起点配对，三组分别由 27,543、1,030、1,059 个场景提供 58,013、2,024、2,056 对邻车。生成组采用末时刻位置结点。

[![highD 同道跟驰与邻车对的接近速度、车心距和间距变化](normalizing_flow/highD/highd_joint_motion.png)](normalizing_flow/highD/highd_joint_motion.png)

每格为 1 m/s × 5 m，颜色表示组内占比，采用对数色标，白色为空格。上方和右侧显示边缘占比，ρ 为原始变量的 Spearman 秩相关系数。生成与实录尾窗的同道前车距离中位数为 18.8 和 19.1 m，第 95 百分位为 37.7 和 44.5 m。邻车对间距缩减量的第 5 至第 95 百分位在生成样本中为 −25.4 至 35.6 m，在实录尾窗中为 −13.5 至 24.8 m。

**哪些特征更接近实录尾窗？** 以实录尾窗为参照，生成样本与自然总体的邻车位置总变差距离分别为 0.143 和 0.349，同道跟驰状态分别为 0.122 和 0.680。邻车对相对运动的结果相反，生成样本为 0.277，自然总体为 0.133。生成样本复现了近距离跟驰和邻车聚集，前后邻车间距变化的范围偏宽。

**复算。** 在仓库根目录激活 `tread` 后执行 `python -m normalizing_flow.highD.plot_tail_consistency`，可从[统计代码](../normalizing_flow/highD/tail_consistency.py)和[绘图脚本](../normalizing_flow/highD/plot_tail_consistency.py)重建两图及[汇总数据](../results/normalizing_flow/highD/reports/tail_consistency.csv)。空间图在横向 0.05 m、纵向 0.5 m 的网格上使用相同的高斯核，标准差分别为 0.25 m 和 2.5 m，边界反射。总变差距离为未平滑的分箱频率差绝对值之和的一半。位置使用 0.5 m × 5 m 网格并为前后越界位置各设一箱，运动使用图二分箱。初始风险采用两条经验分布函数的最大绝对差。分位数、相关系数和距离均为描述统计量。

## highD 相同初始条件下的未来场景多样性

**同一车群能产生哪些不同的交互？** 固定场景结构、投影后的初始状态、车身尺寸和扩散解码噪声，仅重采样邻车在 2、4、5.96 s 的位置结点。自车沿初始车道匀速行驶，邻车沿生成的标称参考轨迹运动。图中风险分数用于 ADS 执行前的场景分级。

[![highD 同一五车初态的三种未来、风险演化与累计覆盖](normalizing_flow/highD/highd_conditional_futures.png)](normalizing_flow/highD/highd_conditional_futures.png)

（a）标出五辆车的初始纵向速度。（b–d）在同一自车坐标系和物理比例下展示末帧及相对运动轨迹，双向箭头表示同道车辆间的纵向净间距。前方净间距从 7.3 m 分别变为 10.7、5.5 和 4.7 m。极端风险案例中，后方净间距从 16.2 m 收缩至 2.3 m。（e–g）依次对应这三种未来，纵轴为邻车车心相对自车车心的纵向位置，正值表示在前。实线圆点和虚线方点分别标示同道和右侧车道的结点。道路画面中被车身遮挡或过近的标记可在时间曲线上查看。（h）逐帧累计的风险得分最终为 0.725、1.007、1.171，水平虚线为自然驾驶总体的 1% 与 0.1% 超越概率切点。

（i）按[原始采样顺序](../results/ads/dataset_comparison/risk_quota/highD_conditional_knots/)累计，分母始终为全部 64 个初态。每个初态取前 4、8、16、32 次采样时，覆盖至少两档的初态分别为 29、39、45、47 个，覆盖全部三档的分别为 10、18、25、32 个。2,048 次采样中，1,481 次合规且在观测支持内，53 次合规但超过观测上界，514 次未通过筛查。后两类计入采样次数，不增加覆盖档数。最终 6 个初态没有入档样本。详见[覆盖汇总](../results/ads/dataset_comparison/risk_quota/conditional_knots.csv)。

**选例与复算。** 在每档至少有 3 个合规入档样本的五车初态中，取初始车心纵向跨度最小的[初态 023](../results/ads/dataset_comparison/risk_quota/highD_conditional_knots/023.csv)。三档各有 7、14、3 个样本，按风险升序取中位样本，偶数取下中位，同分按原抽样顺序，得到从零编号的第 10、15、11 号样本。用 `python -m ads.comparison.highD.plot_conditional_futures` 运行[绘图脚本](../ads/comparison/highD/plot_conditional_futures.py)，直接读取[逐帧数据](../results/ads/dataset_comparison/risk_quota/highD_conditional_futures.csv)和原始采样记录。重建源表时，在 `tread` 环境运行 `python -m ads.comparison.highD.conditional_futures`。[重放脚本](../ads/comparison/highD/conditional_futures.py)按[冻结设计](../results/ads/dataset_comparison/risk_quota/highD_conditional_knots/design.json)恢复随机输入，核对初态、解码噪声、准入结果和 32 次风险得分后导出案例。

原记录保存逐次风险分数和筛查结果，图中逐帧坐标由现有工程按原种子重建。当前[采样脚本](../ads/comparison/quota_knots.py)的哈希与冻结设计中的源码哈希不同。复放全部 2,048 次采样后，初态与解码噪声标识、准入结果、筛查原因、物理步数、单精度风险得分和两套分档均与归档一致。

## highD 合规筛查与交付风险控制

**合规筛查如何改变生成分布？** 9,524 次长尾提议中有 7,500 次通过生成合规性检查。2,024 次剔除中，1,686 次涉及参考轨迹越界，部分样本同时触发多项检查。筛查使平均输入风险从 0.782 升至 0.794。图中使用 ADS 执行前的恒速自车探针和邻车标称参考轨迹。

[![highD 筛查前后的风险分布、三种配额的实际交付与平均风险增量](ads/highD/highd_screening_quota.png)](ads/highD/highd_screening_quota.png)

（a）每箱宽 0.05，柱高为全部提议数，蓝色与橙色分别表示通过和剔除。首箱含 617 个零分样本。按未取整的自然驾驶 1%、0.1% 超越概率切点和观测最大值分档，较低、升高、极端风险档分别剔除 1,043/4,432、541/2,709、387/1,924。另有 459 次提议超过观测最大值，其中 53 次未通过检查。（b）每个风险阈值处的纵坐标为筛查后与筛查前严格超越比例之差，单位为百分点，分母分别为 7,500 和 9,524。在两个分档切点上，超越比例分别上升 1.35 和 0.89 个百分点。

（c）合规样本中有 259 例落入外推区、147 例超出拟合支持，均未进入配额池。灰线表示观测支持内 7,094 例的分布，另三条曲线来自[实际交付名单](../results/ads/dataset_comparison/risk_quota/quota_roster.csv)。三档按 3∶2∶1、2∶2∶2、1∶2∶3 各交付 1,200 例，极端风险档依次交付 200、400、600 例。（d–e）相邻配比共享 1,000 例，在同一站点内以 200 例极端风险场景替换等量较低风险场景。平均输入风险依次为 0.732、0.867、1.001，增量 0.135 和 0.134 均高于[解析下界](../lean4/TailRisk.lean) $[z(0.1\%)-z(1\%)]/6\approx0.053$。下界适用于平均输入风险。highD 按一个站点层配额，多站点核验使用 exiD 的 7 个站点和 inD 的 5 个站点，同一规模下各站点的交付总数在三种配比间保持不变，详见[逐站库存与交付数](../results/ads/dataset_comparison/risk_quota/quota_cells.csv)。

**筛查前记录与复算。** [冻结批次账本](../results/ads/dataset_comparison/risk_quota/quota_admission.csv)记录了每批提议数、通过数和背景仿真步数，[原始候选池](../results/ads/dataset_comparison/risk_quota/quota_pool.csv)只保存通过样本的风险。按[冻结设计](../results/ads/dataset_comparison/risk_quota/quota_design.json)的主种子 20260926 和两条原始采样流重放 150 批，得到[逐次提议记录](../results/ads/dataset_comparison/risk_quota/highD_screening.csv)。被拒提议的原因和分数来自重放，仅用于分析筛查。各批计数与背景步数一致，7,500 条通过样本的初态、随机输入、风险和分档与原记录逐条一致。核对根和实例标识时沿用[同期工程版本摘要](../results/ads/highD/safety/retention/protocol.json)，生成过程使用当前工程。两条采样流各自从零编号，通过样本可按 `layer` 和 `ordinal` 关联原始候选池。

在仓库根目录激活 `tread` 后，运行 `python -m ads.comparison.highD.plot_screening` 即可从已有记录[重绘](../ads/comparison/highD/plot_screening.py)。重建逐次提议记录时运行 `python -m ads.comparison.highD.screening`，详见[重放及逐站校验代码](../ads/comparison/highD/screening.py)。

## 长尾风险与自动驾驶失效

**极端风险场景更容易暴露哪些违规？** 在 highD 的同一长尾池中，从较低风险档到极端风险档，CaRL 的综合违规率从 1.45%（49/3,389）升至 2.86%（44/1,537），Diffusion Planner 从 2.12%（72/3,389）升至 5.40%（83/1,537）。综合违规按碰撞与越界的并集计，同一场景最多计一次。

[![highD 四档风险下的闭环违规率及跨路网长尾富集](ads/dataset_comparison/risk_quota/risk_exposure.png)](ads/dataset_comparison/risk_quota/risk_exposure.png)

（a–b）[四档发生率](../results/ads/dataset_comparison/risk_quota/integrated_risk_spectrum.csv)来自定向共形反事实移交交通世界。灰底为自然先验生成且风险不超过拟合阈值 $u$ 的低风险基座。其余三档来自长尾先验，按 $u$、自然总体 1% 与 0.1% 超越切点、观测最大值划分，区间左开右闭。各档按观测支持内超阈长尾样本的站点构成加权，highD 只有一个站点层。极端档的综合违规率高于自然基座，两套策略在中间档的变化方向不同。自然基座与极端档的[跨世界对照](../results/ads/dataset_comparison/closed_loop/risk_enrichment_across_worlds.csv)保留了 39,920 条执行中的 142 条背景无效记录。

（c）[表 IV 主检验](../results/ads/dataset_comparison/risk_quota/quota_band_decomposition.csv)采用冻结 16 对经验误差移交基线。每组左柱为长尾较低档，右柱为极端档。较低档包含风险低于或等于 $u$ 的长尾先验样本。两端共 21,049 条执行，含 246 条背景无效记录。所有堆叠柱均按仅碰撞、仅越界、两者同时发生互斥计数，柱高为各档全部执行中的综合违规率。同时发生的 4 例分布在 exiD 极端档、rounD 较低档和 inD 两档，各 1 例。

按未取整的发生率计算，highD 的 CaRL 和 Diffusion Planner 在极端档的综合违规率分别为较低档的 1.98 倍和 2.54 倍。五组中四组通过预设单侧 Fisher 精确检验（$\alpha=0.01$）。inD 碰撞率上升 4.90 个百分点，越界率下降 3.08 个百分点，两项均包含同时发生的案例。综合违规率从 43.28% 升至 45.13%，倍率为 1.04，$p=0.180$。

**提高极端风险场景的交付比例，综合违规率如何变化？** 图中采用四个数据集共同登记的[每组 600 例极值分档配额](../results/ads/dataset_comparison/risk_quota/quota_comparison.csv)与冻结 16 对经验误差移交基线。横轴按较低、升高、极端三个风险档列出交付比例。每向右一步，在各站点内合计将 100 例较低风险场景替换为极端风险场景，升高档始终为 200 例。纵轴为发生碰撞或越界的场景数除以该配额的全部交付数，二者同时发生只计一次。

[![三种配额下的综合违规率及换出与换入场景的碰撞率、越界率](ads/dataset_comparison/risk_quota/avoidable_failure_yield.png)](ads/dataset_comparison/risk_quota/avoidable_failure_yield.png)

（a）highD CaRL 的三种配额依次有 9、9、12 例违规（1.50%、1.50%、2.00%），Diffusion Planner 有 15、16、23 例（2.50%、2.67%、3.83%）。（b）从 3∶2∶1 到 1∶2∶3，exiD 从 28.50% 升至 32.17%，rounD 从 41.00% 升至 53.50%，inD 从 44.83% 升至 50.33%。均衡配额下，rounD 为 285/600（47.50%），inD 为 290/600（48.33%）。两图纵轴量程不同，按各自刻度读取百分比。折线只连接三种实测配比。

（c）[替换场景对照](../results/ads/dataset_comparison/risk_quota/quota_swapped_contrasts.csv)排除首末配额共有的 400 例。每根柱均以 200 例为分母。各组左柱为从 3∶2∶1 配额换出的较低风险场景，右柱为在 1∶2∶3 配额换入的极端风险场景。两侧各站点的场景数相同。十根柱共计 2,000 例次，保留 26 例次背景无效记录。该子集中碰撞和越界没有同时发生，蓝色与橙色两段的高度相加为柱顶的综合违规率。

inD 的换出组与换入组分别有 46 起和 61 起碰撞，碰撞率从 23.00% 升至 30.50%。越界从 32 起增至 50 起，越界率从 16.00% 升至 25.00%。两组综合违规率相差 16.50 个百分点。计入两份名单共有的 400 例后，整批差值为 33/600，即 5.50 个百分点。

主种子为 `20260926`。图中直接采用[原 600 例名单](../results/ads/dataset_comparison/risk_quota/quota_roster.csv)，每套 ADS 的三种配额保持站点构成不变。按组累加共 9,000 例次，其中 88 例次背景无效，均保留在分母中。由于部分场景被复用，三种配比不能视为独立重复。表 III 的最大交付规模仍为 highD、rounD、inD 每组 1,200 例，exiD 每组 600 例。两种规模的结果见[配额对比](../results/ads/dataset_comparison/risk_quota/quota_comparison.csv)。按站点和风险档核对 exiD 的[可用库存与缺额](../results/ads/dataset_comparison/risk_quota/quota_cells.csv)。

**同样的仿真预算能发现多少有效失效？** [原等预算对照](../results/ads/dataset_comparison/risk_quota/quota_comparison.csv)单独报告自由抽样和高风险配额（1∶2∶3）的有效失效数（`equal_failures`）。highD CaRL 为 24 对 30，highD Diffusion Planner 为 34 对 46，exiD 为 181 对 179，rounD 为 448 对 555，inD 为 545 对 565。各组结果对应一次冻结的随机顺序。预算在同一套 ADS 内对齐，含全池筛查、ADS 执行和复验步数。exiD 两组均交付 600 例，预算内分别完成 599 和 560 次 ADS 执行。

[highD 累计发现记录](../results/ads/dataset_comparison/risk_quota/highD_failure_discoveries.csv)从全池筛查完成的第 1,167,266 步开始。背景有效且未截尾的场景发生碰撞或越界时，在本次 ADS 执行结束时计入一次有效失效。`total_steps` 为发现时刻，`verified_at_step` 仅记录在预算内复验成功的时刻。五组的步数上限依次为 1,351,047、1,353,509、4,218,157、5,511,741、4,898,138。表 III 末列另计复验成功的可避免失效（`equal_qualified`），对应五组计数依次为 23 对 27、32 对 43、51 对 45、287 对 333、283 对 283。

在仓库根目录激活 `tread`，运行 `python -m ads.comparison.plot_risk_exposure` 从 CSV [重绘两图](../ads/comparison/plot_risk_exposure.py)。保有封存的闭环执行分片和逐例配额记录时，可运行 `python -m ads.comparison.risk_exposure` [复算分档统计和失效发现时刻](../ads/comparison/risk_exposure.py)。

## 微观交通仿真图索引

正文用下列六张图解释场景保持、交互响应与测试结论。补充图给出四域比较和部件消融，首轮移交与接管实验单独标明。

| 问题 | 正文图 | 补充证据 |
| --- | --- | --- |
| B1 自车沿实录行驶时，原场景保留了多少？ | [同窗轨迹和总体误差](hierarchical_world_model/conformal_handover/highd_factual_preservation.png) | [首轮四域误差源表](../results/hierarchical_world_model/dataset_comparison/conformal_handover/factual_accuracy.csv)保留各方法的终点误差 |
| B2 自车动作改变后，哪些车响应？ | [同一初态的四种动作](hierarchical_world_model/conformal_handover/highd_selective_response.png) | [首轮预测时长敏感性](hierarchical_world_model/conformal_handover/horizon_sensitivity_4domain.png)与[两套 ADS 的一跳移交位置](ads/highD/highd_handover_paths.png) |
| B3 响应随干预强度如何变化？ | [移交、减速与碰撞](hierarchical_world_model/handover_deepening/highd_stimulus_response.png) | [四域直接移交与二跳传播](hierarchical_world_model/handover_deepening/pillar3_stimulus_monotonicity.png) |
| B4 扰动传播到第二辆车后有何影响？ | [环岛接触案例与三域配对结果](hierarchical_world_model/handover_deepening/round_cascade_response.png) | [预测余量、邻道预警、背景互撞和无效场景](hierarchical_world_model/handover_deepening/coverage_and_cascade.png)区分传播范围消融与完整方法 |
| B5 驾驶历史能否改善接管后的行为？ | [逐车实录与模拟对照](hierarchical_world_model/style_takeover/highd_style_response.png) | 首轮的[后验标准差](hierarchical_world_model/style_takeover/observability_contraction_4domain.png)和[接管连续性](hierarchical_world_model/style_takeover/benchmark_b_seams_4domain.png)，以及[外部控制器对照](hierarchical_world_model/handover_deepening/external_npc_comparison.png)和[五项行为分布差异](hierarchical_world_model/handover_deepening/pillar1_realism_matrix.png) |
| B6 背景交通会改变版本排序吗？ | [违规数与排序反转](hierarchical_world_model/handover_deepening/highd_planner_ordering.png) | [四域排序源表](../results/hierarchical_world_model/dataset_comparison/handover_deepening/four_pillars/pillar4_ranking_consistency.csv)保留碰撞与综合违规两种排序 |

## highD 无干预场景保持

[![实录、两种背景交通对照与本文方法的同窗比较](hierarchical_world_model/conformal_handover/highd_factual_preservation.png)](hierarchical_world_model/conformal_handover/highd_factual_preservation.png)

**自车沿实录动作行驶时，邻车能否保留原来的交互条件？** （a–f）在同一五车场景中比较实录、全程参考轨迹跟踪、全程自主背景交通和本文方法。道路按自车纵向位置对齐，虚线框给出相对自车的实录车位。四行均截取实录瞬时风险达峰的 4.84 s。箭头标出同道前后净距。每行左侧分别给出整窗风险得分和本组瞬时风险峰值时刻。实录前车净距为 7.03 m，参考跟踪和本文方法均为 7.32 m，全程自主为 15.60 m。本文方法与实录的瞬时风险峰值相差 1.12 s。

**补充回放的选例与来源。** 在 330 个实录超阈窗中，79 个初态有四辆背景车，78 个满足全程在场且同道前后都有车。按实录中五辆车全窗最大纵向跨度最小的规则选取 `nat_11_000497_004059`，以便按比例同时展示全部车辆。原始 Test 参考轨迹[缓存缺失](../hierarchical_world_model/README.md)，本例用冻结的 highD 残差 Diffusion 在实测位置结点和零初始噪声下重新解码。三组物理仿真共用实录自车动作、初态、邻车参考和随机源（种子 20260926），均由 HighwayEnv 以 25 Hz 推进 149 步。[逐帧数据](../results/hierarchical_world_model/highD/handover_deepening/integrated/factual_replay.csv)只用于（a–f）。（e）逐帧计算四辆背景车相对实录位置的平均欧氏误差，放大窗单位为厘米。（f）实心标记表示各曲线的峰值。本文方法与参考跟踪在此例中逐帧重合。

**表 V 的原始统计。** （g–h）将[原对照记录](../results/hierarchical_world_model/highD/conformal_handover/factual_windows.csv.gz)和[本文方法记录](../results/hierarchical_world_model/highD/handover_deepening/integrated/factual.csv.gz)按窗口编号一一配对，核对录像、车辆数与有效观测数。每窗对初始帧后的有效背景车位置误差求均值，再对 9 段录像的 9,841 窗等权统计。参考跟踪、全程自主和本文方法的平均 ADE 依次为 0.043039、1.761805、0.043090 m。累计分布横轴采用对数尺度。9,836 窗的本文方法与参考跟踪 ADE 在归档精度下一致，另外 5 窗共发生 6 次移交，图（h）按录像和自车编号列出全部 5 窗。按[实录风险](../results/evt/highD/natural_segments.csv)严格超过[拟合阈值](../results/evt/highD/evt_model.json)分层，330 个长尾窗中未发生移交，两者平均 ADE 均为 0.046480 m，全程自主为 1.729152 m。

在仓库根目录激活 `tread`，运行 `python -m hierarchical_world_model.comparison.plot_factual_preservation` 从已存数据[重绘](../hierarchical_world_model/comparison/plot_factual_preservation.py)。如需重新执行该例，先运行 `python -m hierarchical_world_model.comparison.factual_preservation`，见[配对与计量](../hierarchical_world_model/comparison/factual_preservation.py)和[物理回放](../hierarchical_world_model/comparison/interaction_evidence.py)。

## highD 同一初态下的选择性移交

[![同一五车场景下的四种自车动作与移交时刻](hierarchical_world_model/conformal_handover/highd_selective_response.png)](hierarchical_world_model/conformal_handover/highd_selective_response.png)

**自车改变动作后，哪些车辆开始自主响应？** （a–e）采用 highD 实录窗 `nat_11_000480_003920`，原车道和右车道各有一对前后车。该窗实录风险为 0.369，低于拟合阈值。为观察新增响应，四次补充回放共用同一初态、零噪声解码的参考轨迹和驾驶随机源。HighwayEnv 前 1 s 的车辆状态逐帧一致。此后分别保持实录指令、追加 1.6 s 的 −6 m/s² 制动、用 2 s 向右切入 3.8 m、追加 2 s 的 +4 m/s² 加速，命令经过原控制器限幅。横轴从干预起算。道路画面按正常行驶分支的自车位置对齐，下方轨迹给出各分支邻车相对本车的纵向车心偏移，正值代表在前。线型按初始车道区分。

正常行驶未触发移交。制动后 0.24 s，原车道后车因预测冲突移交。切入后 1.00 s，原车道后车因前方通行空间释放移交。加速后，前车和后车分别在 0.28 s 和 0.48 s 因预测冲突和跟驰交互移交，2.96 s 自车与前车首次接触。四列统一画到该时刻。橙圈标记控制权切换，车辆的实际变速另由轨迹和[逐帧记录](../results/hierarchical_world_model/highD/handover_deepening/integrated/selective_response.csv)核查。两辆右车道车辆在四次回放中均保持参考跟踪。

**无关车辆的对照。** （f）[邻道车辆对](../results/hierarchical_world_model/dataset_comparison/handover_deepening/integrated/coverage.csv)用单分支定向余量判断是否预警，highD 为 0/4,608。该比例只衡量余量预警。（g）[空间负对照](../results/hierarchical_world_model/dataset_comparison/handover_deepening/integrated/spatial_factual.csv)统计中性分支未移交、扰动分支新增目标车移交的窗口占比。exiD、rounD、inD 的直接移交分别为 2/804、1/1,130、0/218，另有 9、38、2 次两跳传播。highD 缺少这组独立空间对照。两跳传播单列，不能直接判作误触发。

运行 [`python -m hierarchical_world_model.comparison.plot_selective_response`](../hierarchical_world_model/comparison/plot_selective_response.py) 重绘。运行 [`python -m hierarchical_world_model.comparison.selective_response`](../hierarchical_world_model/comparison/selective_response.py) 从[物理回放](../hierarchical_world_model/comparison/interaction_evidence.py)重建案例数据。表 V 的原始统计保持不变。

## highD 自车动作强度与背景响应

[![制动和横向切入的五档响应及四域碰撞对照](hierarchical_world_model/handover_deepening/highd_stimulus_response.png)](hierarchical_world_model/handover_deepening/highd_stimulus_response.png)

**每档重复使用同一批 64 个长尾场景。** [阶梯刺激实验](../hierarchical_world_model/comparison/deepening_pillars.py)在第 40 帧（1.60 s）开始发送持续 1.20 s 的指令。左列为制动指令的绝对值，右列为横向指令幅度，实际位移受动力学和限幅影响。零档保留场景原有冲突，不能充当无冲突负对照。

（a–b）统计全程至少一次直接移交的场景比例。highD 从弱到强五档制动分别有 8、7、7、8、13 例，局部图放大前四档的计数。横向指令由 0 增至 1.6 m 时，直接移交由 8 例增至 27 例。（c–d）每个场景从干预起取已移交背景车的最大减速度，无有效减速计零，再对 64 例取平均。横向五档的均值从 1.00 增至 1.59 m/s²，混合了移交频率和已移交车辆的制动强度。（e–f）沿用 highD 的近似净距，取干预起各帧各邻车与自车的车心欧氏距离减去 4.5 m 的最小值，然后按场景平均。缺少有效后续帧时沿用原实验的 30 m 回填。右侧放大窗保留米制单位。

（g）比较自车与未移交背景车碰撞的场景占比。highD 按接触当步的移交状态判定，非直道三域按回放结束时碰撞对象的移交记录判定。该代理量无法判定响应延迟或事故责任。highD 的本文方法和类 LitSim 对照在两组各档均为 0/64，rounD 的本文方法在最大制动和最大横向指令下分别为 21/64、26/64。

运行 [`python -m hierarchical_world_model.comparison.plot_stimulus_response`](../hierarchical_world_model/comparison/plot_stimulus_response.py) 按域核对[汇总数据](../results/hierarchical_world_model/dataset_comparison/handover_deepening/four_pillars/pillar3_stepped_monotonicity.csv)并重绘。[四域移交率分图](hierarchical_world_model/handover_deepening/pillar3_stimulus_monotonicity.png)另列各域的单跳与两跳对照。

## rounD 的多车响应传播

[![相同传播起点下的环岛车辆接触、制动和背景互撞](hierarchical_world_model/handover_deepening/round_cascade_response.png)](hierarchical_world_model/handover_deepening/round_cascade_response.png)

**第二辆背景车何时需要响应？** 从 rounD 单跳发生背景互撞、两跳消除互撞的 7 个配对场景中取一个案例，实例编号见[逐帧表](../results/hierarchical_world_model/rounD/handover_deepening/cascade/propagation_replay.csv)。同一冻结 Flow-Planner 下，自车在 0.60 s 触发第一辆车移交。允许级联时，第一辆车又在 1.60 s 触发第二辆车移交。三组在第二次移交前含该时刻的车辆状态逐帧一致。（a–c）以单跳首次互撞时刻 4.56 s 截取同一片区域，细框显示带航向的车身矩形，按矩形间最短距离计算净距。单跳刚接触，两跳和无界均相距 1.75 m，全程最小净距为 1.37 m。

（d–f）按相邻物理帧的速度差计算第二辆车的减速度，正加速记为零。单跳曲线截至首次接触，另两组逐帧重合。1.60–4.56 s 的第二辆车峰值减速度为单跳 3.13 m/s²、两跳和无界 1.69 m/s²。

（g–h）[传播范围消融](../results/hierarchical_world_model/dataset_comparison/handover_deepening/upgrades/cascade_summary.csv)中 exiD、rounD、inD 各 1,024 个场景按实例编号配对，单跳、两跳和无界的背景互撞场景数分别为 69、37、35。单跳到两跳，三域各消除 12、7、15 例，inD 同时新增 2 例。两跳到无界，inD 再消除 2 例。highD 两套规划器的三种设置均无背景互撞，单列于源表。对应消融固定原预测与校准设置，不能把两跳消融结果与其余部件也更新的最终方法混用。

运行 [`python -m hierarchical_world_model.comparison.plot_cascade_response`](../hierarchical_world_model/comparison/plot_cascade_response.py) 重绘。运行 [`python -m hierarchical_world_model.comparison.cascade_response`](../hierarchical_world_model/comparison/cascade_response.py) 物理复放并核对[逐例记录](../results/hierarchical_world_model/rounD/handover_deepening/cascade/rounD_scenarios.csv.gz)和[移交事件](../results/hierarchical_world_model/rounD/handover_deepening/cascade/rounD_events.csv.gz)。

## highD 驾驶历史与个体响应

[![移交后速度和跟车时距与实录的逐车匹配、轨迹误差和风格推断](hierarchical_world_model/style_takeover/highd_style_response.png)](hierarchical_world_model/style_takeover/highd_style_response.png)

**对照和样本。** 使用[强制移交名单](../results/hierarchical_world_model/highD/style_takeover/forced_switch_roster_test.csv)全部 500 个窗口，在第 50 帧移交同一辆车，比较其后 99 个物理步。Fixed IDM 是补充对照，用零潜变量将 5 个 IDM 参数统一固定在训练群体对数均值的指数，经原上下限裁剪。Population draw 是[表 V 的原规则基座](../results/hierarchical_world_model/highD/handover_deepening/seam_smooth/benchmark_a_windows.csv)，每车从群体分布抽取参数。Ours 使用历史风格推断和完整接管控制。三组共用初态、移交对象、时刻和机动随机源。比较反映接管方案的总体差异，不能分离编码器和控制过渡各自的作用。

**如何看联合分布？** （a–c）两轴分别将移交后的实录和模拟平均车速减去同一个移交时刻的实录车速，突出车速变化。该处理保持配对误差不变。越靠近虚线表示同一辆车的模拟值越接近实录。每格为窗口数，采用对数色标。灰色为实录边缘分布，蓝色为模拟边缘分布。三组平均车速绝对误差依次为 0.546、0.612、0.461 m/s。（d–f）比较实录及三种模型都有可计算时距的 423 窗。每窗单独按原规则在有效帧计算前车净距与车速之比，再对该窗求均值。三组平均绝对误差为 0.050、0.055、0.046 s。

**改善与限制。** （g）500 窗平均位移误差依次为 1.001、1.081、0.872 m。与固定参数及群体抽样相比，本文方法分别在 343、345 窗取得较小误差。（h）实录中 78 窗的目标车横向位移绝对值超过 2.5 m，三个模型均为零，无法据此支持换道间隙选择能力。按原标注中 0.4 s 内速度下降超过 1.2 m/s 的条件，实录无对应制动，三种模型各有 5、7、4 窗，无法做实录制动时刻对齐。（i）按社会交互观测权重为零、介于零和一、等于一分组，柱高为第六个风格潜变量后验均值相对群体先验的平均绝对偏移。无交互证据的 45 窗均值、标准差都回到先验。

[配对回放数据](../results/hierarchical_world_model/highD/handover_deepening/seam_smooth/style_response.npz)为本地缓存，随项目规则排除在 Git 跟踪之外。有缓存时运行 [`python -m hierarchical_world_model.comparison.plot_style_response`](../hierarchical_world_model/comparison/plot_style_response.py) 重绘。缺少缓存时先运行 [`python -m hierarchical_world_model.comparison.style_response`](../hierarchical_world_model/comparison/style_response.py) 重建数据并逐窗核对原两组指标。

## highD 背景交通与规划器排序

[![五个 Diffusion Planner 版本在四种背景交通下的违规数、两两排序反转和并列](hierarchical_world_model/handover_deepening/highd_planner_ordering.png)](hierarchical_world_model/handover_deepening/highd_planner_ordering.png)

**如何读图。** （a）每个 Diffusion Planner 版本在四种背景交通下运行同一批 256 个 highD 场景。综合违规按自车碰撞或越界计，每场景至多计一次。该组无自车越界，违规场景数等于碰撞场景数。沿用[原始记录](../results/hierarchical_world_model/highD/handover_deepening/four_pillars/diffusion_planner_pillar4.csv)的完整分母，全程自主背景交通下标记为背景无效的 5 次运行也在统计中。

（b–d）将五个版本两两配对，按（a）中左侧版本减右侧版本计算违规场景数差。横轴为参考轨迹跟踪下的差值，纵轴为各子图对应环境下的差值。异号表示排序反转，同号表示顺序保持，任一差值为零表示并列。每幅图展示同一组 10 对版本，Kendall τ-b 按五个版本的违规数计算并校正并列。10 对比较共享版本和场景。

**排序变化。** 以参考跟踪为比较基准，全程自主背景交通、类 LitSim 和本文方法分别有 7、2、5 对反转，另有 1、0、1 对并列。圆环标出的 Base 与 recent 在参考跟踪下分别有 85、27 起违规，全程自主背景交通下为 3、12 起，类 LitSim 下为 45、12 起，本文方法下各 10 起。结果说明背景交通会改变测试排序，判定哪种排序更接近真实道路需要独立的道路证据。

运行 [`python -m hierarchical_world_model.comparison.plot_planner_ordering`](../hierarchical_world_model/comparison/plot_planner_ordering.py) 重绘。脚本核对[四域计数](../results/hierarchical_world_model/dataset_comparison/handover_deepening/four_pillars/pillar4_planner_outcomes.csv)和[排序一致性](../results/hierarchical_world_model/dataset_comparison/handover_deepening/four_pillars/pillar4_ranking_consistency.csv)，图中聚焦 highD。

## 自适应失效搜索

### C1　从安全种子到首次碰撞

[![highD CaRL 的搜索分支、闭环轨迹和执行前风险分布](ads/highD/highd_search_lineage.png)](ads/highD/highd_search_lineage.png)

[首轮日志](../results/ads/highD/carl/closed_loop/supply/discovery/0/attempts.csv.gz)中，按提议编号取第一个满足以下条件的碰撞案例。它是所属种子首次失效，沿父场景回溯至少经过一次扰动，且每个前序场景均安全通过。种子 25 的前 14 次提议中，12 次安全通过，1 次因背景车标称轨迹重叠被拒，1 次碰撞。箭头表示直接父子关系，编号沿用全轮日志，从 0 开始。

- **读图。** 主路径 25 → 148 → 164 → 291 依次经过车辆尺寸变化、初态扰动与联合扰动。节点给出在线搜索得分，达到 1 表示通过可避免性复验。道路下方的执行前风险由自车恒速探测轨迹和邻车标称轨迹计算。最后一次该值由 1.158 降至 1.050，CaRL 驶入右车道并在 5.36 s 碰撞。此次扰动同时改变了多个条件，不能把碰撞单独归因于其中一项。
- **轨迹。** 两排道路分别在 0 s 和 5.36 s 取帧，各排内等比例。近景短线保留视野内最近 0.8 s 的轨迹。末列左车在自车前方 44.4 m，位于近景外。橙车按初始右前方槽位跟踪，车距按实际朝向和尺寸计算两车矩形轮廓间的最短距离。碰撞判定取自原仿真器。
- **总体。** 每 150,000 个物理步为一段，按自车执行结束时刻归段，预算包含筛查和复验。1,169 次提议中，94 次筛查未通过，1 次因预算截尾，1,074 次完成执行。柱高按段内完成数归一化，保留重复行为。402 次违规包括 196 次碰撞和 206 次越界，行为去重后为 335 例。
- **复现。** [回放脚本](../ads/comparison/highD/search_lineage.py)从冻结断点取出四个场景，用原权重、随机源和交通环境重建[逐帧轨迹](../results/ads/highD/evaluation/search_lineage.csv)。直接运行 [`python -m ads.comparison.highD.plot_search_lineage`](../ads/comparison/highD/plot_search_lineage.py) 可重绘。构图参考 [KING 图 1](https://arxiv.org/pdf/2204.13683#page=2) 和 [STRIVE 图 1](https://arxiv.org/pdf/2112.05077#page=1)，数据全部来自本项目。

### C2　自适应搜索如何分配仿真预算

[![highD 局部扰动的选择概率、实际开销和可避免失效收益](ads/highD/highd_search_allocation.png)](ads/highD/highd_search_allocation.png)

[CaRL](../results/ads/highD/carl/closed_loop/supply/discovery/0/attempts.csv.gz) 和 [Diffusion Planner（DP）](../results/ads/highD/diffusion_planner/closed_loop/supply/discovery/0/attempts.csv.gz) 的首轮自适应搜索各消耗 450,000 个物理步，包含背景筛查、被测策略执行和替代行为复验。

- **（a）（b）局部搜索全程。** 每列覆盖 10,000 步，颜色表示该段各次局部扰动抽样前的平均选择概率。每次取当时所处搜索阶段的概率，灰色表示该段没有局部抽样。八个单项算子的初始概率各为 10%，联合扰动固定为 20%。右侧三列依次为实际消耗的千步数、失效次数、每万步首次发现的可避免失效数。两轮中每次有效失效均通过复验。深蓝按全轮行为签名首现计数，浅蓝为重复。
- **预算核对。** 888 次 CaRL 局部扰动消耗 382,776 步，397 次失效中新增 330 例。898 次 DP 局部扰动消耗 382,240 步，655 次失效均为新增。两者的初始种子与后续独立采样分别占用 67,224 和 67,760 步，各新增 5 例。这些开销计入横轴，不归入局部算子。
- **（c）已知失效附近的驾驶风格扰动。** 仅取父场景和搜索阈值均已达满分的提议。CaRL 的 18 次扰动全部复现父场景的行为签名，DP 的 90 次均得到新签名。两者的选择概率从 10% 分别变为末批的 2.37% 和 11.03%，这部分累计花费 11,043 和 43,709 步。全程两阶段合计，驾驶风格扰动在 CaRL 上触发 23 次重复失效，在 DP 上发现 93 例新失效。子场景的策略随机流随实例改变，数据描述分配器收到的反馈，无法单独识别驾驶风格的因果效应。
- **反馈时序。** 分配器每完成 8 次局部扰动更新一次。首行按该阶段、该算子最近 32 次历史提议计算平滑收益，即 10,000 ×（1 + 新增例数）/（149 + 计费步数），更新权重时每次至少计 1 步。先验使零新增的平滑值仍大于零。第二行将八个单项算子的收益归一化，混入 15% 均匀探索后分配 80% 的选择概率。前两行在每批首次进入该阶段时取值，第三行在每次驾驶风格扰动完成时累计实际开销。
- **复现。** [分配器回放](../ads/comparison/highD/search_allocation.py)读取冻结日志与断点，核对父场景、阶段、算子、随机状态和最终分配状态，生成[逐次选择概率](../results/ads/highD/evaluation/search_allocation.csv)。运行 [`python -m ads.comparison.highD.plot_search_allocation`](../ads/comparison/highD/plot_search_allocation.py) 可从概率表与两份首轮日志直接重绘。

### C3　相同预算下的失效发现效率

[![highD 上四种方法的累计可避免失效、两种采样基线放大图和失效构成](ads/highD/highd_search_efficiency.png)](ads/highD/highd_search_efficiency.png)

在 highD 首轮搜索中，每套策略、每种方法均使用 450,000 个 25 Hz 物理步，计入背景筛查、策略执行和替代行为复验。四种方法依次为自然先验首帧最小车框净距筛选、长尾先验独立采样、交叉熵搜索（CEM）和本文方法。两套策略分别比较，使用相同的交通环境和各自冻结的策略权重。

- **左侧看发现速度。** 每个行为签名只计一次，在替代行为完成安全复验时增加计数。插图沿用完整预算轴，单独放大自然净距筛选和长尾独立采样。CaRL 上四种方法分别发现 10、24、263、335 例可避免失效，Diffusion Planner 上分别为 25、40、713、660 例。
- **右侧看重复行为。** 柱顶是全部有效失效次数，彩色段是行为去重后的例数，灰段是重复次数。CaRL 上，CEM 的 412 次失效中有 148 次重复，本文方法的 402 次中有 67 次重复，去重后分别为 264 和 335 例。Diffusion Planner 上两种搜索均无重复，CEM 发现的有效失效更多。
- **复验的两种结局。** † 表示该组有 1 例用尽候选动作仍未找到安全替代。‡ 表示有 1 例在复验期间耗尽预算。两套策略的 CEM 各有 1 例属于后者，计入有效失效，未计入可避免失效。
- **复现。** [统计脚本](../ads/comparison/highD/search_efficiency.py)核对八组原始协议、隔离回执、执行事件和[首轮汇总表](../results/ads/dataset_comparison/closed_loop/discovery_alignment_run0_summary.csv)，输出[失效与复验时刻](../results/ads/highD/evaluation/search_efficiency.csv)。运行 [`python -m ads.comparison.highD.plot_search_efficiency`](../ads/comparison/highD/plot_search_efficiency.py) 可重绘。左右构图参考 [Yang 等图 6–7](https://chentaolue.github.io/pub-papers/emse26.pdf#page=26)。

#### 搜索发现的失效有多少落在实录风险范围内

沿用表 VII 首轮各 450,000 个物理步和原始行为去重顺序。按每个行为签名首次出现时的输入风险，区分不超过本域实录最大值、超过实录最大值但仍在拟合范围内、达到或超过拟合上界三类。只拆分已发现的失效，保留整轮开销。此处的实录范围只指风险得分，各场景的联合运动分布仍需另行检验。

| highD 策略与搜索方法 | 全部去重有效失效 | 实录范围内 | 外推区 | 超出拟合支持 | 实录范围内通过替代复验 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CaRL · CEM | 264 | 222 | 29 | 13 | 221 |
| CaRL · 本文方法 | 335 | 242 | 14 | 79 | 242 |
| DP · CEM | 714 | 645 | 48 | 21 | 644 |
| DP · 本文方法 | 660 | 544 | 116 | 0 | 544 |

CaRL 上，本文方法比 CEM 多发现 71 例，其中实录范围内多 20 例，范围外净多 51 例。DP 上，本文方法总计少 54 例，实录范围内少 101 例。此分解保留原搜索过程，无法预测从起点起限制搜索范围后的结果。

[20 组源表](../results/ads/dataset_comparison/closed_loop/search_avoidability.csv)的 `F` 和 `Q` 分别为去重有效失效和通过替代复验的失效，后缀 `observed`、`extrapolated` 和 `beyond_fit` 对应上述三类。[复算程序](../ads/comparison/highD/search_avoidability.py)按[各域原始边界](../ads/comparison/quota_scale.py)重算标签，并与日志逐条核对。独立评测时限制风险范围的结果另见[表 X 源表](../results/ads/dataset_comparison/closed_loop/observed_support_sensitivity.csv)。

### C4　失效场景的交互行为与来源多样性

[![highD 三次碰撞与两条代表轨迹、四种方法的自车路径和邻车分布](ads/highD/highd_search_diversity.png)](ads/highD/highd_search_diversity.png)

**highD 主图**沿用 C3 的四种方法和冻结策略，每组 450,000 个物理步。按表 VII 纳入各组首次出现的行为去重有效失效，包括未找到安全替代和复验截尾的案例。八组共 2,075 例。自然先验按首帧净距筛选，长尾先验独立采样。CEM 为交叉熵搜索。

- **（a）三次碰撞为何只增加两条代表轨迹。** 以 C1 第 291 次提议为起点，在同一种子、中风险档和单跳社会博弈类别内，依次取首条轨迹、首条未增加代表的轨迹和下一条新增代表。第 291、309 次均在 5.36 s 与右车道车辆碰撞，两条轨迹的距离小于 0.001 m。第 362 次在 3.16 s 与中间车道的前车碰撞，计入第二条代表。上排是初态，下排在自车附近等比例放大，圆圈标示接触点，车迹圆点间隔 0.2 s。画面外车辆仍参与距离计算。
- **（b）自车轨迹。** 标题给出 1 m 阈值下的代表轨迹数和该组的行为去重有效失效数。按仿真记录叠加自车路径，同一策略各列共用坐标范围。向上为前进方向，虚线为车道线，横向放大以便看清换道。深蓝为保留的代表，橙点为其轨迹末端，浅蓝为同组内与已有代表相近的轨迹。碰撞案例的路径截至接触前一帧。相同的自车路径可能对应不同的邻车运动。
- **（c）邻车相对运动。** 以自车为原点，向上为前方，横向正值向左。每例使用归档的 31 个等进度采样点。各例等权，例内按邻车和采样点均分权重。蓝、白等密度线对应 0.1 和 0.5 %/m²。高斯核的横、纵向标准差为 0.25 和 2.5 m。视野外权重仍计入分母。图中列顺序下，CaRL 的视野内权重为 100%、98.33%、99.87%、99.63%，Diffusion Planner 为 100%、97.68%、92.64%、91.95%。
- **交互类型数。** 标题中的 types 统计实际出现过的风险与交互组合数。三个风险档与无移交、单跳运动学冲突、单跳社会博弈和两跳级联共形成 12 种组合。扩展高档包含超出观测范围的样本。各组合的失效数、外推与超出拟合支持的计数保留在[分层源表](../results/ads/dataset_comparison/closed_loop/search_diversity.csv)。

[![环岛自车轨迹与四个数据集的失效模式、种子来源和代表轨迹数](ads/dataset_comparison/closed_loop/search_diversity.png)](ads/dataset_comparison/closed_loop/search_diversity.png)

**跨路网配图**比较[首轮 20 组结果](../results/ads/dataset_comparison/closed_loop/discovery_alignment_run0_summary.csv)，共 5,022 例行为去重有效失效。highD、inD 上采用公共随机源。标 ‡ 的 exiD 和 rounD 上，本文方法与基线使用不同随机流。三轮公共随机源结果见[独立汇总](../results/ads/dataset_comparison/closed_loop/discovery_exid_round_3round_summary.csv)。

- **（a）环岛轨迹。** 按 rounD 同一张道路地图、相同视野和比例尺叠加各方法在失效前的自车路径，取归档距离计算所用的前缀。本文方法在 349 例失效中保留 201 条代表轨迹，CEM 在 383 例中保留 171 条。轨迹可在路面上重合，代表数由完整交互和分层规则决定。
- **（b）失效类型。** 只碰撞、只越界和两者同时发生互斥。† 表示组内恰有 1 例同时发生。
- **（c）（d）种子来源。** 分别统计至少产生一次有效失效的种子数，以及贡献最多的单一种子占该组失效的比例。相较 CEM，本文方法在 exiD、rounD、inD 上的最大单种子占比更低，在 highD 两套策略上更高。
- **（e）代表轨迹数。** 同一种子、同一风险与交互组合内，按归档顺序保留与已有代表的距离均大于阈值的轨迹，再汇总各组的代表数。距离取自车位移均方根差、指派匹配后的邻车相对位置均方根差、时长差折合距离三者的最大值。不同种子的轨迹分别计数，每个种子只贡献一例时，代表数等于失效数。四个阈值均保留在首轮汇总表。按 0.5、1、2、4 m 顺序，highD CaRL 上本文方法依次保留 120、95、66、45 条，CEM 保留 116、89、71、54 条。

**匝道与交叉口的分站点配图**沿用环岛的四列方法顺序。标题下方为各方法在全部站点保留的代表轨迹数与行为去重有效失效数。每幅小图上方按相同口径给出本站点的计数。每种方法全域合计 450,000 步。站点分配由实际搜索决定，各站点预算和场景数量没有单独对齐。轨迹按整轮归档次序以 1 m 阈值筛选代表，再按路网拆分。浅蓝为相似路径，深蓝为代表路径，橙点标出代表轨迹末端。碰撞案例截至首次接触前，越界且未碰撞的案例保留至末帧。13 例在接触前只有一个位置，仅画橙点。详见[分站点源表](../results/ads/dataset_comparison/closed_loop/search_diversity_sites.csv)。

[![exiD 七个站点的失效前轨迹与代表计数](ads/exiD/exid_search_diversity.png)](ads/exiD/exid_search_diversity.png)

**exiD CaRL** 共 833 例。七个站点各按道路最小外接矩形的长边旋转对齐，地图和轨迹做相同的刚体变换，统一比例尺。CEM 的 342 例中有 244 例集中在站点 4，本文方法的 206 例中最多的是站点 2 的 80 例。两者在 1 m 下共保留 149 和 115 条代表轨迹。首轮随机流不同，站点分布用于描述本轮搜索结果。

[![inD 四个站点五种路网的失效前轨迹与代表计数](ads/inD/ind_search_diversity.png)](ads/inD/ind_search_diversity.png)

**inD VectorPlanner** 共 1,094 例。四个站点统一比例尺与地图原始朝向。站点 1 的施工和常规路网分行显示并共用视野。本文方法保留 212 条代表轨迹，CEM 保留 180 条。站点 2 分别为 78 和 48 条，站点 4 分别为 34 和 62 条。

- **复现。** [统计脚本](../ads/comparison/search_diversity.py)核对原始协议、日志、隔离结果、去重计数和种子分布，运行 `python -m ads.comparison.search_diversity` 生成分层和分站点源表。运行 [`python -m ads.comparison.plot_search_diversity`](../ads/comparison/plot_search_diversity.py) 读取归档轨迹，复算四个数据集各尺度代表数并重绘四图。道路对照参考 [AdvSim 图 4](https://arxiv.org/pdf/2101.06549#page=7)，路径叠加参考 [SimADFuzz 图 17](https://chentaolue.github.io/pub-papers/TOSEM25b.pdf#page=26)，邻车分布沿用[第一部分的坐标系](normalizing_flow/highD/highd_neighborhood.png)。

#### 三轮公共随机源下的失效覆盖

[![exiD 与 rounD 同轮四种搜索的轨迹分离尺度、失效数和单种子占比](ads/dataset_comparison/closed_loop/search_repeats.png)](ads/dataset_comparison/closed_loop/search_repeats.png)

- **比较范围。** 这张补图单独使用 exiD CaRL 与 rounD Flow-Planner 的三轮开发实验。每个路网内，同一轮的四种方法共用随机源，各计 450,000 个物理步。自然先验按首帧净距筛选。三种长尾方法共享独立采样序列前缀，实际执行的场景随搜索反馈而变。所有图示为三轮算术平均，单轮波动见[逐轮记录](../results/ads/dataset_comparison/closed_loop/discovery_development_totals.csv)。
- **轨迹覆盖。** 在每轮去重失效集合内，从固定起点开始，依次加入距离现有代表最远的轨迹。横轴为分离阈值，按倍数排列。曲线使用[全体轨迹的几何距离](../ads/failure_search/trajectory_diversity.py)，与上文按种子和交互组合分层的代表数分开比较。在 1 m 下，本文方法与 CEM 在 exiD 分别保留 154.3 和 134.3 条，在 rounD 分别保留 192.7 和 152.0 条。两个路网各五个阈值下，本文方法的三轮均值均高于 CEM。在 4 m 下，两个路网均由长尾独立采样保留最多的轨迹。
- **失效数与来源。** 相比 CEM，本文方法在 exiD、rounD 的平均去重失效数分别少 8.7 例、多 10.0 例。六次同轮比较中，本文方法有两次发现更多去重失效，五次在 1 m 下保留更多代表轨迹，六次的最大单种子占比都更低。最后一列先在每轮用单个种子贡献的最大失效数除以本轮去重失效数，再取均值。
- **复现。** 运行 `python -m ads.comparison.closed_loop_discovery_report --verify` 从封存轨迹复核原始结果，再运行 [`python -m ads.comparison.plot_search_repeats`](../ads/comparison/plot_search_repeats.py) 核对[三轮汇总表](../results/ads/dataset_comparison/closed_loop/discovery_exid_round_3round_summary.csv)并重绘。

### C5　同一场景中的安全替代动作

[![highD CaRL 第 291 号提议的成对轨迹、车速、净距与四域可避免失效统计](ads/highD/highd_search_avoidability.png)](ads/highD/highd_search_avoidability.png)

沿用 C1 的[第 291 号提议](../results/ads/highD/carl/closed_loop/supply/discovery/0/traces/000291.pkl.gz)。两次运行共用车辆初态、道路、背景车参考轨迹和外生随机条件。替代控制器从起点开始驾驶，验证该场景中是否存在可执行的安全动作。短时指导后交还原策略的验证见下一部分。

- **（a）（b）同一时刻的道路轨迹。** 每排采用相同视野和比例尺。圆点间隔 0.2 s，显示最近 0.6 s 的运动，左车道远处的第四辆车在画面外。CaRL 驶入右车道，在 5.36 s 碰撞。替代动作保持中间车道，目标车速为 26.35 m/s，此时与同一辆右前车的净距为 4.52 m。最短虚线连接两车矩形轮廓上最近的点。
- **（c）至（e）车速和车身净距。** 自车初速为 32.35 m/s。替代动作在前两秒更早减速。原策略下右前车在 3.64 s 移交自主响应，替代动作下未触发移交。候选目标车速 32.35、36.35 m/s 分别在 66、47 步结束，26.35 m/s 两次完成 149 步，状态和控制量逐帧一致。后者与右前车的净距在 5.96 s 降至全程最小值 2.70 m。在线复验共计 411 步。
- **（f）四域五套 ADS 的首轮复验。** 每组 450,000 个物理步。柱高为已验证可避免失效占组内行为去重有效失效的比例（Q/F），白字为 Q。20 组按组内去重后合计 5,022 例，4,195 例通过，820 例完成检查仍未找到安全替代，7 例复验时预算耗尽。后两类均计入分母，均无法据此判定物理上不可避免。‡ 表示 exiD、rounD 的本文方法与基线使用不同随机流。
- **种子集中程度。** [复验分组源表](../results/ads/dataset_comparison/closed_loop/search_avoidability.csv)的最后四列按 Q 统计贡献最多的前三个种子与其他种子的例数。highD CaRL 上，本文方法的前三个种子贡献 292/335 例，CEM 为 160/263 例。Diffusion Planner 上分别为 657/660 和 710/713 例。C4 则按全部去重有效失效 F 统计。
- **复现。** [复验与统计脚本](../ads/comparison/highD/search_avoidability.py)核对归档记录、按原顺序重放候选动作并生成[分组源表](../results/ads/dataset_comparison/closed_loop/search_avoidability.csv)。运行 [`python -m ads.comparison.highD.plot_search_avoidability`](../ads/comparison/highD/plot_search_avoidability.py) 可重绘。左右对照参考 [STRIVE 图 4](https://arxiv.org/pdf/2112.05077#page=6)。

## 从场景构造到策略修复

### D1　一次制动指导和原策略交还

[![highD 第 291 号案例的四条自车轨迹、制动指令和车身净距](ads/highD/highd_guidance_replay.png)](ads/highD/highd_guidance_replay.png)

C5 用从起点开始的替代驾驶验证失效可避免。D1 对同一物理实例、背景交通条件、CaRL 权重和随机流验证一次局部纠正能否让原策略安全完成余下路程。

- **（a）控制权。** 在 2.60 s 修正一次纵向动作，转向动作取自原策略。一次决策持续 5 个 25 Hz 物理步。2.80 s 起，原 CaRL 依据更新后的观测重新决策，独立运行 3.16 s。
- **（b）轨迹。** 四条线在同一道路坐标系中显示接近冲突点的自车中心轨迹。叉号标出碰撞时的自车中心。车身图标只对应权重 0.50 在 5.96 s 的自车与右车道邻车。原策略在 5.36 s 碰撞，权重降至 0.25 的对照在 5.48 s 碰撞。
- **（c）（d）动作与净距。** 纠正权重表示混入制动请求的比例，图中按 0.04 s 显示控制器滤波后的制动指令幅值。权重 0.50 时两次复验均完成 149 步，与右车道邻车的最小车身净距为 0.211 m，出现在 5.44 s。权重 1.00 也通过复验，最小净距为 0.013 m，出现在观测终点 5.96 s。两组均只干预一次决策。
- **示范范围。** 冻结的筛选规则优先保留通过交还验证且指导步数更少、动作偏差更小的方案。图中的 selected 指[该案例选出的指导方案](../results/ads/highD/carl/closed_loop/supply/choices.csv.gz)。highD CaRL 共有 1,020 例通过交还验证，主方案保留 [348 例具有新增覆盖的示范](../results/ads/highD/carl/closed_loop/natural_repair/selection/roster.csv)。在这 348 例之后追加本例，按失效前交互轨迹计算的覆盖收益增量为 0。本例也未进入[固定 32 例的对照实验](../results/ads/highD/carl/closed_loop/supply/roster.csv)。
- **复现。** 运行 [`python -m ads.comparison.highD.guidance_replay`](../ads/comparison/highD/guidance_replay.py) 按归档动作和权重闭环重放，逐项比对执行摘要和双次复验，生成[逐帧数据](../results/ads/highD/evaluation/guidance_replay.csv)。再运行 [`python -m ads.comparison.highD.plot_guidance_replay`](../ads/comparison/highD/plot_guidance_replay.py) 重绘。轨迹与曲线对照参考 [Leung 等图 9](https://arxiv.org/pdf/2012.03390#page=11)。

**五套策略的总体结果。** [同一案例的指导方式对照](../results/ads/dataset_comparison/closed_loop/handback_intersection_summary.csv)以三轮合并的 4,869 个可避免失效为分母。固定一步、固定四步、可变长度指导和全程教师分别通过 2,357、3,948、4,424 和 4,158 例。前三种要求交还原策略，全程教师控制至测试结束。逐例配对后，可变长度和全程教师都通过 3,916 例，仅可变长度通过 508 例，仅全程教师通过 242 例，两者均未通过 203 例。其中 inD 有 321 例仅可变长度通过，rounD 有 161 例仅全程教师通过。再排除固定一步或四步也能通过的案例，五套策略共有 109 例仅可变长度通过。各组候选动作和指导长度受[冻结的搜索范围](../ads/common/handback.py)约束。

### D2　纠正示范的筛选与覆盖收益

[![三轮供材的交还验证与选材流向、highD 累计收益和每例新增收益](ads/highD/highd_guidance_coverage.png)](ads/highD/highd_guidance_coverage.png)

- **（a）示范去向。** 五套 ADS 各取本文方法三轮搜索的供材结果，按组内行为签名去重。4,869 例可避免失效中，445 例未通过短时纠正与交还验证，4,424 例通过。沿用冻结的贪心排序，2,526 例在当时的代表集合上新增收益为零，其余 1,898 例用于训练。各条流带共用同一数量比例尺。C5 比较的是四种方法的首轮结果，两图采用不同的实验集合。
- **（b）累计收益。** 以每组最终的覆盖效用为 100%，按实际入选顺序累加。highD CaRL 前 101 例、Diffusion Planner 前 76 例首次达到 90%，全部保留数分别为 348、309。虚线用于读图。实际筛选保留所有正增益案例。90% 描述覆盖效用，不能据此推断仅用这些案例训练能实现多少安全收益。
- **（c）新增收益。** 按失效前的自车和邻车交互轨迹，在相同种子、风险和交互分层内判断是否新增 0.5、1、2、4 m 尺度的代表。覆盖效用对代表数量和各层贡献分两次取对数，曲线给出每次加入一个示范时的实际效用增量。纵轴采用对数刻度，仅画正增益。训练样本的筛选依据是该示范对应的原始失效轨迹。
- **复现。** [复核程序](../ads/comparison/highD/guidance_coverage.py)从封存的三轮归档重建各组供材池，在内存中复算筛选顺序和边际增益，逐项核对[各组容量](../results/ads/dataset_comparison/closed_loop/natural_repair_capacity.csv)和入选名单，生成[逐例去向](../results/ads/dataset_comparison/closed_loop/guidance_coverage.csv)。未通过交还验证的案例没有收益值。运行 [`python -m ads.comparison.highD.plot_guidance_coverage`](../ads/comparison/highD/plot_guidance_coverage.py) 可重绘。

### D3　纠正训练后的独立测试

[![五套系统的长尾与自然测试违规率、碰撞与越界的配对变化](ads/dataset_comparison/closed_loop/repair_holdout.png)](ads/dataset_comparison/closed_loop/repair_holdout.png)

- **（a）（b）综合违规率。** 五套系统分别为 highD CaRL、highD Diffusion Planner（DP）、exiD CaRL、rounD Flow-Planner 和 inD VectorPlanner。每套系统分别在 5,000 个独立长尾场景和 5,000 个独立自然场景中比较原策略 Base 与修复策略 Ours（`minimal_k_star_natural`）。同一场景两次运行均有效且未截尾才纳入分母。长尾有效对数依次为 4,998、5,000、4,962、4,920、4,924，自然为 4,998、4,997、4,992、4,914、4,987。每例出现碰撞或越界即计一次综合违规。柱高为百分比，柱顶数字为违规数净变化。highD 和其余路网分别用从零起的纵轴，两列的对应尺度相同。
- **（c）（d）分项变化。** 横纵坐标为修复后减去修复前的碰撞率、越界率，单位为百分点（pp）。长尾 highD CaRL 的综合违规从 86 例降至 31 例，减少的 55 例中碰撞净减 6 例、越界净减 49 例。rounD 长尾碰撞净减 132 例，越界净增 42 例。inD 长尾碰撞增加 8 例，变化的 Tango 99% 区间为 [−0.17, +0.52] pp。
- **解读与复现。** 十项综合违规率点估计都下降，七项名义 Tango 99% 区间排除零。长尾 highD CaRL 下降 1.10 pp，区间为 [−1.57, −0.74] pp，是相对 Base 唯一通过原定长尾最坏情形检验的系统。两策略均安全的 highD CaRL 长尾场景中，平均行驶进度减少 0.90 m。详见[配对统计与通行指标](../results/ads/dataset_comparison/closed_loop/paired_score_statistics.csv)和[原定验收结果](../results/ads/dataset_comparison/closed_loop/natural_repair_acceptance_paired_effects.csv)。运行 [`python -m ads.comparison.plot_repair_holdout`](../ads/comparison/plot_repair_holdout.py) 可重绘。
- **消除与新增。** 按[逐项配对结果](../results/ads/dataset_comparison/closed_loop/paired_score_statistics.csv)核对原图 9（c），长尾 CaRL 消除 10 起碰撞、新增 4 起，消除 50 起越界、新增 1 起。DP 对应为消除 7 起碰撞、新增 5 起，消除 3 起越界、无新增。综合违规按两项并集重新计数。

### D4　哪些风险档和交互类型的违规减少

[![长尾场景逐档比较综合违规、碰撞、越界和四类交互贡献](ads/dataset_comparison/closed_loop/natural_repair_strata_12cell.png)](ads/dataset_comparison/closed_loop/natural_repair_strata_12cell.png)

- **（a）至（c）同档比较。** 沿用 D3 的长尾有效配对，按执行前风险分为较低、较高和极端三档。Extreme+ 包括超出自然观测支持的样本。条长表示变化的百分点，向左为下降，向右为上升。数字标出综合违规场景的净增减数及净变化为零时的分项变化。碰撞和越界可在同一场景发生，综合违规按两者并集计算。
- **（d）交互贡献。** 依据原策略运行时的移交记录，把综合违规的净增减数分为无移交、单跳社会交互、单跳运动学响应、两跳级联四类，分别除以所在风险档全部有效对数。四项带符号相加还原（a）。交互类型描述原策略下的场景特征，分组结果无法识别移交的因果效应。highD CaRL 的单跳社会交互组违规从 66 例降至 24 例，占总体净减 55 例中的 42 例。
- **相互抵消的变化。** highD DP 极端档碰撞净增 2 例、越界净减 2 例，综合违规维持 76 例。rounD 较低风险档的 2,858 对中，碰撞从 575 降至 540 例，越界从 116 增至 151 例。原有违规中 168 例被消除，又有 168 例新增，综合违规仍为 690 例。
- **复现。** 运行 [`python -c "from ads.comparison.natural_repair_figures import strata; strata()"`](../ads/comparison/natural_repair_figures.py)，从[逐档及交互分层记录](../results/ads/dataset_comparison/closed_loop/natural_repair_acceptance_risk_causal_strata.csv)核对三类结局的分母和净变化。原分层图已在同一路径更新。

### D5　更换背景交通模型后的改善及场景重合度

[![三种背景交通模型下的净变化和同一场景消除违规的环境数](ads/dataset_comparison/closed_loop/repair_overlap.png)](ads/dataset_comparison/closed_loop/repair_overlap.png)

- **场景与对照。** 这是补充实验。每套 ADS 沿用固定的 1,024 个机制验证场景，与 D3 的独立留出测试分开统计。固定原策略、修复策略、场景身份和随机流，分别在定向共形移交（Ours）、类 LitSim 确定性移交和全程自主背景交通中闭环运行。每个场景的六次运行均有效且未截尾才进入本图。五套系统依次保留 1,022、1,022、974、833、918 个共同有效场景。
- **（a）净变化。** 以每套系统的共同有效场景数为分母，画出修复后减去修复前的综合违规率，单位为百分点。15 组点估计中 14 组下降，highD DP 在全程自主背景交通中持平。highD CaRL 的违规场景数依次净减 13、18、6 例。原[镜像图](ads/dataset_comparison/closed_loop/natural_repair_cross_world.png)使用各环境单独有效的配对，15 组中有 4 组的 [Tango 99% 区间](../results/ads/dataset_comparison/closed_loop/cross_world_score_statistics.csv)排除零。该区间只适用于原分母。
- **（b）改善重合度。** 在同一环境中，原策略违规、修复后通过，记为消除一次违规。每行仅统计至少在一种环境中消除违规的场景，五行分母依次为 24、3、72、108、29。条宽表示占比，数字为场景数。highD CaRL 的 24 例中，11、10、3 例分别在恰好一、二、三种环境中消除违规。修复后 22 例在三种环境中都能通过，其中 19 例在部分环境下原本就能通过。另 2 例在全程自主背景交通下仍违规。exiD 有 1 例、rounD 有 10 例在某个环境消除违规，同时在另一环境新增违规。
- **复现。** 运行 [`python -m ads.comparison.repair_overlap`](../ads/comparison/repair_overlap.py)，从冻结的逐例结果生成[跨环境联合计数表](../results/ads/dataset_comparison/closed_loop/repair_overlap.csv)。表中 `eliminated`、`added`、`persistent`、`safe`、`excluded` 对应消除违规、新增违规、两次均违规、两次均通过、无效或截尾。先对照各环境原始配对统计，再取交集。运行 [`python -m ads.comparison.plot_repair_overlap`](../ads/comparison/plot_repair_overlap.py) 可重绘。

### 训练前后的同场景回放

[四类路网的配对回放](ads/dataset_comparison/closed_loop/topology_paired_replays.png)使用同一物理比例尺。每列按原策略第一次接触的时刻取帧，上下排分别为原策略与当时的微调策略。highD、exiD、rounD、inD 的事件时刻依次为 2.36、2.76、5.96 和 4.68 s。highD 沿用[速度对照图](ads/highD/highd_paired_replays.png)中的 Diffusion Planner 案例。

[![四域同初态配对回放](ads/dataset_comparison/closed_loop/topology_paired_replays.png)](ads/dataset_comparison/closed_loop/topology_paired_replays.png)

| 方法与实验问题 | 对照和结果 |
| --- | --- |
| [![一跳反事实移交](ads/highD/highd_handover_paths.png)](ads/highD/highd_handover_paths.png) **一跳移交集中在哪类邻车？** highD 一跳移交中，CaRL 以右前车为主（219/428），Diffusion Planner 以同道后车为主（255/515）。 | [![等步数与等场景数的差别](ads/dataset_comparison/risk_quota/quota_yield.png)](ads/dataset_comparison/risk_quota/quota_yield.png) **高风险配额能发现更多可避免失效吗？** 各域最大规格、等物理步预算下，highD 两套策略和 rounD 增加，exiD 减少，inD 持平。 |
| [![固定纠正规模的配对差](ads/dataset_comparison/closed_loop/acceptance_orthogonal_safety.png)](ads/dataset_comparison/closed_loop/acceptance_orthogonal_safety.png) **固定 32 例时，监督策略如何影响违规率？** 两列分别对照长尾与自然先验，条形区分两套基线。 | [![固定纠正规模的有效配对构成](ads/dataset_comparison/closed_loop/acceptance_risk_causal_matrix.png)](ads/dataset_comparison/closed_loop/acceptance_risk_causal_matrix.png) **哪些分层缺少样本？** 历史固定 32 例方案按执行前风险和原策略移交类型显示有效配对数。 |

### highD 数据来源

[初态与相对运动联合图](normalizing_flow/highD/highd_joint_motion.png)上排覆盖初稿 v7 图 5 的同道前车对照。

- **初态联合分布**　由[实录条件](../natural_dataset/highD/prepared/scenario_conditions/dataset.npz)和[生成条件](../results/normalizing_flow/highD/samples/generated_samples.npz)提取初始同道前车存在的样本。自然总体、其中的 EVT 尾部与尾部 Flow 生成样本依次保留 83,568/96,055、2,884/2,964、2,884/2,964。每格为 1 m/s × 5 m，组内占比用对数色标，白色为空格。间距按车心计算。后两组比较分布，各样本独立编号，生成条件尚未经过完整闭环准入。
- **移交**　[移交记录](../results/hierarchical_world_model/highD/handover_deepening/integrated/)来自相同的 1,024 个长尾开发场景。CaRL、Diffusion Planner 分别有 363、373 个场景触发反事实移交，其中 292 个两者均触发。图按初态相对位置统计一跳反事实移交，分别为 428、515 次。同一场景可触发多辆车。两套策略另有 2、3 次二跳反事实移交，不计入图中。按 25 Hz 换算，同道后车一跳移交时刻中位数为 2.80 和 0.28 s。
- **配对违规**　[原始计数与区间](../results/ads/dataset_comparison/closed_loop/paired_score_statistics.csv)纳入正文可编辑表。长尾测试相对 Base，CaRL 在 4,998 个有效配对中消除 59 例、新增 4 例。Diffusion Planner 在 5,000 对中消除 10 例、新增 5 例，净差的 Tango 99% 区间跨零。

版式参考 [IEEE 作者中心](https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/create-graphics-for-your-article/file-formatting/)。同坐标下比较交通状态分布的设计参考 [Feng 等的场景库研究，图 4–6](https://arxiv.org/pdf/1905.03428#page=5)，实录与生成运动对照参考 [de Gelder 等的场景参数研究，图 5–6](https://pure.tudelft.nl/ws/portalfiles/portal/155866256/Scenario_Parameter_Generation_Method_and_Scenario_Representativeness_Metric_for_Scenario_Based_Assessment_of_Automated_Vehicles.pdf)。图中数据均来自本项目。

## 主实验与回放

固定 32 例的四张图仅用于历史对照。其独立评价含扩展层，不能用于正文表 VI–VII。正文修复效果见[独立测试](ads/dataset_comparison/closed_loop/repair_holdout.png)和[跨环境复测](ads/dataset_comparison/closed_loop/repair_overlap.png)。

| 研究问题 | 图件 | 数值来源 | 绘图入口 |
| --- | --- | --- | --- |
| highD 的风险控制与修复 | [筛查与交付](ads/highD/highd_screening_quota.png) · [最短指导、示范覆盖与违规变化](ads/highD/highd_repair_mechanisms.png) | [尾部标定](../results/evt/highD/) · [配额与重采样](../results/ads/dataset_comparison/risk_quota/) · [指导与配对统计](../results/ads/dataset_comparison/closed_loop/) | [plot_screening.py](../ads/comparison/highD/plot_screening.py) · [highd_evidence_figures.py](../ads/comparison/highd_evidence_figures.py) |
| 同一初态下的车辆交互 | [highD 事件帧与速度](ads/highD/highd_paired_replays.png) · [四种路网的事件帧](ads/dataset_comparison/closed_loop/topology_paired_replays.png) | [历史逐帧数据索引](../results/ads/dataset_comparison/paired_replays.csv) · [五部论文版 GIF](#历史回放记录索引) | [paired_replay_figures.py](../ads/comparison/paired_replay_figures.py) |
| 风险控制与失效暴露 | [风险分级与配额，3 张](ads/dataset_comparison/risk_quota/) | [站点标准化、配额与同初态对照](../results/ads/dataset_comparison/risk_quota/) | [quota_figures.py](../ads/comparison/quota_figures.py) · [plot_risk_exposure.py](../ads/comparison/plot_risk_exposure.py) |
| 何时移交、如何接管 | [定向共形移交，3 张](hierarchical_world_model/conformal_handover/) · [风格接管，3 张](hierarchical_world_model/style_takeover/) | [移交](../results/hierarchical_world_model/dataset_comparison/conformal_handover/) · [接管](../results/hierarchical_world_model/dataset_comparison/style_takeover/) | [conformal_style_figures.py](../hierarchical_world_model/comparison/conformal_style_figures.py) · [原场景保持](../hierarchical_world_model/comparison/plot_factual_preservation.py) · [选择性移交](../hierarchical_world_model/comparison/plot_selective_response.py) · [驾驶风格](../hierarchical_world_model/comparison/plot_style_response.py) |
| 两跳传播、续演精度、刺激响应与规划器排序 | [交通世界验证，7 张](hierarchical_world_model/handover_deepening/) | [覆盖与外部对照](../results/hierarchical_world_model/dataset_comparison/handover_deepening/) | [deepening_figures.py](../hierarchical_world_model/comparison/deepening_figures.py) · [刺激响应](../hierarchical_world_model/comparison/plot_stimulus_response.py) · [传播](../hierarchical_world_model/comparison/plot_cascade_response.py) · [排序](../hierarchical_world_model/comparison/plot_planner_ordering.py) |
| 固定 32 例的选材对照 | [发现与供材](ads/dataset_comparison/closed_loop/discovery_and_supply_curation.png) · [五种方案的配对差](ads/dataset_comparison/closed_loop/acceptance_orthogonal_safety.png) · [有效配对构成](ads/dataset_comparison/closed_loop/acceptance_risk_causal_matrix.png) · [跨世界](ads/dataset_comparison/closed_loop/cross_world_robustness.png) | [每层 7,500 个场景](../results/ads/dataset_comparison/closed_loop/acceptance_paired_effects.csv) | [closed_loop_figures.py](../ads/comparison/closed_loop_figures.py) |
| 等预算失效搜索 | [单轮效率](ads/highD/highd_search_efficiency.png) · [跨路网多样性](ads/dataset_comparison/closed_loop/search_diversity.png) · [三轮配对](ads/dataset_comparison/closed_loop/search_repeats.png) · [复验](ads/highD/highd_search_avoidability.png) | [首轮](../results/ads/dataset_comparison/closed_loop/discovery_alignment_run0_summary.csv) · [开发集三轮](../results/ads/dataset_comparison/closed_loop/discovery_exid_round_3round_summary.csv) | [效率](../ads/comparison/highD/plot_search_efficiency.py) · [多样性](../ads/comparison/plot_search_diversity.py) · [三轮](../ads/comparison/plot_search_repeats.py) · [复验](../ads/comparison/highD/plot_search_avoidability.py) |
| 综合违规与分项变化 | [独立测试](ads/dataset_comparison/closed_loop/repair_holdout.png) · [仅保持对照](ads/dataset_comparison/closed_loop/natural_repair_acceptance_core.png) · [风险分档与移交分解](ads/dataset_comparison/closed_loop/natural_repair_strata_12cell.png) | [全部对照](../results/ads/dataset_comparison/closed_loop/natural_repair_acceptance_paired_effects.csv) · [配对统计](../results/ads/dataset_comparison/closed_loop/paired_score_statistics.csv) | [独立测试](../ads/comparison/plot_repair_holdout.py) · [对照与分层](../ads/comparison/natural_repair_figures.py) |
| 更换背景交通后的改善 | [共同有效场景](ads/dataset_comparison/closed_loop/repair_overlap.png) · [分环境有效配对](ads/dataset_comparison/closed_loop/natural_repair_cross_world.png) | [联合结果](../results/ads/dataset_comparison/closed_loop/repair_overlap.csv) · [各环境配对统计](../results/ads/dataset_comparison/closed_loop/cross_world_score_statistics.csv) | [重合度](../ads/comparison/plot_repair_overlap.py) · [分环境比较](../ads/comparison/natural_repair_figures.py) |

## 目录与重绘

分域图放在 `figures/<模块>/<数据集>/`，跨域图复用 `dataset_comparison/` 或已有任务目录。优先用文件名区分策略、场景和图型。只有同名冲突或独立的读写要求才增设子目录。配套数据见[结果索引](../results/README.md)。

在仓库根目录激活 `tread` 后，按上表脚本的模块名执行。`python -m ads.comparison.highd_dynamics` 复现 highD 一跳反事实移交图，`python -m ads.comparison.natural_repair_figures` 读取已有统计表，重绘核心层、分层和跨世界三张图。重绘会写入 PNG，核对数值时直接查阅源表即可。

## 读图与取数

- **同初态覆盖**　[固定初态案例与覆盖曲线](#四域长尾场景图索引)在每域 64 个固定初态上按原顺序累计 32 次结点重采样。仅统计通过合规检查且位于自然观测支持内的风险档。highD 最终覆盖零、一、二、三档的初态数为 6、11、15、32。两种标尺的终点覆盖数见[汇总表](../results/ads/dataset_comparison/risk_quota/conditional_knots.csv)。
- **配额**　[各域筛查与交付图](#四域长尾场景图索引)比较 3∶2∶1、2∶2∶2、1∶2∶3 配额。每相邻两组替换总量的六分之一，虚线标出本域两个切点与观测上界。各图底部对照两次平均风险增量和式（13）的下界。exiD 仅有 600 例规格，其余域均有 600 和 1,200 例。
- **预算对照**　[产出图](ads/dataset_comparison/risk_quota/quota_yield.png)以同域、同策略、同规模的长尾自由采样为对照，显示 1∶2∶3 极值配额的相对变化（%）。[配额源表](../results/ads/dataset_comparison/risk_quota/quota_comparison.csv)的 failures、qualified 是同场景数下的有效失效和可避免失效，equal_failures、equal_qualified 按同物理步预算计数，计费包含全池合规检查、策略执行和复验。
- **富集检验**　[预设主检验](../results/ads/dataset_comparison/risk_quota/quota_bands.csv)比较历史参照交通世界中同一长尾池内的 B1 与 B3，采用单侧 Fisher 检验。[补充分析](../results/ads/dataset_comparison/closed_loop/risk_enrichment_across_worlds.csv)比较定向共形交通世界中自然基座 B0 与长尾 B3，按站点标准化。
- **排序一致性**　[逐检查点违规数](../results/hierarchical_world_model/dataset_comparison/handover_deepening/four_pillars/pillar4_planner_outcomes.csv)与[秩相关](../results/hierarchical_world_model/dataset_comparison/handover_deepening/four_pillars/pillar4_ranking_consistency.csv)共同支撑正文表格。highD Diffusion Planner 中每个检查点在四种交通世界各执行 256 次。全程参考跟踪下 Base 和 recent 的违规数为 85 与 27，全程自主背景交通下为 3 与 12，定向共形移交下均为 10。
- **发现与供材**　固定 32 例的图分别取[开发搜索](../results/ads/dataset_comparison/closed_loop/discovery_development_summary.csv)、[exiD 交还试验](../results/ads/dataset_comparison/closed_loop/handback_pilot_summary.csv)和[选材容量](../results/ads/dataset_comparison/closed_loop/supply_capacity.csv)。另一组的[等预算发现](../results/ads/dataset_comparison/closed_loop/discovery_alignment_run0_summary.csv)每种方法仅取一次运行，各 450,000 物理步。exiD 和 rounD 的方法组与对照随机源不同，[三次均值](../results/ads/dataset_comparison/closed_loop/discovery_exid_round_3round_summary.csv)单列。
- **配对效应**　固定 32 例的历史对照中，Full teacher、One step、Four steps、Uniform k* 依次对应均匀选材下的全程教师、固定一步、固定四步和最短指导，Ours 为分层凹选材加最短指导。配对差为微调后减对照，单位为百分点。[有效配对构成](../results/ads/dataset_comparison/closed_loop/acceptance_risk_causal_strata.csv)按原策略的移交类型分组。Lower、Elevated、Extreme+ 对应较低、升高和扩展极端风险，最高档包含外推和超出拟合支持的场景，详见[风险映射](../results/ads/dataset_comparison/README.md#等预算发现与策略参数微调)。
- **核心层与跨世界**　[核心层](ads/dataset_comparison/closed_loop/natural_repair_acceptance_core.png)对照 Base 和仅保持训练。固定一步、全程教师等对照、原协议保守区间及缺失配对敏感性见[完整配对表](../results/ads/dataset_comparison/closed_loop/natural_repair_acceptance_paired_effects.csv)。[跨世界图](ads/dataset_comparison/closed_loop/natural_repair_cross_world.png)左右分别表示相对 Base 消除与新增的违规占有效配对的比例，净变化为右减左。分母和原始计数见[跨世界配对表](../results/ads/dataset_comparison/closed_loop/natural_repair_cross_world_paired_effects.csv)。论文区间采用[投稿统计中的 Tango 评分区间](../results/ads/dataset_comparison/README.md#复核范围)。
- **长尾联合分层**　[逐格数据](../results/ads/dataset_comparison/closed_loop/strata_12cell_table.csv)按执行前风险与 Base 的移交类型分组。每类分量为该类净增数除以对应风险档的全部有效配对数，四类相加为该档的净差。60 格均纳入，8 格不足 20 对，不单独估计格内率。移交类别用于描述结局分布，参见[执行前风险分解](../results/ads/dataset_comparison/closed_loop/round_b1_risk_decomposition.csv)和[社会交互分层敏感性](../results/ads/dataset_comparison/closed_loop/round_b1_social_sensitivity.csv)。
- **移交与传播**　[预测余量与传播消融](hierarchical_world_model/handover_deepening/coverage_and_cascade.png)上排取各域标定水平，[邻道预警](../results/hierarchical_world_model/dataset_comparison/handover_deepening/integrated/coverage.csv)按车辆对计数。下排三个非直道路网各用 1,024 个场景。[固定预测器与校准的两跳消融](../results/hierarchical_world_model/dataset_comparison/handover_deepening/upgrades/cascade_summary.csv)共 37 例背景互撞和 43 例背景无效。[完整方法](../results/hierarchical_world_model/dataset_comparison/handover_deepening/integrated/benchmark_b.csv)也采用两跳，同时更新预测器、校准与接管控制，分别为 35 和 41 例。[四域刺激响应](hierarchical_world_model/handover_deepening/pillar3_stimulus_monotonicity.png)中，完整方法与单跳消融的一跳移交率在全部 40 个条件逐点重合，二跳曲线只统计完整方法。两种事件可在同一场景发生。
- **接管与对照**　[首轮接管连续性](hierarchical_world_model/style_takeover/benchmark_b_seams_4domain.png)分开显示 highD 横摆角速度变化（mrad/s）和其余路网转向角变化（rad）。[外部对照](hierarchical_world_model/handover_deepening/external_npc_comparison.png)分别给出邻车互撞与背景无效。

## 数据与生成模型诊断

highD 论文中的[阈值诊断与留出验证](evt/highD/evt_reliability.png)合并了同一评估划分的 POT 拟合和可靠性检查。[全量 GPD 诊断](evt/highD/gpd_diagnostics.png)与[正式风险标定](evt/highD/highd_risk_tail.png)使用全部 60 段录像的 96,055 窗，供事件库复核。[联合先验可靠性](evt/highD/joint_prior_reliability.png)比较实录尾部与生成样本。[各域可靠性图](#四域长尾场景图索引)的（h）展示[四域留出标定](../results/evt/dataset_comparison/calibration.csv)中各自的五档观测值和按录像重采样所得的逐点 95% 区间。highD 使用双对数坐标，其余三域使用线性坐标。校准、重采样、准入统计见[可靠性源表](../results/evt/highD/risk_validation/README.md)。

[highD 留出尾部](evt/highD/heldout_tail_diagnostics.png)单独显示留出录像在 1% 切点的命中率及整段尾部的超越曲线。[站点与重拟合对照](evt/dataset_comparison/refit.png)比较留出和嵌套验证的误差。[环岛筛选对照](evt/rounD/source_risk_and_evt.png)按冲突类型比较等比例筛选的召回率。

[四域同窗重建](diffusion/dataset_comparison/paired_reference_accuracy.png)比较平均位移误差及改善窗比例。[四域位置评分](diffusion/dataset_comparison/position_scores.png)补充单次采样误差、样本间距离和能量分数。下表将同一分析放在一行。采样对照中的八次最优值使用实录事后选取，单次采样和均值重建另计。

| 生成模型诊断 | highD | exiD | rounD | inD |
| --- | --- | --- | --- | --- |
| 单次采样与八次最优 | [直道](diffusion/highD/evaluation_diagnostics.png) | [匝道](diffusion/exiD/sampling_diagnostics.png) | [环岛](diffusion/rounD/sampling_diagnostics.png) | [路口](diffusion/inD/sampling_diagnostics.png) |
| 路线坐标下的实录与重建案例 | — | [匝道](diffusion/exiD/evaluation_diagnostics.png) | [环岛](diffusion/rounD/evaluation_diagnostics.png) | [路口](diffusion/inD/evaluation_diagnostics.png) |
| 位置、终点及航向误差 | — | [匝道](diffusion/exiD/reference_reconstruction.png) | [环岛](diffusion/rounD/reference_reconstruction.png) | [路口](diffusion/inD/reference_reconstruction.png) |
| 训练与验证曲线 | [直道](diffusion/highD/training_curves.png) | [匝道](diffusion/exiD/training_curves.png) | [环岛](diffusion/rounD/training_curves.png) | [路口](diffusion/inD/training_curves.png) |

| 重绘内容 | Python 模块 |
| --- | --- |
| 分域 EVT 诊断、留出标定与站点比较 | [process_dataset.comparison.plot_evt](../process_dataset/comparison/plot_evt.py) |
| highD 可靠性与 GPD 诊断 | [process_dataset.highD.plot_risk_construction](../process_dataset/highD/plot_risk_construction.py) · [process_dataset.highD.evt_diagnostics](../process_dataset/highD/evt_diagnostics.py) |
| Flow 方法对照与 Diffusion 诊断 | [normalizing_flow.shared.plot_diagnostics](../normalizing_flow/shared/plot_diagnostics.py) · [diffusion.comparison.plot_evidence](../diffusion/comparison/plot_evidence.py) |

## 历史回放记录索引

从 [55 部配对回放](../results/ads/dataset_comparison/paired_replays.csv)中选取 highD 的 CaRL 与 Diffusion Planner，以及 exiD、rounD 和 inD 各一例。五部历史 GIF 位于索引的 `gif` 路径，校验值与 `gif_sha256` 一致。论文版使用相同轨迹和 25 Hz 时钟，文件名为 `<数据集>_<策略>.gif`，与历史版同放在 [highD](ads/highD/)、[exiD](ads/exiD/)、[rounD](ads/rounD/) 和 [inD](ads/inD/) 下。Git 忽略 GIF 文件。重绘事件帧前请保留本地五部论文版 GIF。

这些案例展示早期策略的交互过程。当前方案的统计见[独立场景配对效应表](../results/ads/dataset_comparison/closed_loop/natural_repair_acceptance_paired_effects.csv)。其他历史记录见 [3 部 highD 挑战回放](../results/ads/highD/challenge/replication/replays.csv)与 [1 部 exiD 控制权交还示范](../results/ads/exiD/carl/handback/handback_playback.csv)。
