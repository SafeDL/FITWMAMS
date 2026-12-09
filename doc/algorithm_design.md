# 长尾交通闭环测试与安全修复

本工程从 highD、exiD、rounD 和 inD 构建长尾交通测试环境。自然驾驶录像一方面用于建立风险条件化场景先验，另一方面用于学习软计划与 NPC 行为。两条分支在冻结交通世界汇合，支撑失效搜索、闭环示范复验和独立配对评价。[数据与实验索引](../results/README.md)

## 1. 风险条件化场景先验

预处理按录像切分自然交互窗口，计算广义安全包络侵入风险。配对风险在自车航向系计算，曲域使用其他车辆的旋转车框投影，平行直道沿用轴对齐计算。窗口风险结合瞬时峰值与累计暴露。正式 POT–GPD 模型在完整合格事件母集拟合，录像级外推诊断另用 Train＋Val 拟合、留出录像检验。[风险计算](../process_dataset/src/safety_envelope_risk.py) · [处理入口](../process_dataset/README.md) · [四域标定数据](../results/evt/dataset_comparison/calibration.csv)

场景分解为 $p(M)p(C_0\mid M)p(K\mid C_0,M)$。highD 的 $M$ 表示六个背景槽位是否占用，曲域的场景结构还编码路线、车辆类别和活动时段。采样先确定结构，再生成并校验初态 $C_0$，最后以可执行初态为条件生成运动结点 $K$。长尾先验使用全部合格尾部，自然先验使用 Train＋Val 的完整观测。车身尺寸来自经验支持。[三阶段 Flow](../normalizing_flow/README.md)

残差 Diffusion 在 PCHIP 名义轨迹上生成背景车位置修正，highD 使用直道坐标，曲域使用路由 Frenet 坐标与活动掩码。训练和标准化使用 Train 的合格观测，Val 用于选择模型与部署配置。冻结事实重建给定实测结点，闭环生成给定 Flow 采样结点。[软计划实现](../diffusion/README.md) · [同窗 PCHIP 对照](../results/diffusion/dataset_comparison/paired_reference_accuracy.csv)

## 2. 短时交通跟踪与选择性交接

交通世界在约 6 秒的窗口内使用本地 HighwayEnv 执行车辆动力学和碰撞检查。生成场景先检查初始车框、道路占用和背景参考可执行性。参考适用时，背景车跟踪软计划。交接依据当前和历史状态，以 16 组完整经验误差轨迹检验占用冲突和可见约束变化。未交接 NPC 可使用自己的剩余参考，ADS 和已交接 NPC 用实际历史外推。背景车最多接管一次，接管时沿用可见历史、驾驶参数、随机状态和已经开始的机动。[交通世界实现](../hierarchical_world_model/README.md) · [执行后端核验](../results/hierarchical_world_model/highD/bridge/README.md)

事实回放检验参考保持及动作分布。受控干预比较日志、始终参考、始终自主和选择性交接的差异，分别记录刺激、可见约束变化、首次交接与动作检出。按机动和目标车道邻车分层归因，未知邻车上下文单列。ADE、FDE 衡量事实重建及参考保持。交接后的合理性由实际约束变化、动力学和已观测行为支持共同评估。[情境化交互证据](../results/hierarchical_world_model/highD/evidence/interaction/README.md) · [四域事实参考保持](../results/hierarchical_world_model/dataset_comparison/factual_reference_preservation.csv)

## 3. 失效发现、修复与独立验收

**等预算搜索。** highD 的风险子集模拟以碰撞为终端得分，非碰撞按 $R/(1+R)$ 推进。自适应臂用近期新增合格失效、情境覆盖与风险推进的收益除以完整执行费用来分配提议，保留均匀探索。低失效率 CaRL 的专门对照增加终端未失效根的探索槽位，并对同根同情境的收益做饱和衰减。highD 按实际活动秒截断，三个曲域按物理步对齐预算。账本区分场景准入、策略执行、安全应对求解及复验。按物理身份去重，分列失效数量、场景根和多尺度轨迹覆盖。[highD 搜索实现](../ads/search/repair_comparison_search.py) · [算子反馈](../ads/search/terminal_operator_allocation.py) · [四域等预算数据](../results/ads/dataset_comparison/four_domain_equal_budget.csv)

**示范复验与执行对齐。** 从相同已执行前缀及外生实现出发求解安全应对，再通过目标策略的动作或规划接口闭环复验。满足实际交通、道路和动力学约束的应对才进入修复材料。修复损失以实际接口消费的动作或轨迹为目标，辅以同口径的能力保持样本。highD 的 Diffusion Planner 对齐短轨迹段速和跟踪器横摆请求，CaRL 对齐执行器积分后的纵横向动作，并按可见前车约束分配损失。highD 三个互斥子集共享在满预算子集开发集上冻结的配方。部署中的前车制动保持层单独归因。[Diffusion Planner 目标](../ads/diffusion_planner/repair_objective.py) · [CaRL 目标](../ads/carl/repair_objective.py) · [highD 三子集结果](../results/ads/README.md#三个训练子集的修复一致性)

**独立配对验收。** 封存实例时隔离开发与修复的场景根及外生实现。策略冻结后，各臂共享独立初态、世界资产和随机流，逐例比较碰撞或越界构成的综合违规，分列消除、新增、碰撞、越界及共同安全窗进度。独立生成面板与留出录像回归分别报告。纯权重结果按各域的冻结对照和接纳口径解释。[四域验收](../results/ads/dataset_comparison/README.md) · [配对结果表](../results/ads/dataset_comparison/paired_safety.csv)

| 数据集 | 部署与复核入口 |
| --- | --- |
| highD | CaRL 与 Diffusion Planner 分列纯权重、制动层及联合部署，三训练子集的结果和逐帧回放从实验索引进入。[highD 结果](../results/ads/README.md) · [制动层归因](../results/ads/highD/evaluation/shield_attribution.csv) |
| exiD | CaRL 在同一场景与前缀上复验让行或清空应对，以同口径保持臂比较纯权重修复。[修复材料和开发](../results/ads/exiD/carl/README.md) · [独立评价](../results/ads/exiD/carl/independent/README.md) |
| rounD | Flow Planner 与原生 LQR 接口对齐，正式策略使用通过独立评价的纯权重。剩余越界按实际生效的计划车框和执行车框归因。[独立评价](../results/ads/rounD/flow_planner/independent/README.md) · [越界归因](../results/ads/rounD/flow_planner/offroad_repair/README.md) |
| inD | VectorPlanner 通过当前可见扇区特征选择制动、保速与道路修正分支，按五个物理步对齐执行。纯权重以生成窗和录像窗分别验收。[因果路由](../ads/vector_planner/inD/conditional.py) · [三种子评价](../results/ads/inD/README.md) |

运行命令在各阶段 README，统计值以实验源表与冻结收据为准。[科研图与回放](../figures/README.md) · [编码规范](style.md)
