# 分层交通世界

Flow 采样车辆槽位、初态与交互结点，Diffusion 生成约 6 s 的背景车标称参考轨迹。通过[生成合规性检查](src/qualification.py)后，[组合世界](src/composition.py)调用本地 HighwayEnv 执行道路、车辆运动和碰撞检测。自车由被测 ADS 控制，背景车依据可见历史决定何时从参考跟踪转入自主响应。

## 实现与实验入口

`src/` 包含交通执行与控制器，`highD/`、`exid_ind/` 和 `rounD/` 提供各路网的标定或执行逻辑。`comparison/` 组织跨域对照。查找结果时从[交通世界汇总](../results/hierarchical_world_model/dataset_comparison/)进入，各域证据按数据集原名存放。

| 子目录 / 文件 | 内容 | 入口 / 产物 |
| --- | --- | --- |
| [config.yaml](config.yaml) | `highD` 世界、跟踪与交接默认配置 | [highD 配置](config.yaml) |
| [src/](src/) | 共享 `core/` 与 `highD` 跟踪、交接、`stochastic_drivers/`、`npc_experiments/`、`evaluation/` | [跟踪](src/tracking.py) · [接管](src/takeover.py) · [自主交通](src/npc_experiments/road.py) |
| [highD/](highD/) | `highD` 误差轨迹／驾驶模型／桥接标定、事实回归与受控干预脚本 | [受控干预](highD/evaluate_bridge_interventions.py) |
| [exid_ind/](exid_ind/) | `exiD` 与 `inD` 共用 Lanelet2 执行层、走廊预检、NPC 标定、评价与准入 | [参数配置](exid_ind/configs.yaml) · [匝道与交叉口执行](exid_ind/curved_world.py) · [走廊预检](exid_ind/curved_support.py) |
| [rounD/](rounD/) | `rounD` 环岛路由世界、标定、交接、事实／受控评价与准入 | [rounD 世界](rounD/world.py) · [rounD 结果](../results/hierarchical_world_model/rounD/README.md) |
| [comparison/](comparison/) | 四域移交判据与接管效果 | [共形移交](comparison/conformal_evaluation.py) · [强制接管](comparison/style_evaluation.py) · [自然首次接管](comparison/style_benchmark_b.py) · [四域汇总](comparison/style_consolidate.py) |
| [tests/](tests/) | 跟踪、交接、随机性、道路走廊与包布局单元测试 | [布局与几何](tests/test_layout_and_geometry.py) · [配对干预](tests/test_paired_interventions.py) · [响应样本](tests/test_stochastic_drivers.py) |

| 任务 | 命令或入口（项目根目录 `tread` 环境） |
| --- | --- |
| `highD` 误差轨迹、驾驶模型与桥接标定 | [经验误差轨迹](highD/calibrate_error_trajectories.py) · [驾驶模型](highD/calibrate_drivers.py)。标定会更新模型资产 |
| `exiD`、`inD` 标定、评价与准入 | `python -m hierarchical_world_model.exid_ind exiD --help` / `inD --help`（`calibrate_npc`、`evaluate`、`qualify`） |
| `rounD` 闭环评价与交接验证 | [世界评价](rounD/world_evaluation.py) · [交接验证](rounD/causal_response_validation.py) |
| 微观交通仿真图 | [六张主图和补充证据](../figures/README.md#微观交通仿真图索引)按实验问题组织，各主图有独立重绘入口。运行 [`python -m hierarchical_world_model.comparison.conformal_style_figures`](comparison/conformal_style_figures.py) 重绘首轮预测时长、风格后验与交接连续性三张补充图。 |
| 单元测试 | `python -m pytest -q hierarchical_world_model/tests` |

短时事实回归检验参考保持（120 s 自主层仅作辅助诊断），受控刺激按机动与可见邻车上下文分层报告。误差轨迹与驾驶参数仅用 Train 拟合，交接在 Train／Val 标定。[共享录像划分](../natural_dataset/highD/prepared/README.md#数据分配) · [情境评价](../results/hierarchical_world_model/highD/evidence/interaction/README.md) · [事实参考保持](../results/hierarchical_world_model/dataset_comparison/factual_reference_preservation.csv) · [图件与源表](../results/hierarchical_world_model/highD/evidence/figures/README.md)

highD 的[纵向响应数据](src/stochastic_drivers/response_data.py)按录像提取并汇总到[共享缓存](../natural_dataset/highD/prepared/README.md#文件结构)。冻结模型推理可直接加载现有参数。重新标定前需核对数据提取定义与录像划分，当前提取定义摘要和旧缓存不一致。

## 交接判据与信息边界

自车（槽位 0）由 ADS 控制，邻车（槽位 1 起）在移交前跟踪标称参考轨迹。在线判据只能使用截至当前帧的观测、道路几何、预先生成的参考轨迹和已释放的随机量。固定参考轨迹与公共随机数后，可见历史相同的两个分支应作出相同的移交决定。ADS 的未来动作、真实轨迹与结局均不可见。

### 四域闭环使用的移交与接管模型

[双尺度预测器](src/deepening_models.py)在 Train 内按录像分开拟合与早停，在 Val 校准曲率分层的定向共形下界。[两跳移交](comparison/deepening_final.py)先判断自车偏离是否给邻车带来新增约束。已移交邻车实际偏离后，也可触发下一跳。接管时由风格编码器根据可见历史给出驾驶参数，物理控制器执行响应。[覆盖率](../results/hierarchical_world_model/dataset_comparison/handover_deepening/integrated/coverage.csv) · [闭环结果](../results/hierarchical_world_model/dataset_comparison/handover_deepening/integrated/benchmark_b.csv)

[外部对照](comparison/deepening_external.py)与[分布和排序复核](comparison/deepening_pillars.py)共用每域 500 个强制移交窗口。各域 `style_takeover/forced_switch_roster_test.csv` 固定录像、窗口与移交帧，实录特征统一保存在 `handover_deepening/external_npc/bench_a_gt_features.npz`。运行 [`python -m hierarchical_world_model.comparison.deepening_figures`](comparison/deepening_figures.py) 从汇总表重绘预测与传播消融、外部控制器对照、行为分布差异、四域阶梯响应四张补充图。

训练和逐窗复核依赖本地录像缓存。exiD、inD 使用各域 `slots/recordings/`，通过[槽位提取](../process_dataset/exid_ind/curved_slots.py)生成并与 `slots/windows.csv` 核对。rounD 使用 `execution/recordings/`，通过[事件提取](../process_dataset/rounD/events.py)生成并与[事件表](../results/evt/rounD/events.csv)核对。重建时先在独立目录验证原始输入摘要、录像划分和窗口顺序，保留已有封存文件。

复查历史回放中接缝修复和仍有驶离的案例，可按 `window_id` 与 `frame` 读取 [exiD](../results/ads/exiD/README.md) 和 [inD](../results/ads/inD/README.md) 的逐帧表。

**highD 参考轨迹**　[强制移交](comparison/style_evaluation.py)直接使用观测窗口构造参考。重跑早期分叉和事实回放分别需要 `results/hierarchical_world_model/highD/diffusion_plans/{val,test}/positions.npz`。当前缺少这两份原始模型输出。曾存的 Val 副本有 13,133 个场景，编号和邻车坐标均与实录数据逐字节相同，已移除。[读取入口](src/evaluation/bridge.py)核对场景顺序、形状和数值，拒收实录坐标副本，并要求 Test 匹配[冻结摘要](../results/hierarchical_world_model/highD/evidence/reference/frozen_assets.json)。重做早期跟踪误差标定另需 Train 参考，现有误差库仍可用于推理。

### 首轮单跳移交与接管实验

1. [路线 Frenet 预测器](src/frenet_conformal.py)用本域 Train 拟合，在 Val 校准单边定向共形分位数。在线仅预测自车，将未来 1.6 s 内的净距下界和标称分支对照，同时检查跟驰压力与通道释放。[移交门控结果](../results/hierarchical_world_model/dataset_comparison/conformal_handover/blind_gates.csv)
2. [变分因果风格编码器](src/style_encoder.py)读取移交前至多 1.8 s 的邻车历史，为[物理控制器](src/style_autonomous.py)提供驾驶参数。缺少社会交互证据时，让行参数的后验保持先验。[接管门控结果](../results/hierarchical_world_model/dataset_comparison/style_takeover/four_domain_gates.csv)

[强制接管续演](../results/hierarchical_world_model/dataset_comparison/style_takeover/benchmark_a_4domain.csv)衡量给定前缀后的轨迹误差，[自然首次移交](../results/hierarchical_world_model/dataset_comparison/style_takeover/benchmark_b_seams_4domain.csv)衡量闭环接管处的连续性。先导验证保留[验证汇总](../results/hierarchical_world_model/dataset_comparison/style_takeover_pilot/benchmark_a_val.csv)，测试窗口和原始名单保存在各域 `style_takeover/`。适用范围与未通过项见[实验记录](../doc/EXPERIMENTS.md)。

[接管汇总](comparison/style_consolidate.py)读取各域源表。[自然首次移交复核](comparison/style_benchmark_b.py)按场景身份 `instance` 将 `style_takeover/*_benchmark_b.csv.gz` 中的完整场景与 `*_handover_events.csv` 中的逐事件连续性数据配对。无移交的场景只在前表出现。

首轮[共形移交](comparison/conformal_evaluation.py)的逐策略明细保存在各域本地 `conformal_handover/<planner>.csv.gz`。空间负对照见[跨域统计](../results/hierarchical_world_model/dataset_comparison/conformal_handover/spatial.csv)，本地 `conformal_handover/spatial.csv.gz` 仅见于 exiD、rounD 和 inD。

**冻结复核范围**　`identity_audit` 核对冻结规则、录像划分、预测器、校准数据和共形计算代码后，读取各域首轮共形目录下的 `val_*_identity.npz`。可运行 `python -m pytest -q hierarchical_world_model/tests/test_conformal_handover.py::test_frozen_val_identity_replay` 与四域[恒等检查](../results/hierarchical_world_model/dataset_comparison/conformal_handover/identity.csv)逐域比对。保留原协议、[覆盖率结果](../results/hierarchical_world_model/dataset_comparison/conformal_handover/coverage.csv)、抽样索引、车对身份及复核所需的轨迹和尺寸。首轮全量 Val、Test 评分已清理。若按原提交重新生成全量 Val 评分，在新工作区执行 `python -m hierarchical_world_model.comparison.conformal_evaluation identity_inputs highD` 提取复核输入，其他域替换末尾域名。该命令拒绝覆盖已有文件。当前论文取数见[深化联合验证](../results/hierarchical_world_model/dataset_comparison/handover_deepening/integrated/)。

### 冻结 16 对经验误差移交基线

`highD` 的 `HierarchicalWorldSampler.create_world(..., controller="auto")` 默认创建 [TakeoverController](src/takeover.py)。以下判据用于复核这套[历史基线](../results/hierarchical_world_model/highD/bridge/README.md)。

令 $h_{ij}^{k}(t)$ 表示给车辆 $i,j$ 的短时预测分别叠加第 $k$ 对完整误差轨迹后，是否出现有方向性的交互约束。以 highD 几何分支为例，取 37 个 0.04 s 步，只要某一步满足作用方向且两车旋转矩形相交就记一次。整段只计一票，避免将持续多帧的冲突重复计数。令 $s_{ij}=K^{-1}\sum_k h_{ij}^{k}$。highD 的简化判据为

$$
G_i(t)=\mathbf{1}\{\max_j s_{ij}(t)\ge 1/16\ \lor\ I_i(t)\ge 1\},\qquad
\tau_i=\inf\{t:G_i(t)=1\},\qquad H_i(t)=\mathbf{1}\{t\ge\tau_i\}.
$$

$I_i$ 为归一化跟驰压力和约束释放信号的最大值。车辆进入自主控制后沿用当前状态继续积分，交接、动作变化和越界或碰撞分别记录。其余三个数据集按道路几何比较实际状态外推和原计划，在相同误差对下识别新增约束。exiD、inD 还考虑冲突区先后次序和通道释放，rounD 单列汇入等信号。[highD 几何分支](src/plan_applicability.py) · [交接与锁存](src/takeover.py) · [exiD 和 inD](exid_ind/curved_world.py) · [rounD](rounD/world.py)

### 经验误差配对与提前停止诊断

highD 以 Train 整段带符号的位置和航向误差划分 8 组，每组 32 个带频数权重的代表。两车配对枚举有 1,024 种组合。冻结基线用固定种子的二维 Sobol 点分别经两组权重的逆累积分布挑出 16 对。$16=2^4$ 符合 [Sobol 序列的平衡采样条件](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.qmc.Sobol.html)。其余三个数据集取 16 个经验分位代表并固定置换配对。16 决定抽样成本和单票分辨率，无法推出统计最优，也不能把一票解释为 6.25% 的真实碰撞概率。检验样本数时保持阈值 1/16 不动，另记任意一票触发的结果，避免同时改变两个因素。


## 四域同前缀分叉

[受控分叉脚本](comparison/branches.py)在四域 Val 上只改变自车指令，使用冻结模型、相同的标称参考轨迹和公共随机数。各域运行 `python -m hierarchical_world_model.comparison.branches highD`，把最后一个参数换为相应域名。下表链接指向各域的 `branches/`，每个目录的 `roster.csv` 与 `strata.csv` 记录预抽窗口和空层，`actors.csv` 保留逐车时刻，`by_context.csv` 按机动和上下文汇总，`windows.csv` 保留接触及越界，`response.csv` 汇总各组车次。

**抽样与干预**　种子为 20260926。highD 打乱完整 Val 候选，其余三个数据集各取打乱后的前 512 个候选。按日志第 25 帧自车朝向，纵向 ±60 m 内以横向 0、±3.5 m 为中心、半宽 1.8 m 分带。无可见同带前车时加速，跟驰时制动，邻带有后车时向该侧切入，同带有后车且目标带无可见后车时做通道释放。每窗仅取一个脚本，每个机动与邻车组合最多 3 窗。遗漏、未入场或可见性不明的上下文优先标未知。局部方向带只用于脚本分层，曲路上无法保证对应合法邻道，也不保证实际换道完成。样本不估计自然发生率。

**对照与时间**　日志仅提供原观测的可见性、速度和间距。全程参考轨迹跟踪、全程自主背景交通和冻结 16 对经验误差移交基线各做一对 149 步物理仿真。第 25 步开始施加刺激，核对 0 至 25 帧状态与在场标记及此前 25 步动作、控制归属、接触和越界。121 窗的 363 对全部逐项相同。基线或刺激分支首次接触即截断响应统计，未触发、接触与越界的窗口均保留。

以 NPC 朝向为坐标轴，任一分支中纵向距离小于 50 m、横向距离小于两车半宽之和加 1 m 时，若纵向、横向或闭合速度跨分支差超过 0.5 m、0.25 m 或 0.5 m/s，记录局部变化。首次额外交接指刺激分支已自主而基线仍跟踪。加速度差超过 0.2 m/s² 或第二控制分量差超过 0.01 时单列动作检出。逐车时刻为零起算的帧号，每帧 0.04 s，空值表示未检出。各时刻独立测量，不能把相减结果解释为人类反应时间。

| 经验误差移交基线 | 窗 | 局部变化车次 | 其中额外交接／动作检出 | 远车／补充分离车次 | 其他额外交接 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [highD](../results/hierarchical_world_model/highD/branches/response.csv) | 31 | 41 | 6／6 | 10／8 | 0 |
| [exiD](../results/hierarchical_world_model/exiD/branches/response.csv) | 36 | 53 | 9／9 | 3／36 | 2 |
| [rounD](../results/hierarchical_world_model/rounD/branches/response.csv) | 36 | 46 | 5／5 | 0／16 | 1 |
| [inD](../results/hierarchical_world_model/inD/branches/response.csv) | 18 | 14 | 3／4 | 0／4 | 1 |

两分支共同可见期间始终超过 60 m 的 13 车次，以及其余共同可见至少 25 帧、始终相距超过 20 m 且从未进入局部带的 64 车次，均无额外交接或动作检出。rounD 和 inD 缺少超过 60 m 的远车，不能据此推定这两域远车误触发率为零。23 次局部额外交接中 4 次早于上述变化阈值，另有 4 次额外交接从未达到阈值。这一事后几何量没有覆盖全部触发依据，不把这些案例判作已解释的局部响应。

**动力学与异常**　对连续在场的刺激分支 NPC，用单步位移长度和步前速度乘以 0.04 s 的绝对差检查位置跳变。发生控制权移交时，最大位移残差在 highD 为 0.000393 m，在其余三个数据集均小于 3×10⁻¹⁴ m。交接步速度差折算的最大绝对加速度为 7.00 m/s²。全部连续步计入时 highD 达 8.00009 m/s²。该指标不检验横向操纵合理性。

| 经验误差移交基线 | 任意车对接触（基线→刺激） | 自车越界（基线→刺激） | NPC 越界（基线→刺激） | 刺激分支接触前或同一步已出现越界 |
| --- | ---: | ---: | ---: | ---: |
| [highD](../results/hierarchical_world_model/highD/branches/windows.csv) | 0 → 5 | 0 → 4 | 3 → 4 | 0 |
| [exiD](../results/hierarchical_world_model/exiD/branches/windows.csv) | 3 → 3 | 3 → 8 | 5 → 5 | 1 |
| [rounD](../results/hierarchical_world_model/rounD/branches/windows.csv) | 3 → 3 | 7 → 8 | 2 → 2 | 0 |
| [inD](../results/hierarchical_world_model/inD/branches/windows.csv) | 1 → 2 | 9 → 10 | 5 → 5 | 2 |

同窗对齐后，highD 新增 5 个接触窗，inD 新增 1 个，其他两域没有新增。inD 的两个接触窗都有车辆在接触前或同一步被标为越界，基线自车在 18 窗中已有 9 窗被标记。exiD 和 inD 各有一次额外交接发生时已有越界标记。表中保留仿真器原始标记，不能排除脚本、道路边界或原参考的影响，接触计数不用于认定 ADS 责任或排序世界质量。

[事实主表](../results/hierarchical_world_model/dataset_comparison/factual_reference_preservation.csv)另按冻结回归口径统计。highD 的 10,151 个唯一 Test 场景中有 9,841 个含 NPC，98 个场景重跑、10,053 个精确复用。该 Test 曾用于开发诊断。始终自主在此口径缺项，仅在[27 窗换道补表](../results/hierarchical_world_model/dataset_comparison/highD_lane_change_supplement.csv)中做三模式对比。

### 经验误差移交与零误差标称配对对照

[配对汇总](../results/hierarchical_world_model/dataset_comparison/nominal.csv)复用原 121 个 Val 窗，保留未触发、接触和越界记录。冻结基线使用 16 对经验误差轨迹，零误差标称配对对照仅将误差置零。每组的无干预分支和脚本分支均运行 149 步，242 对的刺激前状态、移交及动作完全一致。各域 `branches/nominal/shadow.csv.gz` 记录同一可见状态下的两套判据及历史是否一致。影子判据不改变控制，未评估帧留空。

**先定车次与方向。** 在全程参考轨迹跟踪的无干预和脚本两条轨迹上，选第 25 步两车均可见的 NPC。只用每帧当时的速度、位置和朝向，匀速投影 0 至 1.5 s（间隔 0.1 s）。在 NPC 前方 50 m 和两车半宽之和加 1 m 的横向带内，取最小纵向净距，带内无车记 50 m。两分支净距首次相差超过 0.5 m 即登记变化，收紧预期减速，放宽预期加速。此代理只评价可判方向的纵向响应。选取窗口、车次和预期方向时不使用两组的失效、移交或动作信息。缺少入场信息不能当作没有邻车。

**动作与截尾。** 两组共同截止于第 149 步或四条轨迹最早的接触、旋转车框重叠、越界或相关车离场，剔除到达接触的那一步动作，保留截尾车次在分母。首个加速度指令差和实际速度差分折算的加速度差同向且均超过 0.2 m/s² 时记动作。仅计在变化可见时或之后且方向相符的首次动作，提前、反向、未响应与截尾分别列出。下表每格依次列出经验误差基线和零误差对照。无干预 ADE 在共同可见的 NPC 帧上对日志计算窗内均值，再按窗平均。

| 域 | 相关车次 | 方向相符 | 提前 | 反向 | 完整观察无动作 | 变化前截尾 | 变化后无动作截尾 | 无干预 ADE (m) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [highD](../results/hierarchical_world_model/highD/branches/nominal/actors.csv) | 23 | 4／4 | 1／1 | 1／1 | 6／6 | 2／2 | 9／9 | 0.03699／0.03699 |
| [exiD](../results/hierarchical_world_model/exiD/branches/nominal/actors.csv) | 44 | 4／3 | 2／0 | 0／0 | 22／24 | 9／9 | 7／8 | 0.98515／0.98515 |
| [rounD](../results/hierarchical_world_model/rounD/branches/nominal/actors.csv) | 46 | 4／4 | 1／1 | 1／1 | 23／23 | 11／11 | 6／6 | 0.54471／0.54471 |
| [inD](../results/hierarchical_world_model/inD/branches/nominal/actors.csv) | 14 | 1／1 | 0／0 | 1／1 | 2／2 | 6／6 | 4／4 | 0.75134／0.74957 |

两组共同检出 12 次，经验误差基线在 exiD 另检出 1 次。多个车次可来自同一窗口，结果仅供描述。没有预设不劣界值，不由此推断等效、16 组最优或真人反事实效果。两组在交接步的最大位移残差均小于 0.0004 m，最大绝对加速度均为 7.0 m/s²。各域 `dynamics.csv` 保留原动作判据及接触前最大值，`windows.csv` 分列各组接触和越界。额外要求背景车从刺激到窗末可见、两条参考轨迹任意时刻之间最短距离均超过 20 m、两条完整路由中心线间距超过两车半对角线之和且无上述变化。仅 inD 有 1 车次，截止第 51 步未见额外交接，其余域缺少合格分母，无法估计一般背景误触发率。

**交接归因。** 历史汇总记录了 27 次原额外交接，冲突单独触发 14 次、跟驰压力单独触发 8 次、通道释放 1 次、冲突与跟驰同时满足 3 次、冲突伴合流竞争 1 次。exiD 和 inD 无到达次序分支命中。5 次切入中 4 次对应刺激时的目标带后车，另一次为原通道释放。零误差对照在同状态不触发的 12 次中，7 次来自冲突、5 次来自跟驰。其中 11 次的两组历史仍一致，另一次发生在分支状态已出现差异之后。4 次早于原局部阈值的均有预测冲突，其中 2 次依赖经验误差。4 次全程未到原阈值的有 3 次冲突和 1 次跟驰，其中 3 次依赖误差。命中门控并不能排除误触发。

**inD 越界。** [地图逐帧核对](../results/hierarchical_world_model/inD/branches/nominal/ego_exits.csv)用原车框、道路多边形和出口规则重算，记录状态帧号（执行步号加一，初态为 0）。10 窗的自车状态至首次越界均与全程参考轨迹跟踪脚本分支逐值一致。4 窗在初态即越界，实测日志同样被地图判出界。另 5 窗中性跟踪也越界，其中 4 窗被脚本提前、1 窗时刻不变，这 5 窗有 3 窗实测轨迹全程合法。仅 1 窗由脚本新增。两起接触均发生在初态已越界的窗口。保留这些异常，不将其归因于 NPC 交接。
