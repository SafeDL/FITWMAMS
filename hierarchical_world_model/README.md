# 交通世界模型

原始标注复核、OpenDRIVE 对照、地图几何敏感性核查和人类回放归因图重绘集中在 [src/evaluation/replay](src/evaluation/replay/)。[四域闭环结果](../results/ads/dataset_comparison/README.md)

`python -m hierarchical_world_model.src.plot_topology_evidence` 汇合四域冻结事实重建的参考保持图及三个曲域的空间负对照。highD 采用短时 Diffusion 参照同窗对照，其余三域用各自冻结的事实回归规模。图和源表逐域记录协议与分母。[图件](../figures/hierarchical_world_model/dataset_comparison/) · [逐域 ADE](../results/hierarchical_world_model/dataset_comparison/factual_reference_preservation.csv) · [空间负对照计数](../results/hierarchical_world_model/dataset_comparison/spatial_handover_control.csv)

各数据集的标定与回归入口位于同名目录。exiD 和 inD 在各自录像上独立标定 NPC 与 16 组误差轨迹，复用 Lanelet2 跟踪、交接和执行。用 `python -m hierarchical_world_model.exiD --help` 或 `python -m hierarchical_world_model.inD --help` 查看标定、评价和准入阶段。环岛层接收名义参考，检查道路边界和可跟踪性，并执行 NPC 交接。[highD 标定](highD/calibrate_bridge.py) · [rounD 世界](rounD/world.py) · [环岛评价](rounD/world_evaluation.py)

inD 自主 NPC 的走廊预检覆盖未来 14 个 25 Hz 积分步。预检和候选前缀将车长和车宽分别增加 0.02 m 和 0.04 m。若首步无法进入扩展包络，按实际车框选择合法前缀。最终道路合法性始终按实际车框判断。共享执行文件的 SHA-256 随本次改动更新。exiD 继续使用原六个预检时点和实际尺寸，128 个合成状态的控制输出逐位一致，其中 84 个触发原控制修正。exiD 的资产加载校验仅对这两个共享文件接受登记的精确哈希对。[走廊控制](src/curved_support.py) · [执行域绑定](src/curved_world.py) · [源文件哈希登记](../results/storage_migration.json)

执行 Flow／Diffusion 生成的软计划，并在交通条件改变时让 NPC 自主响应：

**Flow 场景条件 → Diffusion 软计划 → 前馈反馈跟踪 → 计划适用性一次接管 → NPC 与 HighwayEnv 执行。**

桥接判断原计划是否需要调整，NPC 决定怎样响应。合理响应后暴露的 ADS 失败应保留；桥接参数不按事故数量选择。

有效性围绕三点组织：无干预时的自然性、参考适用性介入的合理性、介入后行为的合理性。短时事实保持支撑第一点，120 s 自主层分布为辅助证据，严格平稳性不作为设计要求；空间负对照、约束变化下的对象／范围／时机支撑第二点；实际动作、交接连续性、情境行为与完整安全事件支撑第三点。动作变化率和碰撞率均不能单独代表合理性。NPC 无须替 ADS 避免全部失效，也不能通过无限让行使测试失去区分能力。完整结果见[情境评价](../results/hierarchical_world_model/highD/evidence/interaction/README.md)。

执行后端实际使用本地 `HighwayEnv/highway_env` 的 `RoadNetwork`、车道、车辆对象及 `Road.step` 碰撞处理。参考跟踪、切换和自主 NPC 由项目实现，NPC 与外控自车使用扩展的 `[加速度, 偏航率]` 单轮运动学；可选 IDM 自车保留上游自行车模型。ADS 接口封装为 Gymnasium 环境，不是直接运行默认 `highway-v0`。调用链与运行核查见[后端审计](../results/hierarchical_world_model/highD/bridge/README.md)。

NPC 行为资料从完整 highD 原录像提取，使用共享场景数据中的录像划分；Train 拟合、Val 选择和校准、Test 评价。保留尾部事件中的合格行为观测，风险标签不用于剔除正常跟驰、让行或避险响应。完整分配及资产核查见[共享数据说明](../natural_dataset/highD/prepared/README.md#数据分配)。

生成初态按实际车身朝向和固定道路边界投影，之后重新条件采样 K／Diffusion；给定非法初态则在 Diffusion 推理前拒绝。全车初始重叠与越界是环境无效，不计为 ADS 失效。道路执行同样检查旋转后的车身占用。已完成的[修复与实际闭环复测](../results/ads/highD/validation/road_geometry/README.md)与历史世界结果分开保存。

当前准入检查完整生成参考的车身道路占用、速度、纵向加速度及偏航率，并将校准跟踪器放入共享动力学，检查完整背景车轨迹的道路占用、相互分离及后台预测撞击包络，统一实现位于 `src/qualification.py`。包络检查覆盖矩形尚未逐帧重叠、后台却已安排下一步撞击的情况。生成候选可以被拒绝；ADS 场景源持续补采至合格数量，并保留拒绝来源和实际生成成本。跟踪预检不调用被测 ADS，也不筛除未来自车冲突。专家、标签跟踪及成功保持材料另外检查实际完整交通执行。

## 跟踪与接管

跟踪器用 21 帧、0.04 秒步长的三次 Savitzky–Golay 局部多项式求参考速度与加速度。纵向使用加速度前馈和位置、速度反馈；横向使用参考偏航率、航向与位置反馈，两轴频率均为 1 s⁻¹。动作经统一动力学执行。

桥接每步预测未来 1.5 秒。未接管 NPC 使用自己的剩余计划与当前跟踪偏差；ADS 和已响应 NPC 使用实际历史外推。每对车辆配对计算 16 组完整经验误差轨迹，保留单条误差内部的时间与方向关联，不需要 ADS 的未来动作。

| 首次接管理由 | 判断方式 |
| --- | --- |
| 计划占用冲突 | 经验轨迹下发生车身相交；跟驰接管后车，计划换道接管主动进入冲突区域的 NPC。 |
| 跟驰条件变化 | 已建立的近处领车加速，继续本车计划仍使间距明显扩大。 |
| 通道释放 | 原领车实际离开本车通道，而计划尚未开始相应加速或换道。 |
| 参考到期 | 计划耗尽后交给 NPC，单独记录。 |

当前冲突支持度门限是 `1/16`，一组完整预测冲突即可满足该项条件；它不是多数共识或事故概率。两种非碰撞分数按 Train 尺度归一化，共用门限。计划中已有的响应进入预测，无关邻车离开不触发通道释放。

每辆 NPC 最多接管一次，之后自主运行到回合结束。交接保留驾驶特征、实际历史、随机状态和已开始的换道。桥接与 NPC 共用车辆关系：真实领车使用正净间距，并排与切入对象保留有符号相对位置，避免虚假极小跟驰间距。

## 代码入口

| 位置 | 用途 |
| --- | --- |
| `src/composition.py` | Flow／Diffusion 组合与冻结软计划生成 |
| `src/tracking.py`、`src/highway.py`、`src/execution.py` | 跟踪、动力学和 ADS 闭环 |
| `src/plan_applicability.py`、`src/takeover.py`、`src/maneuver_initialization.py` | 预测评分、一次交权与因果机动承接 |
| `src/scene_geometry.py`、`src/motion.py`、`src/error_trajectories.py` | 共享几何、短历史外推和经验误差库 |
| `src/stochastic_drivers/` | NPC 跟驰、换道及原始数据提取 |
| `src/npc_experiments/` | NPC 标定与自主交通评测 |
| `src/evaluation/` | 桥接实验、事实保持、交互指标和机动完成核验 |
| `src/evaluation/response/` | highD 响应协议、行为评分、接管时序、执行核验及汇总 |
| `highD/evaluate_reference_guided_traffic.py` | 冻结资产的独立评价：长期自主交通、事实机动保持与配对干预；不训练、不发布模型 |

自主交通的闭环执行与统计集中在 `src/npc_experiments/road_evaluation.py`；标定和评测分别使用下面的入口。

在项目根目录运行，参数见 [config.yaml](config.yaml)：

```bash
conda activate tread
python hierarchical_world_model/highD/calibrate_error_trajectories.py
python hierarchical_world_model/highD/calibrate_drivers.py
python hierarchical_world_model/highD/calibrate_bridge.py
```

三个入口依次更新完整 Train 经验误差库、纵向响应修正和 Train／Val 门限；IDM 人群、MOBIL、换道模型、生成模型与跟踪器保持冻结。误差窗口暂存在 `bridge/.cache/error_trajectories/`，模型与报告保存成功后清理。

```bash
python hierarchical_world_model/highD/evaluate_bridge.py
python hierarchical_world_model/highD/evaluate_bridge_interventions.py
python hierarchical_world_model/highD/render_bridge_playbacks.py
```

分别评估自然 Test、脚本干预机制和生成配对 GIF。干预实验改变主车实际控制，不能当作真实 ADS 的评测成绩。独立 NPC 交通统计使用 `highD/evaluate_drivers.py`。学习型策略与修复入口见 [ads](../ads/README.md)。

`HierarchicalWorldSampler.create_world(..., controller="auto")` 与 ADS `FrozenWorldFactory` 加载相同发布参数；`controller=None` 执行纯跟踪。所有权、首次理由、机动及 NPC 内部状态均进入诊断和快照。

## 方法与证据

预测冲突后干预回放可参考 [LitSim](https://arxiv.org/abs/2403.04299)，相关车辆的交互响应可参考 [InterSim](https://arxiv.org/abs/2210.14413)。本实现的重点是完整经验轨迹支持的计划适用性，以及车辆关系、机动和状态一致的一次交接。跟踪、IDM 与 MOBIL 是采用的基础方法。

初始冻结组合的独立评价及其证据边界见[事实保持与交互交通演化](../results/hierarchical_world_model/highD/evidence/reference/README.md)。其汇总表保存在 `results/hierarchical_world_model/highD/evidence/reference/`，无用旧执行归档已删除；当前指标所需轨迹单独保留。当前结果、轨迹和复核说明统一从[结果目录](../results/hierarchical_world_model/highD/README.md)进入。

highD 的[机动承接回归](../results/hierarchical_world_model/highD/evidence/regression/README.md)、[真实条件行为与交接时序](../results/hierarchical_world_model/highD/evidence/interaction/behavior_validation/README.md)及[论文图源表](../results/hierarchical_world_model/highD/evidence/figures/README.md)共同支持短时参考保持与情境交互。120 s 自主层图位于 `supporting_diagnostics/long_horizon/`，受控 GIF 位于 `bridge/intervention_playbacks/`。用 `python hierarchical_world_model/highD/plot_current_traffic_evidence.py` 重绘基础 18 张图，用 `python hierarchical_world_model/highD/plot_traffic_validity.py` 重绘分布演变、间距分层和响应时序图。[highD 世界图件](../figures/hierarchical_world_model/highD/)

2026-11-13 已完成的[情境化交互补充](../results/hierarchical_world_model/highD/evidence/interaction/README.md)按自由行驶、跟驰、切入及换道目标车道前后邻车组织。当时新增 294 次受控执行和 42 次重放，复核 329 对既有 highD 干预，生成 4 张情境图。本轮补图没有追加执行。受控拓扑是机制测试，不是新的人类反事实标签。以相关研究的接管比例、进度、碰撞几何和事实保持衡量组件作用，不声称复现 LitSim／InterSim 模型或取得世界模型 SOTA。

```bash
python hierarchical_world_model/highD/evaluate_contextual_traffic_response.py --stage existing
python hierarchical_world_model/highD/plot_contextual_traffic_response.py
```

上述 `--stage existing` 入口核对冻结资产和已保存输入后，只重新汇总 highD 配对轨迹。受控执行的原源码身份保持不变；目录整理后的当前源码不能直接续跑原受控阶段，需按归档说明使用对应冻结源码。绘图入口只读既有轨迹，单独保存源表、图注与图面核查。三个执行模式仍分别为始终跟踪、冻结自主策略、历史承接完整模型；默认发布资产未替换。

共用控制基线、接触截断和配对指标位于 `src/evaluation/traffic.py`，机动承接由 `src/maneuver_initialization.py` 负责。行为评分、接管时序、执行核验及汇总分别对应 `analyze_traffic_response_evidence.py` 的 `behavior`、`handover`、`audit` 和 `summarize` 阶段，直接运行时依次执行四个阶段。运行 `python hierarchical_world_model/highD/audit_maneuver_completion.py verify` 核对机动指标。冻结执行的源码身份按原始快照验证。[图注、绘图源表和渲染校验](../results/hierarchical_world_model/highD/evidence/figures/README.md)
