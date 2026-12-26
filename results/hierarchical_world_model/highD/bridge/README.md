# highD 仿真后端与经验误差移交核验

本页记录 [HighwayEnv](../../../../HighwayEnv/README.md) 的实际调用和冻结 16 对经验误差移交基线的数值检查。四域定向共形移交的判据与结果见[分层交通世界](../../../../hierarchical_world_model/README.md#交接判据与信息边界)。

[桥接实现](../../../../hierarchical_world_model/src/evaluation/bridge.py)按场景顺序和坐标检查参考轨迹，拒收用实录坐标代替的模型输出。复核此处的汇总结果可直接读下列报告，重跑早期分叉和事实回放仍需补齐 Val、Test 的模型参考。

## 道路与车辆执行

| 执行场景 | 工程实现 | 上游职责 |
| --- | --- | --- |
| 短时干预 | [受控干预](../../../../hierarchical_world_model/highD/evaluate_bridge_interventions.py)由 [`highway_rollout`](../../../../hierarchical_world_model/src/shared_evaluation.py) 调用 [`HighwayEnvClosedLoopWorld`](../../../../hierarchical_world_model/src/highway.py) | `RoadNetwork` 与 `StraightLane` 建路，`Road.step(0.04)` 推进车辆并处理碰撞 |
| 120 s 自主层诊断 | [`simulate_frozen_road`](../../../../hierarchical_world_model/src/npc_experiments/frozen_road.py) 管理入场需求、队列和驾驶状态 | 复用道路步进与车辆基类 |
| ADS 闭环 | [`FrozenWorldFactory`](../../../../ads/common/world.py) 与 [Gymnasium 环境](../../../../ads/common/environment.py) | 按实际动作推进车辆，返回状态与安全事件 |
| 可选 IDM 自车 | [`HighwayEnvTraffic`](../../../../hierarchical_world_model/src/highway.py) 创建 `IDMVehicle` | 采用上游 IDM 决策与自行车运动学 |

项目 NPC 的跟驰、换道与随机残差来自标定策略。控制器根据标称参考轨迹与当前观测提交动作，随后调用 `Road.step` 积分。实际状态由仿真步进产生。

NPC 与外控自车的 `Vehicle.step` 由 `UnicycleDynamicsVehicleMixin` 扩展为 `[加速度, 偏航率]` 的运动学积分，处理停止时刻、速度上限和撞击状态。参考跟踪与交接后自主 NPC 共用这一实现；向量化参考检查使用对应的 `KinematicTrafficDynamics`。可选上游 IDM 自车仍采用原自行车模型，因此“统一动力学”准确指 NPC 两种控制模式及其检查的一致性，不能扩展成全部基线车辆完全同一模型。

道路与车道来自场景几何，车长／车宽按参与者设定。碰撞使用上游 `handle_collisions`；越界由项目 `SceneGeometry` 按旋转车身占用判断。即时矩形接触对与后台预测撞击／`crashed` 标记分别记录，不能混作同一几何标签。

## 运行核查

[backend_verification.json](backend_verification.json) 记录实际导入路径、版本、六个关键类的源文件摘要和三次单步检查。

- 实际导入来自工程内的 `HighwayEnv/highway_env/`，当时记录的版本为 1.11。
- 自由运动、初始重叠、IDM 自车三种检查各调用一次上游 `Road.step(0.04)` 和一次两车碰撞处理；自由运动的位置与速度符合指定加速度，重叠场景触发真实后台碰撞标记。
- 受控拓扑原始 147 对轨迹的两个成员均记录 149 次真实道路步进；只读复核见该实验的 [validation.json](../evidence/interaction/validation.json)。

三次单步检查是实现审计，不计入论文实验量；没有新增 ADS 科学实验或改变冻结策略。相关回归测试保存在 [世界模型测试](../../../../hierarchical_world_model/tests) 和 [ADS 接口测试](../../../../ads/tests)。

该用法使用 highway-env 的可组合道路和车辆接口，项目扩展负责自己的研究问题。官方文档分别说明了 [Road 结构与步进](https://highway-env.farama.org/dynamics/road/road/)、[默认自行车运动学](https://highway-env.farama.org/dynamics/vehicle/kinematics/)及[环境扩展接口](https://highway-env.farama.org/make_your_own/)。本项目外层直接封装 Gymnasium，并非照搬官方 `AbstractEnv` 示例；后端复用成立，但不能据此宣称已验证人类驾驶真实性或车辆高保真动力学。

## 交接支持度的数值检验

[操作定义](../../../../hierarchical_world_model/README.md#交接判据与信息边界) · [判据核验结果](support_certificate.csv)

本项只检验 highD 未交接 NPC 与自车之间的首次几何判据。对照是两车各自 32 个代表按频数相乘后的全枚举。配对独立是一项计算假设。真实两车预测误差可能相关，经验支持度与事故概率含义不同。

- [Val 初始帧](support_resolution.csv)包含 13,133 窗、33,083 个有效车对，259 对有非零支持度，没有一对达到 1/16。[分录像结果](support_by_recording.csv)
- [受控前缀](support_controlled.csv)取 21 个已有跟踪脚本场景，按每 5 步一个前缀，在终止前且剩余参考至少 37 步时比较。自然条件 0/552、干预条件 26/537 达阈值。4 至 128 组的判定都相同。车对与前缀重复使用场景，不能当成独立试验。冻结 16 组的得分逐车核对了原几何实现。
- [数值边界网格](support_boundary_grid.csv)包括跟驰、前车制动、并入三类解析预测，各用 240 个初始净间距（0.05 至 12 m）和 10 个接近速度（1 至 10 m/s）。它检验积分误差，没有驱动新 ADS 或生成人类反事实标签。固定 Sobol 序列取嵌套前缀，固定门限 1/16。

| 组合数 | 平均支持度绝对误差（百分点） | 漏触发 | 多触发 |
| ---: | ---: | ---: | ---: |
| 4 | 0.349 | 21 | 8 |
| 8 | 0.257 | 0 | 10 |
| 16 | 0.120 | 0 | 10 |
| 32 | 0.080 | 0 | 0 |
| 64 | 0.076 | 0 | 0 |
| 128 | 0.039 | 1 | 3 |

零误差标称配对对照保留相同的预测和几何条件，仅用两车标称参考轨迹检查矩形重叠。相对全枚举判据少触发 76 例，分别为跟驰 27、制动 23、并入 26。该对照只检验加入误差后判定改变了多少，不能当成漏掉了 76 次真实危险，也没有复现外部仿真器。

[提前停止检查](support_certificate.csv)对 7,200 例给出了与全枚举相同的二值结果。按全体算例计算，精查 232,064 个完整轨迹对，平均每例 32.23 对，70 例查到 1,024 对。未计入包络筛选、排序、分批和调度开销。固定 32 对在本网格也无误判，尚无提前停止优于固定 32 对的用时证据。
