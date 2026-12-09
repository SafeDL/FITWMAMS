# highway-env 仿真后端使用核查

2026-11-13。本工程真实使用本地 highway-env 1.11 的道路、车辆和碰撞工具链，并在其上实现参考跟踪、选择性交接、校准 NPC 与统一的 NPC 运动学。适合描述为“基于 highway-env 的定制交通仿真后端”。

## 实际调用链

| 执行路径 | 本工程入口 | highway-env 的实际职责 |
| --- | --- | --- |
| 事实／干预短时评价 | `logged_traffic_rollout → HighwayEnvClosedLoopWorld → HighwayEnvTraffic.step` | `RoadNetwork`／`StraightLane` 建路；`Road.step(0.04)` 推进每辆车并调用上游碰撞处理 |
| 120 s 自主道路 | `npc_experiments/frozen_road.py → simulate_frozen_road → Road.step` | 同一上游道路与车辆基类；项目管理真实来源的入场需求、队列、历史及驾驶人状态 |
| ADS 闭环 | `FrozenWorldFactory → HighwayEnvClosedLoopWorld`，外层为项目的 Gymnasium 环境 | 按 ADS 实际动作推进世界，返回实际状态与安全事件；不运行默认 `highway-v0` 的奖励、观察和终止逻辑 |
| 可选 IDM 自车 | `HighwayEnvTraffic.reset(idm_config=...)` | 直接实例化上游 `IDMVehicle` 并调用其决策与自行车运动学 |

项目 NPC 的跟驰、换道与随机残差来自校准策略，不能写成“所有 NPC 都使用上游默认 IDM”。推进行为前已提交外部动作，随后调用 `Road.step`；没有再调用 `Road.act` 覆盖这些动作。参考用于计算控制，执行中没有用日志坐标覆盖实际状态。

NPC 与外控自车的 `Vehicle.step` 由 `UnicycleDynamicsVehicleMixin` 扩展为 `[加速度, 偏航率]` 的运动学积分，处理停止时刻、速度上限和撞击状态。参考跟踪与交接后自主 NPC 共用这一实现；向量化参考检查使用对应的 `KinematicTrafficDynamics`。可选上游 IDM 自车仍采用原自行车模型，因此“统一动力学”准确指 NPC 两种控制模式及其检查的一致性，不能扩展成全部基线车辆完全同一模型。

道路与车道来自场景几何，车长／车宽按参与者设定。碰撞使用上游 `handle_collisions`；越界由项目 `SceneGeometry` 按旋转车身占用判断。即时矩形接触对与后台预测撞击／`crashed` 标记分别记录，不能混作同一几何标签。

## 运行核查

[backend_verification.json](backend_verification.json) 记录实际导入路径、版本、六个关键类的源文件 SHA256 和三次单步检查：

- 实际导入均来自工程的 `HighwayEnv/highway_env/`，不是仅安装但未使用的包。
- 自由运动、初始重叠、IDM 自车三种检查各调用一次上游 `Road.step(0.04)` 和一次两车碰撞处理；自由运动的位置与速度符合指定加速度，重叠场景触发真实后台碰撞标记。
- 受控拓扑原始 147 对轨迹的两个成员均记录 149 次真实道路步进；只读复核见该实验的 [validation.json](../evidence/interaction/validation.json)。

三次单步检查是实现审计，不计入论文实验量；没有新增 ADS 科学实验或改变冻结策略。相关回归测试保存在 [世界模型测试](../../../../hierarchical_world_model/tests) 和 [ADS 接口测试](../../../../ads/tests)。

该用法使用 highway-env 的可组合道路和车辆接口，项目扩展负责自己的研究问题。官方文档分别说明了 [Road 结构与步进](https://highway-env.farama.org/dynamics/road/road/)、[默认自行车运动学](https://highway-env.farama.org/dynamics/vehicle/kinematics/)及[环境扩展接口](https://highway-env.farama.org/make_your_own/)。本项目外层直接封装 Gymnasium，并非照搬官方 `AbstractEnv` 示例；后端复用成立，但不能据此宣称已验证人类驾驶真实性或车辆高保真动力学。
