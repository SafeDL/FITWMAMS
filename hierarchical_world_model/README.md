# 分层交通世界

Flow 生成场景结构、初态和位置结点，Diffusion 据此生成背景车软计划。交通世界先校验初态、参考和背景跟踪的可执行性，再运行约 6 秒的闭环。初态越界或重叠属于场景无效。仿真实际调用本地 HighwayEnv 的道路、车辆与碰撞工具，跟踪、交接和 NPC 控制由工程实现。[组合世界](src/composition.py) · [生成准入](src/qualification.py) · [后端核验](../results/hierarchical_world_model/highD/bridge/README.md)

## 跟踪与接管

highD 的跟踪器按参考速度、加速度和偏航率计算前馈，再用实际位置、速度和航向反馈。桥接预测未来约 1.5 秒，利用 16 组完整经验误差轨迹检验占用冲突。未接管车辆可使用自己的剩余参考，ADS 和已接管车辆用当前与历史状态外推。highD 冲突支持门限为 `1/16`，跟驰条件变化、通道释放与参考到期单独记理由。[跟踪实现](src/tracking.py) · [计划适用性](src/plan_applicability.py) · [接管控制](src/takeover.py)

每辆背景车最多接管一次。自主层继承历史、驾驶参数、随机状态和已开始的机动。exiD 和 inD 共用 Lanelet2 执行层，各自标定驾驶模型和 16 组误差轨迹。inD 的走廊预检使用 14 个未来物理步，增加车长 0.02 m 和车宽 0.04 m 检查近界控制，实际道路合法性按真实车框判断。rounD 使用环岛路由和本域交接条件。[曲域执行](src/curved_world.py) · [走廊预检](src/curved_support.py) · [rounD 世界](rounD/world.py)

## 运行入口

在项目根目录使用 `tread`。highD 重新标定时依次运行以下入口。误差轨迹和驾驶参数用 Train 拟合，交接在 Train／Val 标定与选择。[highD 配置](config.yaml) · [共享录像划分](../natural_dataset/highD/prepared/README.md#数据分配)

```bash
python -m hierarchical_world_model.highD.calibrate_error_trajectories
python -m hierarchical_world_model.highD.calibrate_drivers
python -m hierarchical_world_model.highD.calibrate_bridge
```

| 任务 | 入口 |
| --- | --- |
| highD 事实回归、受控干预与回放 | [事实评价](highD/evaluate_bridge.py) · [受控干预](highD/evaluate_bridge_interventions.py) · [GIF](highD/render_bridge_playbacks.py) |
| highD 冻结情境复核 | `python -m hierarchical_world_model.highD.verify_contextual_traffic_response` |
| highD 机动承接复核 | `python -m hierarchical_world_model.highD.audit_maneuver_completion verify` |
| exiD、inD 标定、评价与准入 | `python -m hierarchical_world_model.exiD --help`、`python -m hierarchical_world_model.inD --help` |
| rounD 闭环评价 | [评价](rounD/world_evaluation.py) · [交接验证](rounD/causal_response_validation.py) |
| 四域事实保持与空间负对照 | `python -m hierarchical_world_model.src.plot_topology_evidence` |

`HierarchicalWorldSampler.create_world(..., controller="auto")` 与 ADS 工厂使用同一发布资产，`controller=None` 执行纯跟踪。自主交通统计入口在 `src/npc_experiments/road_evaluation.py`。地图标注、几何敏感性和事实回放归因位于回放评价模块。[自主交通执行](src/npc_experiments/road_evaluation.py) · [回放评价](src/evaluation/replay/)

## 评价口径

短时事实回归检验参考保持，120 秒自主层分布用于辅助诊断。受控刺激按机动与可见邻车上下文比较交接范围、时机、动作、通行与接触。源数据缺少人为更改 ADS 行为后的人类反事实观测，受控结果按机制实验报告。[情境评价](../results/hierarchical_world_model/highD/evidence/interaction/README.md) · [事实参考保持](../results/hierarchical_world_model/dataset_comparison/factual_reference_preservation.csv) · [图件与源表](../results/hierarchical_world_model/highD/evidence/figures/README.md)
