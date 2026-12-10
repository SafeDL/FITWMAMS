# 分层交通世界

Flow 生成场景结构、初态与位置结点，Diffusion 生成约 6 s 背景车软计划；分层交通世界先校验初态、参考与背景跟踪可行性，再基于真实调用本地 HighwayEnv 的道路、车辆与碰撞工具运行闭环，并以 16 组完整经验误差轨迹支持短时因果选择性单次交接（`HierarchicalWorldSampler.create_world(..., controller="auto")`）。[组合世界](src/composition.py) · [生成准入](src/qualification.py) · [后端核验](../results/hierarchical_world_model/highD/bridge/README.md)

| 子目录 / 文件 | 内容 | 入口 / 产物 |
| --- | --- | --- |
| [config.yaml](config.yaml) | `highD` 世界、跟踪与交接默认配置 | [highD 配置](config.yaml) |
| [src/](src/) | 共享 `core/` 与 `highD` 跟踪、交接、`stochastic_drivers/`、`npc_experiments/`、`evaluation/` | [跟踪](src/tracking.py) · [接管](src/takeover.py) · [自主交通](src/npc_experiments/road.py) |
| [highD/](highD/) | `highD` 误差轨迹／驾驶模型／桥接标定、事实回归、受控干预与回放脚本 | [事实评价](highD/evaluate_bridge.py) · [受控干预](highD/evaluate_bridge_interventions.py) · [GIF 回放](highD/render_bridge_playbacks.py) |
| [exid_ind/](exid_ind/) | `exiD` 与 `inD` 共用 Lanelet2 执行层、走廊预检、NPC 标定、回放核查、评价与准入 | [参数配置](exid_ind/configs.yaml) · [曲域执行](exid_ind/curved_world.py) · [走廊预检](exid_ind/curved_support.py) · [回放核查](exid_ind/replay/) |
| [rounD/](rounD/) | `rounD` 环岛路由世界、标定、交接、事实／受控评价与准入 | [rounD 世界](rounD/world.py) · [rounD 结果](../results/hierarchical_world_model/rounD/README.md) |
| [comparison/](comparison/) | 四域事实参考保持与空间负对照汇总绘图 | [跨域绘图](comparison/plot_topology_evidence.py) |
| [tests/](tests/) | 跟踪、交接、随机性、曲域走廊与包布局单元测试 | [布局与几何测试](tests/test_layout_and_geometry.py) |

| 任务 | 命令或入口（项目根目录 `tread` 环境） |
| --- | --- |
| `highD` 误差轨迹、驾驶模型与桥接标定 | 依次运行 `python -m hierarchical_world_model.highD.calibrate_error_trajectories`、`calibrate_drivers`、`calibrate_bridge` |
| `highD` 冻结情境与机动承接复核 | `python -m hierarchical_world_model.highD.verify_contextual_traffic_response` · `python -m hierarchical_world_model.highD.audit_maneuver_completion verify` |
| `exiD`、`inD` 标定、评价与准入 | `python -m hierarchical_world_model.exid_ind exiD --help` / `inD --help`（阶段：`calibrate_npc`、`evaluate`、`qualify`） |
| `rounD` 闭环评价与交接验证 | [世界评价](rounD/world_evaluation.py) · [交接验证](rounD/causal_response_validation.py) |
| `rounD` 准入与世界评价重绘 | `python -m hierarchical_world_model.rounD.plot_qualification_and_world` |
| 四域事实保持与空间负对照绘图 | `python -m hierarchical_world_model.comparison.plot_topology_evidence` |
| 单元测试 | `python -m pytest -q hierarchical_world_model/tests` |

短时事实回归检验参考保持（120 s 自主层仅作辅助诊断），受控刺激按机动与可见邻车上下文分层报告。误差轨迹与驾驶参数仅用 Train 拟合，交接在 Train／Val 标定。[共享录像划分](../natural_dataset/highD/prepared/README.md#数据分配) · [情境评价](../results/hierarchical_world_model/highD/evidence/interaction/README.md) · [事实参考保持](../results/hierarchical_world_model/dataset_comparison/factual_reference_preservation.csv) · [图件与源表](../results/hierarchical_world_model/highD/evidence/figures/README.md)
