# 自然驾驶数据预处理与风险事件

四个数据集从这里读取原始录像、划分录像、提取自然交互窗口并标定风险尾部。各域共用旋转安全包络和 POT-EVT。道路和观测条件决定哪些车辆能组成一个有效窗口。下游 Flow、交通世界和 ADS 读取这些窗口或其派生缓存。[原始数据](../natural_dataset/README.md) · [inD 验证](../results/ads/inD/README.md) · [exiD 验证](../results/ads/exiD/README.md)

| 数据集 | 预处理入口 | 数据集特有内容 |
| --- | --- | --- |
| highD | [配置](highD/config.yaml) 和下列 highD 脚本 | 高速直道的行驶方向、换道窗口和六个邻车槽位 |
| exiD | `python -m process_dataset.scripts.calibrate_multi_topology_evt exiD` | [93 段录像、60 m 邻域](exiD/config.yaml)，用 [Lanelet2 车道连通关系](exiD/carriageways.py)排除对面分隔车道上的来车 |
| inD | `python -m process_dataset.scripts.calibrate_multi_topology_evt inD` | [33 段录像、30 m 邻域](inD/config.yaml)，与 exiD 共用机动车窗口提取和整录像留出标定 |
| rounD | `python -m process_dataset.rounD.events` | 从 Neuweiler 的 22 段录像抽取入环、环内、出环窗口，保存路由、参与车辆及其实测帧和进出场时段。[窗口提取](rounD/events.py) · [地图与路由](rounD/road.py) |

inD 和 exiD 共用 Lanelet2 槽位实现。`python -m process_dataset.src.curved_slots inD` 构建 inD 槽位，`python -m normalizing_flow.exiD --help` 显示 exiD 的 Flow 训练参数。各阶段读取所选数据集的配置并写入本域结果目录。[交通世界](../hierarchical_world_model/README.md)

共享的[风险度量](src/safety_envelope_risk.py)在自车航向系中按旋转车框计算安全包络，在平行直道上退化为 highD 的轴对齐公式。exiD、inD 和 rounD 共用[窗口风险聚合与 EVT 标定](src/multi_topology_evt.py)。exiD 与 rounD 共用 [Lanelet2 地图读取](src/geometry.py)，各自解释分隔车道和环岛让行关系。环岛闭环复用预处理所用的路网和窗口定义。[环岛应用](../ads/flow_planner/rounD/README.md)

## highD 数据口径

- 原始数据位于 `natural_dataset/highD/data/`（见 [natural_dataset](../natural_dataset/README.md)）。统一车辆中心坐标和行驶方向，过滤异常帧，保留原生 25 Hz。
- 每片段包含 150 个状态点、149 次转移，跨度 5.96 秒。主车为小汽车，六个背景车槽位在起点确定，有效车辆覆盖完整窗口。
- 换道保留完整过程及至少 1 秒前、2 秒后轨迹；保留实际车身尺寸。
- Train / Val / Test 按录像划分。EVT 在全部自然片段上拟合，`R_SEI` 表示风险排序，不是碰撞概率。具体数量与拟合结果见输出报告。

## 主要入口（highD）

在项目根目录依次运行。预处理脚本读取 `process_dataset/highD/config.yaml`，Flow 准备命令读取 [highD 长尾配置](../normalizing_flow/highD/tail.yaml)。

```bash
conda activate tread
python process_dataset/highD/extract_highd_natural_segments.py
python process_dataset/highD/fit_evt.py
python -m normalizing_flow.highD prepare
python process_dataset/highD/prepare_highd_sequences.py
python process_dataset/highD/build_event_bank.py
```

依次完成片段抽取、EVT 拟合、共享场景条件、时序缓存及事件库。事件库同时导出完整尾部清单 `manifests/evt_tail_all.csv`。已有缓存直接复用，需要重建时为 `prepare_highd_sequences.py` 添加 `--rebuild`。

生成原始轨迹 GIF：`python process_dataset/highD/play_highd_natural_events.py`。这类回放展示测量轨迹，桥接仿真回放由世界模型入口生成。

## 创新点一的独立评估

在项目根目录执行以下入口。独立风险实验包含录像分组 EVT 及随机、TTC、瞬时峰值和峰值加暴露四种筛选方法的源事件测试。[实验协议与结果](../results/evt/highD/risk_validation/README.md)

```bash
python process_dataset/highD/run_risk_construction.py
python process_dataset/highD/audit_risk_construction.py
python process_dataset/highD/plot_risk_construction.py
python process_dataset/highD/audit_highd_data_usage.py
```

后三个入口读取已有结果，分别核对源事件证据、重绘 300 dpi PNG、核查 highD 录像划分及训练统计。

## 整录像跨拓扑标定

`python -m process_dataset.scripts.calibrate_multi_topology_evt exiD` 与 `inD` 读取两套数据的原生 25 Hz 机动车观测。按地点随机划分整录像，每个地点均有留出录像。exiD 使用 Lanelet2 车道关系排除已知位于分隔车道网络的反向来车。`summary` 汇合这两套标定、rounD 回归及 highD 冻结校准，报告五档超越概率和逐录像聚类区间。[标定汇总](../results/evt/dataset_comparison/calibration.csv) · [源交互构成](../results/evt/dataset_comparison/interaction_counts.csv)

exiD、rounD 和 inD 的标定表均写入各自结果目录的 `evt/`。rounD 根据录像划分、窗口编号和路由定位片段，[录像与窗口清单](../results/evt/rounD/recording_inputs.json) 汇总窗口数、尾部保留和地图对齐率。预处理只为录像划分协议计算一次地图哈希。发布结果中已有的原始录像身份记录随原实验保留。

## 输出与测试

- [results/evt/](../results/evt/highD/README.md)：片段与风险数据、EVT 模型、事件清单、诊断图及原始轨迹 GIF。
- [natural_dataset/highD/prepared/](../natural_dataset/highD/prepared/README.md)：供各组件共用的 highD 场景条件、时序缓存及驾驶行为数据。

四域标定总图由 [plot_multi_topology_evt.py](scripts/plot_multi_topology_evt.py) 生成。运行 `python -m process_dataset.scripts.plot_evt_by_topology` 复现各域的留出尾生存曲线和逐录像超越率，以及三个曲域的超额 Q–Q、平均超额和阈值稳定性图。[EVT 图件](../figures/evt/)

验证代码：`pytest -q process_dataset/tests`。
