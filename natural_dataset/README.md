# 自然驾驶数据集

本工程使用四个 25 Hz 无人机自然驾驶轨迹数据集。各域原始 `data/` 与 `maps/` 按上游布局存放在本地，由[忽略规则](../.gitignore)排除。highD 预处理从 [config.yaml](../process_dataset/highD/config.yaml) 读取原始数据路径。

## 目录构成与缓存边界

| 数据集 | 场景与规模 | 目录内容 | 派生缓存位置 |
| --- | --- | --- | --- |
| `highD/` | 德国高速直道多车道，60 段录像 / 6 地点（1–6）/ 999.3 min | `data/`（`NN_highway.png` + CSV，无地图） | [highD/prepared/](highD/prepared/README.md)（场景条件、时序缓存、驾驶行为观测） |
| `exiD/` | 高速出入口匝道合流／分流，93 段录像 / 7 地点（0–6）/ 966.6 min | `data/`（`NN_background.png` 硬链接 + CSV）、`maps/`（`lanelet2/`、`opendrive/`）、`changelog.txt` | `results/{evt,normalizing_flow,diffusion,hierarchical_world_model}/exiD/` |
| `inD/` | 城市无信号灯交叉口，33 段录像 / 4 地点（1–4）/ 589.2 min | `data/`、`maps/`（`lanelets/`、`opendrive/`）、`changes.txt` | `results/{evt,normalizing_flow,diffusion,hierarchical_world_model}/inD/` |
| `rounD/` | 城郊／城市环岛交互，24 段录像 / 3 地点（0–2）/ 396.5 min（Neuweiler 22 段为主实验，另 2 处各 1 段作跨地点核查） | `data/`、`maps/`（`lanelets/`、`opendrive/`）、`changes.txt` | `results/{evt,normalizing_flow,diffusion,hierarchical_world_model}/rounD/` |

- **上游命名保留（受冻结清单约束）：** `exiD/maps/lanelet2/` 与 `inD`/`rounD` 的 `maps/lanelets/` 目录名由 [lanelet_graph.py](../process_dataset/exid_ind/lanelet_graph.py) 统一映射；`inD/maps/*/01_bendplatz_constuction/` 沿用 RWTH 原始目录拼写；`highD` 底图为 `NN_highway.png`（其余三域为 `NN_background.png`）；`exiD` 元信息文件为 `changelog.txt` / `maps/readme.txt`（`inD`/`rounD` 为 `changes.txt` / `maps/README.txt`）。
- **地图实际读取边界：** 代码直接读取 `exiD`、`inD`、`rounD` 的 `.osm`（Lanelet2），以及历史 OpenDRIVE 越界核查曾读取的 `exiD`、`inD` `.xodr`；本地保留所有航拍底图、矢量地图和轨迹。上游随附的 `.fbx`、`.osgb` 三维网格与 `.url` 快捷方式不参与仿真，已从工作区移除。

highD 纵向响应样本按录像存入 NPZ。核对录像编号、划分和样本量时，读取[共享数据](highD/prepared/README.md#文件结构)中的 `interaction_response/manifest.json`。提取和断点续跑见 [response_data.py](../hierarchical_world_model/src/stochastic_drivers/response_data.py)。

## 录像划分与处理入口

按整段录像划分 Train / Val / Test。highD 为 42 / 9 / 9，exiD 为 64 / 14 / 15，rounD 主实验为 15 / 3 / 4，inD 为 21 / 6 / 6。风险标定、场景先验与行为学习的取数权限见[数据隔离约定](../doc/INVARIANTS.md)。[结果索引](../results/README.md)按数据集列出各阶段产物。

| 研究环节 | highD | exiD / inD | rounD |
| --- | --- | --- | --- |
| 风险事件与 EVT | [process_dataset](../process_dataset/README.md) · [run_risk_construction.py](../process_dataset/highD/run_risk_construction.py) | [calibrate_topology_evt.py](../process_dataset/exid_ind/calibrate_topology_evt.py) · [四域标定](../results/evt/dataset_comparison/calibration.csv) | [events.py](../process_dataset/rounD/events.py) |
| 条件采样与扩散参考 | [normalizing_flow](../normalizing_flow/README.md) · [diffusion/highD](../diffusion/highD/) | [curved_conditions.py](../normalizing_flow/exid_ind/curved_conditions.py) · [diffusion/exid_ind](../diffusion/exid_ind/) | [staged_flow.py](../normalizing_flow/rounD/staged_flow.py) · [diffusion/rounD](../diffusion/rounD/reference.py) |
| 分层交通世界与交接 | [hierarchical_world_model](../hierarchical_world_model/README.md) | [exid_ind/](../hierarchical_world_model/exid_ind/)（[curved_world.py](../hierarchical_world_model/exid_ind/curved_world.py)） | [rounD/world.py](../hierarchical_world_model/rounD/world.py) · [world_evaluation.py](../hierarchical_world_model/rounD/world_evaluation.py) |
| ADS 搜索、修复与独立评价 | [ads](../ads/README.md) · [CaRL](../results/ads/highD/carl/repair/README.md) · [Diffusion Planner](../results/ads/highD/diffusion_planner/repair/README.md) | [exiD 结果](../results/ads/exiD/README.md) · [inD 结果](../results/ads/inD/README.md) | [Flow-Planner](../ads/flow_planner/rounD/) · [rounD 结果](../results/ads/rounD/flow_planner/README.md) |

## 原始数据的使用条件

以下条件随 inD（ika）、exiD（fka）和 rounD（fka）的原始数据发布。引用时按使用的数据集选取其发布方指定的引文。

This dataset is made freely available to academic and non-academic entities for non-commercial purposes such as academic research, teaching or scientific publications. Permission is granted to use the data given that you agree:
* That the dataset comes "AS IS", without express or implied warranty. Although every effort has been made to ensure accuracy, the provider do not accept any responsibility for errors or omissions.
* That you include a reference to the dataset in any work that makes use of the dataset. For research papers, cite our preferred publication as listed on our website; for other media cite our preferred publication as listed on our website or link to the dataset website.
* That you do not distribute this dataset or modified versions. It is permissible to distribute derivative works in as far as they are abstract representations of this dataset (such as models trained on it or additional annotations that do not directly include any of our data) and do not allow to recover the dataset or something similar in character.
* That you may not use the dataset or any derivative work for commercial purposes as, for example, licensing or selling the data, or using the data with a purpose to procure a commercial gain.
* That all rights not expressly granted to you are reserved by us.
