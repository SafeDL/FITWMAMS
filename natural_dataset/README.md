# 自然驾驶数据集

本目录统一归集工程使用的 RWTH Aachen 25 Hz 无人机自然驾驶轨迹数据集。各数据集的原始轨迹、录像元数据和航拍底图同放在 `<dataset>/data/` 下。原始数据与地图大文件不纳入 Git，也不在工程清理中删除。

highD 的底图沿用发布文件名 `<录像编号>_highway.png`，exiD、rounD 和 inD 沿用 `<录像编号>_background.png`。exiD 的同一底图通过硬链接保留逐录像文件名。底图供轨迹回放和图像坐标范围核查使用，生成的标注图保存在 [`figures/`](../figures/) 下。

| 数据集 | 场景类型 | 录像数 | 地点数 | 采样率 | 总时长（分钟） | 配套内容 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `highD/` | 德国高速直道多车道 | 60 | 6（1–6） | 25 Hz | 999.3 | `data/`、`prepared/` |
| `exiD/` | 高速出入口匝道合流与分流 | 93 | 7（0–6） | 25 Hz | 966.6 | `data/`、`maps/`（`lanelet2/`、`opendrive/`） |
| `inD/` | 城市无信号灯交叉口 | 33 | 4（1–4） | 25 Hz | 589.2 | `data/`、`maps/`（`lanelets/`、`opendrive/`） |
| `rounD/` | 城郊／城市环岛交互 | 24 | 3（0–2） | 25 Hz | 396.5 | `data/`、`maps/`（`lanelets/`、`opendrive/`） |

## 原始数据的使用条件

以下条件随 inD（ika）、exiD（fka）和 rounD（fka）的原始数据发布。引用时按使用的数据集选取其发布方指定的引文。

This dataset is made freely available to academic and non-academic entities for non-commercial purposes such as academic research, teaching or scientific publications. Permission is granted to use the data given that you agree:
* That the dataset comes "AS IS", without express or implied warranty. Although every effort has been made to ensure accuracy, the provider do not accept any responsibility for errors or omissions.
* That you include a reference to the dataset in any work that makes use of the dataset. For research papers, cite our preferred publication as listed on our website; for other media cite our preferred publication as listed on our website or link to the dataset website.
* That you do not distribute this dataset or modified versions. It is permissible to distribute derivative works in as far as they are abstract representations of this dataset (such as models trained on it or additional annotations that do not directly include any of our data) and do not allow to recover the dataset or something similar in character.
* That you may not use the dataset or any derivative work for commercial purposes as, for example, licensing or selling the data, or using the data with a purpose to procure a commercial gain.
* That all rights not expressly granted to you are reserved by us.

## 当前接入状态与数据入口

- **highD（已完成全方法链验证）：** 正式片段提取、风险评分、录像级划分与 EVT 入口见 [process_dataset](../process_dataset/README.md)，配置指向 [process_dataset/highD/config.yaml](../process_dataset/highD/config.yaml)。共用场景条件、时序和驱动行为观测位于 [highD/prepared](highD/prepared/README.md)，其中记录整录像划分和各模型的数据权限。
- **rounD** 已在 Neuweiler 的 22 段录像上完成从源风险筛选到 ADS 修复配对评价的应用。另两处环岛各 1 段录像，保留为跨地点核查资料。实测窗口与地图由 `process_dataset/rounD/` 处理。[环岛任务、源码与范围](../ads/flow_planner/rounD/README.md) · [已完成的结果](../results/ads/rounD/flow_planner/README.md)
- **exiD 和 inD** 已完成跨拓扑整录像留出风险校准，各自完成本域闭环验证。[inD 验证](../results/ads/inD/README.md) · [exiD 验证](../results/ads/exiD/README.md) · [四数据集标定](../results/evt/dataset_comparison/calibration.csv) · [数据处理入口](../process_dataset/README.md)
- **历史冻结清单兼容：** 既有冻结 JSON 中记录的历史路径 `/home/hp/FITWMAMS/highD_dataset/Matlab/data` 保留原始字节不改动，运行时通过 [tools/artifact_paths.py](../tools/artifact_paths.py) 与 [results/storage_migration.json](../results/storage_migration.json) 自动解析至 `natural_dataset/highD/data`。

## highD 与 rounD 的实现入口

| 研究环节 | highD 的现有入口 | rounD 的入口 |
| --- | --- | --- |
| 风险事件、录像划分与尾部拟合 | [highD 配置与预处理](../process_dataset/README.md)、[风险评价](../process_dataset/highD/run_risk_construction.py) | [实测片段、EVT 与槽位风险保留](../process_dataset/rounD/events.py) |
| 条件采样与运动参考 | [Flow](../normalizing_flow/README.md)、[Diffusion](../diffusion/README.md) | [路由条件 Flow](../normalizing_flow/rounD/staged_flow.py)、[曲线残差参考](../diffusion/rounD/reference.py) |
| 闭环交通执行与交接 | [分层世界](../hierarchical_world_model/README.md) | [环岛世界](../hierarchical_world_model/rounD/world.py)、[事实与干预评价](../hierarchical_world_model/rounD/world_evaluation.py) |
| 失效发现、纠正与独立评价 | [ADS 搜索与修复](../ads/README.md) | [等费用搜索](../ads/flow_planner/rounD/observed_search.py)、[纠正训练](../ads/flow_planner/rounD/joint_sequence_refit.py)、[评价](../ads/flow_planner/rounD/independent_evaluate.py) |

highD 是主实验，各方法包直接提供正式运行入口，已有录像、模型和执行清单按这些路径复核。各方法模块在 `rounD/` 维护环岛所需的曲线路由、场景表示、让行行为和实验入口。两个数据集沿同一张任务表查找代码，通用函数继续由所属方法包维护。
