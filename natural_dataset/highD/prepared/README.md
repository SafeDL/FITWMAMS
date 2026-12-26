# highD 场景条件、时序与驾驶行为数据

本目录保存由 highD 原始数据 `../data/` 提取的场景条件、时序缓存和驾驶行为观测。Flow、Diffusion、交通世界和 ADS 按各自协议读取这份[共享数据](../../README.md)。

## 文件结构

| 保留内容 | 当前用途 |
| --- | --- |
| `scenario_conditions/` | Flow 训练条件，以及与 Diffusion／世界模型对齐的场景身份、初始状态、车辆尺寸和位置结点。 |
| `sequence_cache/` | Diffusion 训练、世界模型自然 Test、IDM 诊断及 ADS 使用的状态、有效性、动作、地图和车辆尺寸。 |
| `driver_behavior/recordings/NN.npz` | 全部 60 段录像提取的跟驰、自由驾驶和换道机会；用于 IDM 人群、MOBIL 与条件行为评测。 |
| `driver_behavior/interaction_response/` | `recordings/NN.npz` 保存纵向响应样本，`manifest.json` 的 `recordings` 汇总 60 段录像的划分与计数。 |
| `driver_behavior/` 顶层文件 | Train／Val／Test 汇总事件与完整换道轨迹、道路初态、数据清单、覆盖及标签协议。 |

场景条件与时序包含 96,055 个片段，按 `segment_id` 一一对应。42／9／9 段录像对应 72,771／13,133／10,151 个 Train／Val／Test 片段，其中 EVT 尾部共 2,964 条。时序中的历史前缀属于当前数组索引契约，不能直接裁剪。

[响应数据提取](../../../hierarchical_world_model/src/stochastic_drivers/response_data.py)在准备过程中使用逐录像 JSON 续跑。程序核对录像编号、划分和样本数，成功写入汇总清单后移除临时 JSON。重新标定会校验提取定义，当前源码与旧清单的定义摘要不同，需在独立目录重新准备数据，保留原缓存供冻结模型使用。

## 数据分配

全部合格片段是自然驾驶事件母集，尾部和非尾部是其中互斥的风险分层；自然总体包含两者。事件风险标签不直接充当参与车辆的行为标签，同一训练片段可以被多个组件复用。

| 组件 | 拟合或标定资料 | 其他资料的用途 |
| --- | --- | --- |
| EVT 与事件库 | 全部 96,055 个合格自然事件 | 固定风险定义、尾部阈值和事件身份 |
| 长尾 Flow | 全部 2,964 个尾部事件 | 最终资产拟合完整尾部，包含源资料的 Test 事件 |
| 自然 Flow | Train＋Val 的全部 85,904 个事件，包含其中 2,634 个尾部 | 源 Test 不参与拟合、掩码／尺寸支持及标准化 |
| Diffusion | 全部 72,771 个 Train 片段，包含其中 2,194 个尾部 | Val 选择权重，Test 评价；条件和残差标准化仅使用 Train |
| NPC 行为模型 | Train 原录像中的合格跟驰、自由驾驶、换道和响应观测 | Val 选参，Test 评价；不按事件尾部标签剔除行为 |
| 交互误差库与计划适用性 | Train 误差和评分尺度 | Val 校准门限，Test 评价 |

`scenario_conditions/dataset.npz` 的 `recording_id` 和 `split_index` 是录像划分的统一来源。NPC 提取器从这里读取划分，行为缓存及发布的 MOBIL 参数须与其一致。NPC 的观测样本来自完整原录像，不要求与七车事件窗口一一对应。

共享 NPZ 中的 `features_normalized` 和 `trajectory_constraint_normalized` 使用全部尾部拟合的 Flow 坐标。它们不是所有模块通用的标准化输入：自然 Flow 按 Train＋Val 重算统计，Diffusion 从物理量计算自己的 Train 统计。

事件库中的 `evt_tail` 是完整尾部标签；`normal_selected` 是从自然总体抽取的对照，包含尾部；`evt_selected` 是按录像预算选择的尾部子集。这两个对照标记均不能替代完整尾部训练标签。非尾部对照应明确使用 `evt_tail == False` 并单独命名。

[数据用途审计](data_usage_audit.json)记录了当时的录像划分及两类 Flow、Diffusion 的标准化统计核对结果。原审计脚本已移除。核对数据生成过程可查阅 [Flow 条件数据](../../../normalizing_flow/highD/data.py)与 [Diffusion 数据读取](../../../diffusion/highD/data.py)。源录像划分与 ADS 生成实例的用途分别管理。

有效车辆保留实际长宽；缺失槽位尺寸在条件数据中为零，在时序缓存中为 4.8 m × 1.8 m 占位，读取时必须结合有效性标记。`driver_behavior/manifest.json` 与 `driver_behavior/interaction_response/manifest.json` 还用于冻结模型的数据身份校验，应保留原文件及时间戳。

场景条件与时序来自 `results/evt/highD/natural_segments.csv`，生成入口见 [process_dataset](../../../process_dataset/README.md)。NPC 数据直接来自完整 highD 原录像，由 [驾驶行为提取](../../../hierarchical_world_model/src/stochastic_drivers/raw_data.py)与[响应数据提取](../../../hierarchical_world_model/src/stochastic_drivers/response_data.py)生成。三个划分完整汇总后保留各录像的 `NN.npz`。

误差库重标定会从原始录像和冻结 Train 计划重建中间窗口，临时保存到 `results/hierarchical_world_model/highD/bridge/.cache/error_trajectories/`，模型和报告成功写入后清理。日常仿真使用发布的经验误差库，不需要这些全量临时窗口。
