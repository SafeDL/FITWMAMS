# 场景条件 Flow

各数据集独立拟合三阶段条件分布 $p(M)p(C_0\mid M)p(K\mid C_0,M)$。先采样结构 $M$，再生成初态 $C_0$，按车框与道路几何投影初态后采样位置结点 $K$。[残差 Diffusion](../diffusion/README.md)据此生成邻车标称参考轨迹。

highD 的结构描述六个背景车槽位是否占用，初态含 26 维运动特征，结点记录 2、4、5.96 秒的 36 维位置。匝道、环岛和交叉口还需描述路线、车辆类别与活动时段。长尾 Flow 使用全部合格尾部事件，自然先验 Flow 使用 Train 与 Val 的合格观测并保留尾部。详见[数据用途](../natural_dataset/highD/prepared/README.md#数据分配)。

## 实现与依赖

| 子目录 | 内容 | 入口 / 产物 |
| --- | --- | --- |
| [shared/](shared/) | 跨四域共享的样条／自回归模型构建、条件阶段与基础工具 | [model.py](shared/model.py) · [conditional_stage.py](shared/conditional_stage.py) · [utils.py](shared/utils.py) |
| [highD/](highD/) | highD 长尾与自然 Flow 数据准备、自回归训练、五折评价与冻结复核 | [`__main__.py`](highD/__main__.py) · [scenario.py](highD/scenario.py) · [tail.yaml](highD/tail.yaml) · [natural.yaml](highD/natural.yaml) |
| [exid_ind/](exid_ind/) | `exiD` 与 `inD` 共用的路线条件 Flow、条件编码、相对坐标与证据核查 | [`__main__.py`](exid_ind/__main__.py) · [curved_flow.py](exid_ind/curved_flow.py) |
| [rounD/](rounD/) | 环岛场景三阶段 Flow 与单阶段基线对照 | [staged_flow.py](rounD/staged_flow.py) · [compare_flows.py](rounD/compare_flows.py) · [等参数对照](rounD/parameter_matched_flow.py) |
| [nflows/](nflows/) | 基于 `nflows 0.14` 的本地样条后端，使用项目包内导入 | [flows/](nflows/flows/) · [transforms/](nflows/transforms/) · [neural_networks/](nflows/neural_networks/) |
| [tests/](tests/) | 四个数据集的场景、训练与条件采样测试 | [test_normalizing_flow.py](tests/test_normalizing_flow.py) |

## 运行与核对

在仓库根目录激活 `tread`。highD、exiD 和 inD 的已有权重可用 `verify` 核对，准备、训练和评价会写入对应资产或报告。[highD 结果](../results/normalizing_flow/highD/README.md) · [exiD 结果](../results/normalizing_flow/exiD/) · [rounD 结果](../results/normalizing_flow/rounD/README.md) · [inD 结果](../results/normalizing_flow/inD/)

| 任务 | 命令 |
| --- | --- |
| highD 共享数据准备 | `python -m normalizing_flow.highD prepare` |
| highD 长尾拟合、五折评价与冻结复核 | `python -m normalizing_flow.highD train`、`python -m normalizing_flow.highD evaluate`、`python -m normalizing_flow.highD verify` |
| highD 自然 Flow | `python -m normalizing_flow.highD train-natural` |
| exiD、inD 三阶段 Flow 训练与复核 | `python -m normalizing_flow.exid_ind exiD train`、`python -m normalizing_flow.exid_ind exiD verify`。交叉口使用 `inD` |
| rounD 三阶段 Flow 与单阶段对照 | `python -m normalizing_flow.rounD.staged_flow` · `python -m normalizing_flow.rounD.compare_flows` |
| 单元测试 | `python -m pytest -q normalizing_flow/tests` |

rounD 的[等参数实验](../results/normalizing_flow/rounD/README.md#同母集长尾对照)固定母集、参数量与抽样条件。只复算联合距离区间时调用 `parameter_matched_flow.paired_bootstrap()`。运行整个模块会训练联合模型并写出结果。

highD 运行接口 `DirectScenarioFlow.sample_scenarios()` 生成完整场景，`sample_constraints()` 接收固定初态，`sample_constraints_from_base_randomness()` 接收指定随机输入；发布结果分列原始提案与投影后的合法率。[投影与重测](../results/ads/highD/validation/road_geometry/README.md)
