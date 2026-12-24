# 场景条件 Flow

各域独立拟合条件分解 $p(M)p(C_0\mid M)p(K\mid C_0,M)$。highD 的 $M$ 是六个背景车槽位占用标记，$C_0$ 含 26 维初速度和相对运动，$K$ 是 2、4、5.96 秒的 36 维位置结点；曲域在结构中加入路线、车辆类别与活动时段，初态和结点使用样条耦合，车身尺寸从对应观测母集的经验支持抽取。长尾 Flow 拟合全部合格尾部事件，自然 Flow 拟合 Train＋Val 合格观测；生成初态按车框与道路几何约束投影后采样结点，并将场景条件交给 Diffusion 构建软计划。[highD 结果](../results/normalizing_flow/highD/README.md) · [rounD 结果](../results/normalizing_flow/rounD/README.md) · [Diffusion](../diffusion/README.md)

| 子目录 | 内容 | 入口 / 产物 |
| --- | --- | --- |
| [shared/](shared/) | 跨四域共享的样条／自回归模型构建、条件阶段与基础工具 | [model.py](shared/model.py) · [conditional_stage.py](shared/conditional_stage.py) · [utils.py](shared/utils.py) |
| [highD/](highD/) | highD 长尾与自然 Flow 数据准备、自回归训练、五折评价与冻结复核 | [__main__.py](highD/__main__.py) · [scenario.py](highD/scenario.py) · [tail.yaml](highD/tail.yaml) · [natural.yaml](highD/natural.yaml) |
| [exid_ind/](exid_ind/) | `exiD` 与 `inD` 共用曲域三阶段 Flow、条件编码、相对坐标与证据核查 | [__main__.py](exid_ind/__main__.py) · [curved_flow.py](exid_ind/curved_flow.py) · [curved_flow_evidence.py](exid_ind/curved_flow_evidence.py) |
| [rounD/](rounD/) | 环岛场景三阶段 Flow 与单阶段基线对照 | [staged_flow.py](rounD/staged_flow.py) · [compare_flows.py](rounD/compare_flows.py) |
| [comparison/](comparison/) | `exiD`、`inD`、`rounD` 分布与固定初态多样性绘图 | [plot_distribution_evidence.py](comparison/plot_distribution_evidence.py) · [Flow 图件](../figures/normalizing_flow/) |
| [nflows/](nflows/) | 基于 `nflows 0.14` 的本地样条后端，使用项目包内导入 | [flows/](nflows/flows/) · [transforms/](nflows/transforms/) · [神经网络](nflows/neural_networks/) |
| [tests/](tests/) | highD 场景／训练与曲域、rounD 三阶段 Flow 单元测试 | [test_normalizing_flow.py](tests/test_normalizing_flow.py) |

| 任务 | 命令或入口（项目根目录 `tread` 环境） |
| --- | --- |
| highD 共享数据准备 | `python -m normalizing_flow.highD prepare` |
| highD 长尾拟合、五折评价与冻结复核 | `python -m normalizing_flow.highD train`、`evaluate` 或 `verify` |
| highD 自然 Flow | `python -m normalizing_flow.highD train-natural` |
| exiD、inD 三阶段 Flow 训练与复核 | `python -m normalizing_flow.exid_ind exiD train` / `verify`（`inD` 替换数据集名） |
| rounD 三阶段 Flow 与单阶段对照 | `python -m normalizing_flow.rounD.staged_flow` · `python -m normalizing_flow.rounD.compare_flows` |
| 曲域采样证据与图件 | `python -m normalizing_flow.exid_ind.curved_flow_evidence exiD` / `inD`，再运行 `python -m normalizing_flow.comparison.plot_distribution_evidence` |
| 单元测试 | `python -m pytest -q normalizing_flow/tests` |

highD 运行接口 `DirectScenarioFlow.sample_scenarios()` 生成完整场景，`sample_constraints()` 接收固定初态，`sample_constraints_from_base_randomness()` 接收指定随机输入；发布结果分列原始提案与投影后的合法率。[投影与重测](../results/ads/highD/validation/road_geometry/README.md)
