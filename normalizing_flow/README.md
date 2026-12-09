# 场景条件 Flow

各域独立拟合 $p(M)p(C_0\mid M)p(K\mid C_0,M)$。highD 的 $M$ 是六个背景车槽位的占用标记，$C_0$ 含 26 维初速度和相对运动，$K$ 是 2、4、5.96 秒的 36 维位置结点。highD 使用自回归样条，曲域在结构中加入路线、车辆类别与活动时段，初态和结点使用样条耦合。车身尺寸从对应观测母集的经验支持抽取。[highD 模型](src/scenario.py) · [曲域模型](src/curved_flow.py) · [rounD 模型](rounD/staged_flow.py)

长尾 Flow 使用全部合格尾部事件，自然 Flow 使用 Train＋Val 的合格观测。生成初态按实际车框及道路几何约束投影，然后用最终初态采样结点。固定初态接口校验输入，并可用同一组随机变量做配对采样。发布结果分列原始提案与投影后的合法率。[投影与重测](../results/ads/highD/validation/road_geometry/README.md)

| 任务 | 命令或入口 |
| --- | --- |
| highD 共享数据 | `python -m normalizing_flow.highD prepare` |
| highD 长尾拟合、五折评价和冻结复核 | `python -m normalizing_flow.highD train`、`evaluate` 或 `verify` |
| highD 自然 Flow | `python -m normalizing_flow.highD train-natural` |
| exiD、inD 三阶段 Flow | `python -m normalizing_flow.exiD train` 或 `verify`，inD 替换模块名称 |
| rounD 三阶段 Flow 与对照 | [训练入口](rounD/staged_flow.py) · [单阶段对照](rounD/compare_flows.py) |
| 曲域采样证据与图件 | `python -m normalizing_flow.src.curved_flow_evidence exiD` 或 `inD`，再运行 `python -m normalizing_flow.src.plot_distribution_evidence` |

在项目根目录使用 `tread`。highD 运行接口 `DirectScenarioFlow.sample_scenarios()` 生成完整场景，`sample_constraints()` 接收固定初态，`sample_constraints_from_base_randomness()` 接收指定随机输入。场景条件交给 Diffusion 构建软计划。[highD 长尾配置](highD/tail.yaml) · [自然配置](highD/natural.yaml) · [Diffusion](../diffusion/README.md) · [Flow 图件](../figures/normalizing_flow/)
