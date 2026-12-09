# FITWMAMS

面向自然驾驶数据驱动的长尾闭环自动驾驶测试与安全修复框架，覆盖 **风险条件化长尾场景先验 → 短时因果选择性交接交通世界 → 成本感知失效发现、闭环复验与执行对齐修复** 三段闭环，并在 `highD`、`exiD`、`rounD`、`inD` 四类道路拓扑上完成全链验证。

## 模块导航

| 模块 | 内容 | 入口 |
| --- | --- | --- |
| 风险度量与事件库 | 广义旋转安全包络风险、POT–GPD 极值标定与事件片段提取 | [process_dataset](process_dataset/README.md) |
| 三阶段条件 Flow | 机动与风险条件化长尾场景先验分布建模 | [normalizing_flow](normalizing_flow/README.md) |
| 残差 Diffusion | 交通参与者运动参考与软计划生成 | [diffusion](diffusion/README.md) |
| 分层交通世界 | 约 6 s 短时因果选择性交接、自主交互层与 HighwayEnv 执行 | [hierarchical_world_model](hierarchical_world_model/README.md) |
| ADS 测试与修复 | 四域失效发现、执行对齐策略修复与独立配对评价 | [ads](ads/README.md) |
| 共享工具 | 路径解析、EVT 标定、上游核验与科研绘图样式／QA | [tools](tools/README.md) |

相关文档与资产索引：[方法总览](doc/algorithm_design.md) · [编码与绘图规范](doc/style.md) · [实验结果](results/README.md) · [图件与回放](figures/README.md) · [自然驾驶数据](natural_dataset/README.md) · [外部研究资料](external_resources/README.md)

## 运行环境与核验

在项目根目录激活 `tread` 环境（项目主种子 `20260926`）：

```bash
conda activate tread
python -m pytest -q
python -m tools.upstream_source
python -m ads.comparison.execution_matrix
python -m ads.comparison.search_comparison
python -m ads.comparison.frozen_safety
```
