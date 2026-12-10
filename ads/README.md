# ADS 闭环测试与安全修复

覆盖 `highD`、`exiD`、`rounD`、`inD` 四域的成本感知失效发现、同条件闭环复验示范、执行对齐策略修复与独立配对验收（主种子 `20260926`），各阶段按场景根与外生实现严格隔离，纯原生 `nuPlan` 闭环仿真评测已退出。[分层交通世界](../hierarchical_world_model/README.md) · [四域配对结果](../results/ads/dataset_comparison/README.md)

| 子目录 | 内容 | 入口 / 产物 |
| --- | --- | --- |
| [common/](common/) | 25 Hz HighwayEnv 闭环、观测／动作接口、witness 复验、跨拓扑封存与 `nuplan/` 接口 | [environment.py](common/environment.py) · [cross_domain_search.py](common/cross_domain_search.py) |
| [search/](search/) | 成本感知自适应搜索、风险子集／MAP-Elites 状态、费用账本与配对统计 | [paired_engine.py](search/paired_engine.py) · [paired_audit.py](search/paired_audit.py) |
| [comparison/](comparison/) | 从冻结回执复算四域主表、等预算搜索对照、独立安全配对统计与出图 | [execution_matrix.py](comparison/execution_matrix.py) · [frozen_safety.py](comparison/frozen_safety.py) |
| [configs/](configs/) | 运行主种子（`20260926`）、并发与世界资产路径配置 | [highd.yaml](configs/highd.yaml) |
| [tests/](tests/) | 分域单元测试与公共夹具，守护数据隔离、因果边界与执行一致性 | [conftest.py](tests/conftest.py) |
| [carl/](carl/) | **CaRL**：`highD` 策略修复与 `exiD/` 曲线高速重建、搜索、修复及独立评价 | [highD 结果](../results/ads/highD/carl/repair/README.md) · [exiD 结果](../results/ads/exiD/README.md) |
| [diffusion_planner/](diffusion_planner/) | **Diffusion Planner**：`highD` 策略与三源执行对齐修复 | [highD 结果](../results/ads/highD/diffusion_planner/repair/README.md) |
| [flow_planner/](flow_planner/) | **Flow-Planner**：通用推理接口与 `rounD/` 环岛闭环搜索、修复及评价 | [rounD 结果](../results/ads/rounD/flow_planner/README.md) |
| [vector_planner/](vector_planner/) | **VectorPlanner**：`inD/` 无信号交叉口准入、等预算搜索、修复与独立评价 | [inD 结果](../results/ads/inD/README.md) |

在项目根目录激活 `tread` 环境运行复核命令：

```bash
python -m ads.comparison.execution_matrix
python -m ads.comparison.search_comparison
python -m ads.comparison.frozen_safety
python -m pytest -q ads/tests
```

依赖安装见 [requirements.txt](requirements.txt)（另需 `pip install --no-deps mmengine==0.10.7` 与 `pip install --no-deps -e external_resources/upstream_code/nuplan-devkit`），CaRL 上游协议见 [LICENSE](carl/upstream/LICENSE)。[结果索引](../results/README.md)
