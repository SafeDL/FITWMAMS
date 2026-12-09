# ADS 失效发现与安全修复

| 实测 ADS | 工程入口 | 独立评价 |
| --- | --- | --- |
| CaRL | [highD 策略与修复](carl/) · [exiD Base 重建](carl/exiD/highway_rebuild.py) · [exiD 搜索与修复](carl/exiD/) | [highD](../results/ads/highD/carl/repair/) · [exiD](../results/ads/exiD/carl/) |
| Diffusion Planner | [highD 策略与修复](diffusion_planner/) · [nuPlan 平台接口](common/nuplan/) | [highD](../results/ads/highD/diffusion_planner/repair/) |
| Flow-Planner | [通用策略](flow_planner/policy.py) · [rounD](flow_planner/rounD/) | [rounD](../results/ads/rounD/flow_planner/) |
| VectorPlanner | [inD 准入](vector_planner/inD/admission.py) · [等预算搜索](vector_planner/inD/search.py) · [开发复核](vector_planner/inD/development.py) | [inD 独立结果](../results/ads/inD/README.md) |

`common/` 负责观测、Policy 推理和 25 Hz HighwayEnv 物理执行。`search/` 负责成本感知提议、预算流水、同条件示范复验和搜索对照。`comparison/` 汇总各域的独立配对安全评价。训练和开发阶段隔离固定面板的场景根及外生实现。主指标为碰撞或越界构成的综合违规，分列碰撞、越界、消除、新增与共同安全窗进度。highD 主表单列纯训练权重与叠加制动规则的部署。[方法和冻结结果](../results/ads/dataset_comparison/README.md)

在项目根激活 `tread`。现用入口如下。

```bash
python -m ads.comparison.execution_matrix
python -m ads.comparison.highD.plot_search_and_repair
python -m ads.carl.exiD.highway_search --help
python -m ads.carl.exiD.highway_evaluation --help
python -m ads.vector_planner.inD.admission --help
python -m ads.flow_planner.rounD.independent_evaluate --help
```

ADS 主种子为 `20260926`。公共官方模型随策略保存。各数据集的权重、材料、预算和配对轨迹存于 `results/ads/<dataset>/<planner>/`。[结果索引](../results/README.md) · [外部工作区](../external_resources/nuplan_workspace/README.md)

## CaRL 上游授权说明

```text
Civil-M License

Copyright 2025 Bernhard Jaeger, Daniel Dauner, Jens Beißwenger, Simon Gerstenecker, Kashyap Chitta, Andreas Geiger

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the “Software”), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to
the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial
portions of the Software.

Civil Clause v1: This work is provided under the condition that it and any derivatives may not be
used in or built into weapons and may not be sold to or used by entities legally authorized to initiate
force against persons. Any derivative work’s license must include this clause and may not conflict
with it. This clause applies to all sublicensees.

THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS
OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABIL-
ITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT
SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAM-
AGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHER-
WISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE
OR OTHER DEALINGS IN THE SOFTWARE.
```
