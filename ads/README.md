# ADS 失效发现与安全修复

| 实测 ADS | 工程入口 | 独立评价 |
| --- | --- | --- |
| CaRL | [highD 策略与修复](carl/) · [exiD Base 重建](carl/exiD/highway_rebuild.py) · [exiD 搜索与修复](carl/exiD/) | [highD](../results/ads/highD/carl/repair/) · [exiD](../results/ads/exiD/carl/) |
| Diffusion Planner | [highD 策略与修复](diffusion_planner/) · [nuPlan 平台接口](common/nuplan/) | [highD](../results/ads/highD/diffusion_planner/repair/) |
| Flow-Planner | [通用策略](flow_planner/policy.py) · [rounD](flow_planner/rounD/) | [rounD](../results/ads/rounD/flow_planner/) |
| VectorPlanner | [inD 准入](vector_planner/inD/admission.py) · [等预算搜索](vector_planner/inD/search.py) · [开发复核](vector_planner/inD/development.py) | [inD 独立结果](../results/ads/inD/README.md) |

`common/` 提供观测、动作接口和 25 Hz HighwayEnv 执行。`search/` 负责风险提议、费用账本与同条件复验。各策略目录保存动作或轨迹的执行对齐训练，`comparison/` 复核冻结独立面板的配对结果。综合违规按碰撞或越界计数，同例分列消除、新增和共同安全窗进度。highD 将纯权重与前车制动保持归因分开报告。[方法总览](../doc/algorithm_design.md) · [四域配对结果](../results/ads/dataset_comparison/README.md)

在项目根目录的 `tread` 环境运行下列命令，项目主种子为 `20260926`。

```bash
python -m ads.comparison.execution_matrix
python -m ads.comparison.search_comparison
python -m ads.comparison.frozen_safety
```

若需重建 `tread` 环境依赖（对应 [requirements.txt](requirements.txt)）：

```bash
pip install -r ads/requirements.txt
pip install --no-deps mmengine==0.10.7
pip install --no-deps -e external_resources/upstream_code/nuplan-devkit
```

各策略的开发、修复与独立协议随数据集结果保存。原生 nuPlan 的保持数据与来源另见数据协议。[结果索引](../results/README.md) · [nuPlan 数据协议](../results/ads/nuplan/data_protocol/README.md)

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
