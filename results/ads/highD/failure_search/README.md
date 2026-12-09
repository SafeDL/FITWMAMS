# 正式等费用失效搜索与 CaRL 跨架构扩展

本目录保存 Diffusion Planner 与 CaRL 在统一搜索协议、共同完整费用下的三对技术重复正式搜索对比数据（论文主实验表数据源）、逐对统计结果及子集 3（等预算自适应搜索集，`equal_cost_adaptive`）所提组材料，完整方法设计见[算法设计](../../../../doc/algorithm_design.md)，汇总科研图见 [equal_cost_failure_search.png](../../../../figures/ads/highD/equal_cost_failure_search.png)。针对 CaRL 低基准失效率进一步引入“终端未失效新根探索＋同根衰减”的多样性增强机制对比见 [CaRL 三子集对称验证](../carl/repair/README.md#搜索多样性增强机制与三子集材料采集)。下游修复证据分别见 [Diffusion Planner 三子集独立修复](../diffusion_planner/repair/README.md)与 [CaRL 三子集对称修复](../carl/repair/README.md)。

[冻结搜索协议](search_protocol.json) · [官方权重与保持清单引用](repair_protocol.json) · [历史隔离封存清单](cohorts/sealed.json)

## Diffusion Planner

三个技术重复的共同费用比较（括号内为所提组减传统组）：

| 重复 | 共同费用（s） | 去重合格失效（所提／传统） | 规则识别的行为—上下文组合数（所提／传统） |
| --- | ---: | ---: | ---: |
| 1 | 5304.25 | 688／685 (+3) | 79／82 (-3) |
| 2 | 5170.91 | 664／310 (+354) | 73／20 (+53) |
| 3 | 4758.20 | 762／458 (+304) | 101／82 (+19) |

去重合格失效数均值为 **704.67 对 484.33（+45.49%，差 +220.33）**；规则识别的组合数均值为 **84.33 对 61.33（差 +23.00）**。

各尺度的轨迹覆盖代表数（所提／传统）：

| 重复 | 0.25 m | 0.5 m | 1 m | 2 m | 4 m |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 321／246 | 231／186 | 199／159 | 151／128 | 93／91 |
| 2 | 385／140 | 312／104 | 254／85 | 220／60 | 165／30 |
| 3 | 422／241 | 336／182 | 280／158 | 198／119 | 120／45 |

Diffusion Planner 在 3×5 项几何尺度比较上所提组全部高于传统组。[费用、有效失效及标签通过率](../diffusion_planner/search/comparison/report.json) · [轨迹覆盖逐对记录](../diffusion_planner/search/comparison/trajectory_geometry.json)

## CaRL

三个技术重复的共同费用比较（括号内为所提组减传统组）：

| 重复 | 共同费用（s） | 去重合格失效（所提／传统） | 规则识别的行为—上下文组合数（所提／传统） |
| --- | ---: | ---: | ---: |
| 1 | 3406.59 | 558／351 (+207) | 26／13 (+13) |
| 2 | 3560.89 | 315／212 (+103) | 9／6 (+3) |
| 3 | 3333.31 | 471／332 (+139) | 9／29 (-20) |

去重合格失效数均值为 **448.00 对 298.33（+50.17%，差 +149.67）**；规则识别的组合数均值为 14.67 对 16.00（差 −1.33）。这些组合由行为、顺序、邻车占用及距离／速度分箱共同确定。CaRL 两组每次均识别到相同三种基础行为及复合标记，现有结果未显示基础行为类型覆盖增加。[逐重复行为计数](../carl/search/comparison/behavior_coverage.csv)

各尺度的轨迹覆盖代表数（所提／传统）：

| 重复 | 0.25 m | 0.5 m | 1 m | 2 m | 4 m |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 99／37 | 89／36 | 70／25 | 54／15 | 39／11 |
| 2 | 143／32 | 90／28 | 41／18 | 22／12 | 14／8 |
| 3 | 90／117 | 72／71 | 40／38 | 17／31 | 11／16 |

CaRL 三个重复的合格失效产量均增加，组合覆盖与第三重复部分几何尺度有所下降。[费用、有效失效及标签通过率](../carl/search/comparison/report.json) · [轨迹覆盖逐对记录](../carl/search/comparison/trajectory_geometry.json)

## 目录结构

- `search/source_snapshot/` 仅保留世界与策略执行复核实际校验的 14 个核心源码文件（按原字节保存）；当时打包的其余无关副本已清理，原始身份见[原搜索协议](search_protocol.json)。
- `diffusion_planner/repeat_{0,1,2}/{uniform,allocated}/`：Diffusion Planner 三对配对搜索的原始尝试与完整费用流水。
- `diffusion_planner/comparison/`：等费用截断后的逐对产量、规则识别的组合覆盖与五尺度碰撞前轨迹几何覆盖。
- `diffusion_planner/materials/allocated/`：子集 3（等预算自适应搜索集，`equal_cost_adaptive`）所提组训练／验证材料清单。
- `carl/repeat_{0,1,2}/{uniform,allocated}/` 与 `carl/comparison/`：CaRL 三对等费用搜索流水与逐对对比统计。
