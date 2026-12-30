# highD 早期等费用失效搜索

本目录记录早期等费用搜索的三对技术重复及统计口径。下游结果见 [Diffusion Planner 三子集](../diffusion_planner/repair/README.md)与 [CaRL 三子集](../carl/repair/README.md)。当前[统一物理步对比](../../dataset_comparison/closed_loop/discovery_alignment_run0_summary.csv)另列。

算法实现见 [ads/failure_search/](../../../../ads/failure_search/)，其中[预算分配](../../../../ads/failure_search/discovery_budget.py)和[覆盖效用](../../../../ads/failure_search/submodular_coverage.py)各自独立。历史产物路径中的 `search/` 标识相应实验批次。

[冻结搜索协议](search_protocol.json) · [官方权重与保持清单引用](repair_protocol.json) · [历史隔离封存清单](cohorts/sealed.json)

## Diffusion Planner

三次技术重复按执行秒数匹配费用。括号内为所提组减传统组的差值。

| 重复 | 共同费用（s） | 行为去重有效失效（所提／传统） | 规则识别的行为—上下文组合数（所提／传统） |
| --- | ---: | ---: | ---: |
| 1 | 5304.25 | 688／685 (+3) | 79／82 (-3) |
| 2 | 5170.91 | 664／310 (+354) | 73／20 (+53) |
| 3 | 4758.20 | 762／458 (+304) | 101／82 (+19) |

行为去重有效失效数均值为 **704.67 对 484.33（+45.49%，差 +220.33）**。规则识别的组合数均值为 **84.33 对 61.33（差 +23.00）**。

以下按不同分离半径列出两组的轨迹覆盖数，所提组在前。

| 重复 | 0.25 m | 0.5 m | 1 m | 2 m | 4 m |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 321／246 | 231／186 | 199／159 | 151／128 | 93／91 |
| 2 | 385／140 | 312／104 | 254／85 | 220／60 | 165／30 |
| 3 | 422／241 | 336／182 | 280／158 | 198／119 | 120／45 |

Diffusion Planner 在 3×5 项几何尺度比较上所提组全部高于传统组。[费用、有效失效及标签通过率](../diffusion_planner/search/comparison/report.json) · [轨迹覆盖逐对记录](../diffusion_planner/search/comparison/trajectory_geometry.json)

## CaRL

三次技术重复按执行秒数匹配费用。括号内为所提组减传统组的差值。

| 重复 | 共同费用（s） | 行为去重有效失效（所提／传统） | 规则识别的行为—上下文组合数（所提／传统） |
| --- | ---: | ---: | ---: |
| 1 | 3406.59 | 558／351 (+207) | 26／13 (+13) |
| 2 | 3560.89 | 315／212 (+103) | 9／6 (+3) |
| 3 | 3333.31 | 471／332 (+139) | 9／29 (-20) |

行为去重有效失效数均值为 **448.00 对 298.33（+50.17%，差 +149.67）**。规则识别的组合数均值为 14.67 对 16.00（差 −1.33）。这些组合由行为、顺序、邻车占用及距离／速度分箱共同确定。CaRL 两组每次均识别到相同三种基础行为及复合标记，现有结果未显示基础行为类型覆盖增加。[逐重复行为计数](../carl/search/comparison/behavior_coverage.csv)

以下按不同分离半径列出两组的轨迹覆盖数，所提组在前。

| 重复 | 0.25 m | 0.5 m | 1 m | 2 m | 4 m |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 99／37 | 89／36 | 70／25 | 54／15 | 39／11 |
| 2 | 143／32 | 90／28 | 41／18 | 22／12 | 14／8 |
| 3 | 90／117 | 72／71 | 40／38 | 17／31 | 11／16 |

CaRL 三个重复的合格失效产量均增加，组合覆盖与第三重复部分几何尺度有所下降。[费用、有效失效及标签通过率](../carl/search/comparison/report.json) · [轨迹覆盖逐对记录](../carl/search/comparison/trajectory_geometry.json)

## 目录结构

- 本目录的协议和统计对应历史等费用搜索。当前[发现对齐实现](../../../../ads/comparison/discovery_alignment.py)按物理步数比较，统计口径见[跨域结果](../../dataset_comparison/README.md#等预算发现与策略参数微调)。
- [Diffusion Planner 搜索](../diffusion_planner/search/)与 [CaRL 搜索](../carl/search/)含三对等费用流水、逐对产量、行为覆盖与碰撞前轨迹几何覆盖。
- [Diffusion Planner](../diffusion_planner/repair/README.md#训练子集与冻结键) 和 [CaRL](../carl/repair/README.md#搜索对照与材料来源) 的等费用子集都标为 `equal_cost_adaptive`。保留划分及结果摘要，历史训练明细和轨迹距离矩阵已清理。旧协议记录实验时的文件身份。当前排重输入见[隔离清单](../training_inputs/README.md)。
