# 微调前后 GIF 与论文数值复核

当前 16 组 GIF 对比官方策略与子集 3（等预算自适应搜索集，`equal_cost_adaptive`，冻结记录键 `recent`）的“执行对齐微调＋因果前车制动保持”联合策略。全部采用已保存的真实 `highway-env` 物理轨迹，没有新增训练或 ADS 仿真。选用子集 3 是因其对应等费用正式搜索对比采集批次，而非按最终碰撞数挑选最优模型。上行为官方，下行为联合策略；红车为 ADS，黄色轮廓表示接触。两行按相同物理时间显示，提前结束的执行明确标记并停留在最后状态。

[正式独立验收](../independent/report.json) · [本次数值复核](report.json) · [GIF 与原轨迹身份](gifs.json) · [输入情境清单](contexts.json) · [生成源码](../../../../../../ads/diffusion_planner/repair_paper_evidence.py)

## 如何看这些动画

每类从符合结局的实例中选择身份字典序最小、此前未展示的一例，完整保存候选数量，包含反例。情境由封存的初始几何及既有参考意图描述，情境之间可重叠，不读取执行成败决定分类。因此“前车闭合”不代表碰撞一定发生在车头，“参考进入本车道”也不代表 NPC 已实际切入；没有建模的邻车保持未知。

对保存轨迹另用既有行为规则读取碰撞前已发生动作，结果记在 `gifs.json` 的 `observed_precontact_behavior`，属于程序复核而非独立人工真值。动画仅解释个例；总体效果由全部独立配对统计支持。

值得先看的四组：

- [后车逼近时解除错误制动并避免碰撞](../../../../../../figures/ads/highD/diffusion_planner/corner_cases/tail_generated_rear_closing_repaired.gif)。
- [实际 NPC 切入时保持安全](../../../../../../figures/ads/highD/diffusion_planner/corner_cases/tail_generated_reference_entry_maintained.gif)。
- [实际前车制动时保持安全](../../../../../../figures/ads/highD/diffusion_planner/corner_cases/tail_generated_reference_front_braking_maintained.gif)。
- [常规域新增事故反例](../../../../../../figures/ads/highD/diffusion_planner/corner_cases/natural_generated_all_regression.gif)。

## 子集 3（等预算自适应搜索集，`equal_cost_adaptive`）的分情境结果

下表为自车碰撞，分别使用长尾与常规各 5,000 个相同输入。分类在评价后用于描述，不是新验收门槛。

| 输入情境 | 长尾例数 | 长尾碰撞：官方 → 联合策略 | 常规例数 | 常规碰撞：官方 → 联合策略 |
| --- | ---: | ---: | ---: | ---: |
| 后车闭合 | 844 | 107 → 16 | 635 | 56 → 21 |
| 前车闭合 | 2860 | 66 → 13 | 2141 | 49 → 30 |
| 前后均有车 | 1211 | 104 → 16 | 1245 | 70 → 41 |
| 参考进入本车道 | 59 | 4 → 1 | 27 | 0 → 0 |
| 参考前车制动 | 5 | 0 → 0 | 13 | 3 → 3 |
| 邻道交通 | 4858 | 127 → 20 | 4767 | 89 → 49 |
| 本车道前后未建模邻车 | 58 | 0 → 0 | 555 | 0 → 0 |

后车闭合、前车闭合和前后均有车等较大样本情境支持净改善。参考前车制动与进入本车道样本较少，不能据此断言每类均有稳定收益。常规参考前车制动的 13 例中，子集 3 碰撞为 3 → 3，子集 1 为 3 → 4，负结果保留。

## 常规自然驾驶保持

三组长尾子集候选的常规“碰撞或越界”从官方 93 起降到 55／48／53 起，均通过预定安全保持门槛。各策略均无避让停车与停滞，平均进度从 96.34 m 提高到 109.95／109.56／106.69 m。

仅看官方原本全窗安全的 4,906 个输入（排除原事故提前终止造成的均值变化）：

| 长尾子集（冻结键） | 平均进度变化（m） | 进度变化中位数（m） | 进度下降超过 5 m 的实例 |
| --- | ---: | ---: | ---: |
| 子集 1：基础子集搜索（`early`） | +13.17 | +0.27 | 145 |
| 子集 2：满预算自适应（`conservative`） | +12.73 | +0.62 | 162 |
| 子集 3：等预算自适应（`recent`） | +9.97 | +0.60 | 166 |

5 m 只用于描述进度变化。以上支持已测 highD 生成域内的总体保持，未证明每例均改善，也未替代最新候选的 nuPlan 原生评价。

## 全部 16 组前后对比

每个 CSV 保留双方完整物理步的所有有效参与者状态、自车命令、接触和越界标志。GIF 只降低展示帧率，包含接触帧及执行结束帧，全部 780 帧已完整解码，并逐组检查首、中、末画面。

| 域／输入情境 | 结局 | 进度：官方 → 联合策略（m） | GIF | 完整数值 |
| --- | --- | ---: | --- | --- |
| 长尾／后车闭合 | 全窗安全修复 | 51.5 → 178.9 | [播放](../../../../../../figures/ads/highD/diffusion_planner/corner_cases/tail_generated_rear_closing_repaired.gif) | [CSV](replays/tail_generated_rear_closing_repaired.csv) |
| 长尾／前车闭合 | 全窗安全修复 | 77.1 → 200.0 | [播放](../../../../../../figures/ads/highD/diffusion_planner/corner_cases/tail_generated_front_closing_repaired.gif) | [CSV](replays/tail_generated_front_closing_repaired.csv) |
| 长尾／前后均有车 | 全窗安全修复 | 61.9 → 107.4 | [播放](../../../../../../figures/ads/highD/diffusion_planner/corner_cases/tail_generated_front_and_rear_repaired.gif) | [CSV](replays/tail_generated_front_and_rear_repaired.csv) |
| 长尾／参考进入本车道 | 全窗安全修复 | 51.1 → 98.5 | [播放](../../../../../../figures/ads/highD/diffusion_planner/corner_cases/tail_generated_reference_entry_repaired.gif) | [CSV](replays/tail_generated_reference_entry_repaired.csv) |
| 长尾／邻道交通 | 全窗安全修复 | 51.3 → 181.9 | [播放](../../../../../../figures/ads/highD/diffusion_planner/corner_cases/tail_generated_adjacent_traffic_repaired.gif) | [CSV](replays/tail_generated_adjacent_traffic_repaired.csv) |
| 长尾／前车闭合 | 双方全窗安全 | 103.5 → 104.5 | [播放](../../../../../../figures/ads/highD/diffusion_planner/corner_cases/tail_generated_front_closing_maintained.gif) | [CSV](replays/tail_generated_front_closing_maintained.csv) |
| 长尾／参考进入本车道 | 双方全窗安全 | 105.2 → 110.6 | [播放](../../../../../../figures/ads/highD/diffusion_planner/corner_cases/tail_generated_reference_entry_maintained.gif) | [CSV](replays/tail_generated_reference_entry_maintained.csv) |
| 长尾／参考前车制动 | 双方全窗安全 | 98.9 → 99.3 | [播放](../../../../../../figures/ads/highD/diffusion_planner/corner_cases/tail_generated_reference_front_braking_maintained.gif) | [CSV](replays/tail_generated_reference_front_braking_maintained.csv) |
| 长尾／本车道前后未建模邻车 | 双方全窗安全 | 140.7 → 141.4 | [播放](../../../../../../figures/ads/highD/diffusion_planner/corner_cases/tail_generated_no_modeled_front_or_rear_maintained.gif) | [CSV](replays/tail_generated_no_modeled_front_or_rear_maintained.csv) |
| 长尾／总体 | 持续失效 | 22.7 → 22.7 | [播放](../../../../../../figures/ads/highD/diffusion_planner/corner_cases/tail_generated_all_persistent.gif) | [CSV](replays/tail_generated_all_persistent.csv) |
| 长尾／总体 | 新增事故／越界 | 89.8 → 79.4 | [播放](../../../../../../figures/ads/highD/diffusion_planner/corner_cases/tail_generated_all_regression.gif) | [CSV](replays/tail_generated_all_regression.csv) |
| 常规／总体 | 全窗安全修复 | 89.8 → 178.0 | [播放](../../../../../../figures/ads/highD/diffusion_planner/corner_cases/natural_generated_all_repaired.gif) | [CSV](replays/natural_generated_all_repaired.csv) |
| 常规／前车闭合 | 双方全窗安全 | 102.7 → 104.1 | [播放](../../../../../../figures/ads/highD/diffusion_planner/corner_cases/natural_generated_front_closing_maintained.gif) | [CSV](replays/natural_generated_front_closing_maintained.csv) |
| 常规／本车道前后未建模邻车 | 双方全窗安全 | 112.5 → 112.6 | [播放](../../../../../../figures/ads/highD/diffusion_planner/corner_cases/natural_generated_no_modeled_front_or_rear_maintained.gif) | [CSV](replays/natural_generated_no_modeled_front_or_rear_maintained.csv) |
| 常规／总体 | 持续失效 | 33.2 → 85.3 | [播放](../../../../../../figures/ads/highD/diffusion_planner/corner_cases/natural_generated_all_persistent.gif) | [CSV](replays/natural_generated_all_persistent.csv) |
| 常规／总体 | 新增事故／越界 | 59.2 → 32.8 | [播放](../../../../../../figures/ads/highD/diffusion_planner/corner_cases/natural_generated_all_regression.gif) | [CSV](replays/natural_generated_all_regression.csv) |

已知危险开发材料修好 759/872 例，仍有 113 起碰撞；独立面板也有持续及新增事故。参考前车制动、本车道前后未建模邻车两类在长尾面板没有可展示的全窗修复案例，因此展示双方安全案例并保留该缺口。参考进入本车道的修复个例未实际切入；实际切入展示使用双方均安全的另一实例，不混淆两者。
