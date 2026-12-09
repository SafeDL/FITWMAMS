# ADS 搜索、修复与评价结果

highD 的 Diffusion Planner 与 CaRL 实验按研究环节查阅。rounD 通过 `5,000 + 5,000 + 2,338` 三臂独立验收，exiD 通过 `5,000 + 5,000 + 23,703` 纯权重独立验收。inD 的 VectorPlanner 在 250 步冻结后完成三种子独立评价，主种子通过 20/20 项判据。[rounD 独立结果](rounD/flow_planner/independent/README.md) · [exiD 独立结果](exiD/carl/independent/README.md) · [inD 结果](inD/README.md) · [原生 nuPlan 六组基准](nuplan/native_evaluation/README.md) · [四域跨拓扑安全比较](dataset_comparison/README.md)

| 位置 | 内容 |
| --- | --- |
| [highD/failure_search](highD/failure_search/README.md) | 两种 ADS 的等费用搜索、费用流水、合格失效与五尺度轨迹覆盖 |
| [highD Diffusion Planner 修复](highD/diffusion_planner/repair/README.md) · [highD CaRL 修复](highD/carl/repair/README.md) | 纠正材料、训练、开发选择和独立评价，各策略均使用三个互斥训练子集。配对结果位于各自的 `independent/`。 |
| [highD/training_inputs](highD/training_inputs/README.md) | 基础和满预算搜索材料、保持池、已用终测身份与开发和训练输入 |
| [highD/evaluation](highD/evaluation/paired_effects.csv) | 同口径配对统计、[绘图源表](highD/evaluation/figure_evidence/source_data/)和[图注与版式核验](highD/evaluation/figure_evidence/figure_contract.json) |
| [highD/validation/whole_traffic.json](highD/validation/whole_traffic.json) · [highD/validation/road_geometry](highD/validation/road_geometry/README.md) | 第一、二部分共用的整车交通审计、场景有效性与道路投影复测 |
| [nuPlan 场景清单](nuplan/scenario_selection/scenarios.json) · [共同场景校验](nuplan/scenario_selection/common_scenarios.json) | 使用 `scenario_filter=manual_evaluation` 对齐场景身份，并在相同种子和仿真配置下配对比较。[过滤配置](../../ads/configs/scenario_filter/manual_evaluation.yaml) · [原生启动说明](../../external_resources/nuplan_workspace/README.md) |

## 三个训练子集的修复一致性

两种 ADS 各自通过**基础子集搜索（`baseline_subset`）**、**满预算自适应搜索（`full_budget_adaptive`）**和**等预算自适应搜索（`equal_cost_adaptive`）**采集三个互不重叠的长尾纠正子集。材料来自原版发生碰撞、同一交通条件下存在全窗安全应对的实例。每种 ADS 在满预算自适应子集上定型训练配方，再按该配方分别用三个子集独立训练，每个子集对应一个冻结模型。按基础子集搜索、满预算自适应搜索、等预算自适应搜索顺序，Diffusion Planner 的训练示范数为 260、2,005、1,433，场景根数为 31、29、19。CaRL 的训练示范数为 31、982、575，场景根数为 14、10、10。训练种子均为 `20260926`。[Diffusion Planner 材料划分](highD/diffusion_planner/repair/materials/split.json) · [CaRL 材料划分](highD/carl/repair/materials/annotated_split.json)

下表在约 6 秒的 highD 长尾和常规仿真中都报告自车碰撞和综合违规。综合违规指一次执行中发生自车碰撞或越界，两者同时发生只计一个实例。每种 ADS 的原版和三个修复版在同一批 5,000 个长尾、5,000 个常规实例上逐例配对，两种 ADS 各自使用独立封存的测试集。每行的样本量为 5,000。两种 ADS 的修复版均启用前车制动保持，表中率差衡量整套部署的效果。[Diffusion Planner 封存](highD/diffusion_planner/repair/independent/freeze.json) · [CaRL 封存](highD/carl/repair/independent/freeze.json)

| ADS | 独立场景 | 事件 | 原版 | 子集 1：基础子集搜索 | 子集 2：满预算自适应 | 子集 3：等预算自适应 | 有统计支持的下降（相对原版） |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Diffusion Planner | 长尾 | 碰撞或越界 | 129 | 20 | 22 | 21 | 3/3 |
| CaRL | 长尾 | 碰撞或越界 | 92 | 28 | 69 | 46 | 2/3 |
| Diffusion Planner | 常规 | 碰撞或越界 | 93 | 55 | 48 | 53 | 3/3 |
| CaRL | 常规 | 碰撞或越界 | 53 | 20 | 36 | 21 | 3/3 |
| Diffusion Planner | 长尾 | 仅计碰撞 | 128 | 19 | 21 | 20 | 3/3 |
| CaRL | 长尾 | 仅计碰撞 | 35 | 18 | 24 | 19 | 2/3 |
| Diffusion Planner | 常规 | 仅计碰撞 | 90 | 52 | 48 | 50 | 3/3 |
| CaRL | 常规 | 仅计碰撞 | 18 | 10 | 10 | 9 | 1/3 |

逐子集使用同一配对率差（修复版减原版）。从新增和消除事件分别计算精确二项界限，用 Bonferroni 方法得到率差的单侧 95% 上界。表末列统计上界小于零的子集数，三组均满足记为 3/3。两种 ADS 的六个模型在长尾与常规两个面板上的碰撞数与综合违规数全部一致下降。CaRL 基础子集搜索和等预算自适应子集的长尾下降有统计支持，满预算自适应子集从 92 起降至 69 起（率差 −0.46 个百分点，单侧上界 +0.015 个百分点）。常规场景中，两种 ADS 的全部六组综合违规相对原版均获得统计支持下降。[逐子集配对计数、率差与区间](highD/evaluation/paired_effects.csv) · [复核代码](../../ads/comparison/highD/repair_consistency.py)

在同一长尾实例上核查，Diffusion Planner 原版的 129 起违规中有 107 起在三个修复版中均消除，CaRL 的对应数量为 35/92。两种 ADS 各有 1 个原版未违规的长尾实例在三个修复版中共同出现新增违规。[跨子集一致性与共同消除、新增计数](highD/evaluation/across_subsets.csv)

各采集来源还留出了原版已知会碰撞的同源留出实例，用于核验完整测试窗内的安全修复。按基础子集搜索、满预算自适应搜索、等预算自适应搜索顺序，Diffusion Planner 分别修好 109/111、218/224、432/537 例，至少有一例修好的场景根分别占 8/8、9/9、4/4。CaRL 分别修好 4/4、33/70、32/34 例，对应 3/3、1/2、2/2 个场景根。这些数字描述同一来源的已知危险留出集，上表使用另外封存的独立实例。[Diffusion Planner 逐根结果](highD/diffusion_planner/repair/independent/report.json) · [CaRL 留出结果](highD/carl/repair/README.md#开发对照与配方调整)

## 等费用失效发现与多样性增强机制

1. **统一协议等费用搜索主对比：** 在与 Diffusion Planner 完全同协议的首轮等费用搜索中，Diffusion Planner 的去重合格失效均值从 484.33 增至 704.67（**+45.49%**），三个配对重复的五个几何尺度覆盖（15 项比较）全部增加（1 m 尺度均值 134.00 → 244.33，**+82.34%**）；CaRL 的去重合格失效均值从 298.33 增至 448.00（**+50.17%**），1 m 尺度覆盖均值从 27.00 增至 50.33（**+86.41%**）。[统一协议等费用搜索](highD/failure_search/README.md) · [搜索科研图](../../figures/ads/highD/equal_cost_failure_search.png)
2. **低失效率策略的多样性增强机制（终端新根探索与同根衰减）：** 针对 CaRL 低基准碰撞率（约 0.48%～0.70%）易在终端层级发生单根集中的特点，引入 4 个终端未失效高风险新根探索槽位与同根同情境对数收益衰减后，最大单根产量占比从传统组的 47.63%／100%／95.27% 大幅降至 25.59%／22.37%／30.24%，规则组合覆盖均值提升 **+84.51%**（23.67 → 43.67），并在修正按根分位数后的三对复核搜索中一致覆盖更多独立场景根（5／2、3／1、4／3）。[CaRL 搜索多样性机制分析](highD/carl/repair/README.md#搜索多样性增强机制与三子集材料采集)

## 重绘与外部存储

在 `tread` 环境运行 `python -m ads.comparison.highD.plot_search_and_repair` 可从冻结统计重绘两张 highD 论文图。搜索图源表记录合格失效产量、五尺度覆盖和单根集中度，修复图源表记录碰撞和纯越界计数，率差和区间见配对表。[等费用搜索图](../../figures/ads/highD/equal_cost_failure_search.png) · [独立修复图](../../figures/ads/highD/independent_safety_repair.png) · [配对率差与区间](highD/evaluation/paired_effects.csv)

各域权重与训练材料保存在项目内。原生 nuPlan 大规模数据和回放使用外盘。冻结清单中的历史路径由 `tools/artifact_paths.py` 按 `results/storage_migration.json` 解析。
