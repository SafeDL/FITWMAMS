# CaRL 三子集独立评价配对回放

按面板与修复、保持、持续失效、新增回归四类结局各选最多两例，在候选间轮转并取实例身份字典序首例。缺失类别保留为零。回放只显示实际执行状态；较早终止的轨迹标记为 trace ended。

[完整逐例配对结果](../paired.csv) · [选择清单](selection.json) · [数值与回放核验](report.json)

| 面板 | 候选 | 类别 | 实例 | GIF | 逐帧 CSV |
| --- | --- | --- | --- | --- | --- |
| tail_generated | baseline_subset（子集 1：基础子集搜索） | repaired | 05604b4c8913 | [回放](../../../../../../../figures/ads/highD/carl/corner_cases/tail_generated_carl_guided_tail_repaired_05604b4c8913.gif) | [数值](tail_generated_carl_guided_tail_repaired_05604b4c8913.csv) |
| tail_generated | full_budget_adaptive（子集 2：满预算自适应） | repaired | 05ef74d9bf42 | [回放](../../../../../../../figures/ads/highD/carl/corner_cases/tail_generated_carl_adaptive_expanded_tail_repaired_05ef74d9bf42.gif) | [数值](tail_generated_carl_adaptive_expanded_tail_repaired_05ef74d9bf42.csv) |
| tail_generated | equal_cost_adaptive（子集 3：等预算自适应） | maintained | 00008e0c929e | [回放](../../../../../../../figures/ads/highD/carl/corner_cases/tail_generated_carl_adaptive_matched_tail_maintained_00008e0c929e.gif) | [数值](tail_generated_carl_adaptive_matched_tail_maintained_00008e0c929e.csv) |
| tail_generated | baseline_subset（子集 1：基础子集搜索） | maintained | 0009fc8e9215 | [回放](../../../../../../../figures/ads/highD/carl/corner_cases/tail_generated_carl_guided_tail_maintained_0009fc8e9215.gif) | [数值](tail_generated_carl_guided_tail_maintained_0009fc8e9215.csv) |
| tail_generated | full_budget_adaptive（子集 2：满预算自适应） | persistent | 09a7735c926c | [回放](../../../../../../../figures/ads/highD/carl/corner_cases/tail_generated_carl_adaptive_expanded_tail_persistent_09a7735c926c.gif) | [数值](tail_generated_carl_adaptive_expanded_tail_persistent_09a7735c926c.csv) |
| tail_generated | equal_cost_adaptive（子集 3：等预算自适应） | persistent | 0a923ed8f2af | [回放](../../../../../../../figures/ads/highD/carl/corner_cases/tail_generated_carl_adaptive_matched_tail_persistent_0a923ed8f2af.gif) | [数值](tail_generated_carl_adaptive_matched_tail_persistent_0a923ed8f2af.csv) |
| tail_generated | baseline_subset（子集 1：基础子集搜索） | regression | 0d2dc0976d25 | [回放](../../../../../../../figures/ads/highD/carl/corner_cases/tail_generated_carl_guided_tail_regression_0d2dc0976d25.gif) | [数值](tail_generated_carl_guided_tail_regression_0d2dc0976d25.csv) |
| tail_generated | full_budget_adaptive（子集 2：满预算自适应） | regression | 01d2dff3140b | [回放](../../../../../../../figures/ads/highD/carl/corner_cases/tail_generated_carl_adaptive_expanded_tail_regression_01d2dff3140b.gif) | [数值](tail_generated_carl_adaptive_expanded_tail_regression_01d2dff3140b.csv) |
| natural_generated | equal_cost_adaptive（子集 3：等预算自适应） | repaired | 04c7dd005aaa | [回放](../../../../../../../figures/ads/highD/carl/corner_cases/natural_generated_carl_adaptive_matched_tail_repaired_04c7dd005aaa.gif) | [数值](natural_generated_carl_adaptive_matched_tail_repaired_04c7dd005aaa.csv) |
| natural_generated | baseline_subset（子集 1：基础子集搜索） | repaired | 0af15e417406 | [回放](../../../../../../../figures/ads/highD/carl/corner_cases/natural_generated_carl_guided_tail_repaired_0af15e417406.gif) | [数值](natural_generated_carl_guided_tail_repaired_0af15e417406.csv) |
| natural_generated | full_budget_adaptive（子集 2：满预算自适应） | maintained | 000237634501 | [回放](../../../../../../../figures/ads/highD/carl/corner_cases/natural_generated_carl_adaptive_expanded_tail_maintained_000237634501.gif) | [数值](natural_generated_carl_adaptive_expanded_tail_maintained_000237634501.csv) |
| natural_generated | equal_cost_adaptive（子集 3：等预算自适应） | maintained | 003e387992f4 | [回放](../../../../../../../figures/ads/highD/carl/corner_cases/natural_generated_carl_adaptive_matched_tail_maintained_003e387992f4.gif) | [数值](natural_generated_carl_adaptive_matched_tail_maintained_003e387992f4.csv) |
| natural_generated | baseline_subset（子集 1：基础子集搜索） | persistent | 038304f7f317 | [回放](../../../../../../../figures/ads/highD/carl/corner_cases/natural_generated_carl_guided_tail_persistent_038304f7f317.gif) | [数值](natural_generated_carl_guided_tail_persistent_038304f7f317.csv) |
| natural_generated | full_budget_adaptive（子集 2：满预算自适应） | persistent | 0b158fe50dff | [回放](../../../../../../../figures/ads/highD/carl/corner_cases/natural_generated_carl_adaptive_expanded_tail_persistent_0b158fe50dff.gif) | [数值](natural_generated_carl_adaptive_expanded_tail_persistent_0b158fe50dff.csv) |
| natural_generated | equal_cost_adaptive（子集 3：等预算自适应） | regression | 462e75565b65 | [回放](../../../../../../../figures/ads/highD/carl/corner_cases/natural_generated_carl_adaptive_matched_tail_regression_462e75565b65.gif) | [数值](natural_generated_carl_adaptive_matched_tail_regression_462e75565b65.csv) |
| natural_generated | baseline_subset（子集 1：基础子集搜索） | regression | 40c78be9fcee | [回放](../../../../../../../figures/ads/highD/carl/corner_cases/natural_generated_carl_guided_tail_regression_40c78be9fcee.gif) | [数值](natural_generated_carl_guided_tail_regression_40c78be9fcee.csv) |

所有候选的持续失效、新增事故、失效类型转换及进度变化均保留于完整逐例表，GIF 是按固定规则选取的审阅样例。

| 面板 | 候选 | 修复 | 保持 | 持续失效 | 新增回归 | 其他交通失效 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| tail_generated | baseline_subset（子集 1：基础子集搜索） | 68 | 4903 | 24 | 4 | 1 |
| tail_generated | full_budget_adaptive（子集 2：满预算自适应） | 46 | 4884 | 46 | 23 | 1 |
| tail_generated | equal_cost_adaptive（子集 3：等预算自适应） | 61 | 4892 | 31 | 15 | 1 |
| natural_generated | baseline_subset（子集 1：基础子集搜索） | 36 | 4944 | 17 | 3 | 0 |
| natural_generated | full_budget_adaptive（子集 2：满预算自适应） | 24 | 4940 | 29 | 7 | 0 |
| natural_generated | equal_cost_adaptive（子集 3：等预算自适应） | 36 | 4943 | 17 | 4 | 0 |
