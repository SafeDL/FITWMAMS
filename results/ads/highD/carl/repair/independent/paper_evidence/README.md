# highD CaRL 三子集独立评价逐帧数据

每种测试条件下按修复、保持、持续失效、新增违规各选最多两例，在候选间轮转并取实例身份字典序首例。保留 16 组逐帧 CSV，历史回放核验见报告。

这 16 组案例按结局选取，不能据此估计总体违规率。完整分母见[三子集独立评价](../../README.md#独立评价)。当前按覆盖增益选材的[主方案统计](../../../../../dataset_comparison/closed_loop/paired_score_statistics.csv)另列。

[配对统计](../paired_effects.csv) · 本地逐例结果 `../paired.csv` · [选择清单](selection.json) · [数值与回放核验](report.json)

| 面板 | 候选 | 类别 | 实例 | 逐帧 CSV |
| --- | --- | --- | --- | --- |
| tail_generated | baseline_subset（子集 1：基础子集搜索） | repaired | 05604b4c8913 | [数值](tail_generated_carl_guided_tail_repaired_05604b4c8913.csv) |
| tail_generated | full_budget_adaptive（子集 2：满预算自适应） | repaired | 05ef74d9bf42 | [数值](tail_generated_carl_adaptive_expanded_tail_repaired_05ef74d9bf42.csv) |
| tail_generated | equal_cost_adaptive（子集 3：等预算自适应） | maintained | 00008e0c929e | [数值](tail_generated_carl_adaptive_matched_tail_maintained_00008e0c929e.csv) |
| tail_generated | baseline_subset（子集 1：基础子集搜索） | maintained | 0009fc8e9215 | [数值](tail_generated_carl_guided_tail_maintained_0009fc8e9215.csv) |
| tail_generated | full_budget_adaptive（子集 2：满预算自适应） | persistent | 09a7735c926c | [数值](tail_generated_carl_adaptive_expanded_tail_persistent_09a7735c926c.csv) |
| tail_generated | equal_cost_adaptive（子集 3：等预算自适应） | persistent | 0a923ed8f2af | [数值](tail_generated_carl_adaptive_matched_tail_persistent_0a923ed8f2af.csv) |
| tail_generated | baseline_subset（子集 1：基础子集搜索） | regression | 0d2dc0976d25 | [数值](tail_generated_carl_guided_tail_regression_0d2dc0976d25.csv) |
| tail_generated | full_budget_adaptive（子集 2：满预算自适应） | regression | 01d2dff3140b | [数值](tail_generated_carl_adaptive_expanded_tail_regression_01d2dff3140b.csv) |
| natural_generated | equal_cost_adaptive（子集 3：等预算自适应） | repaired | 04c7dd005aaa | [数值](natural_generated_carl_adaptive_matched_tail_repaired_04c7dd005aaa.csv) |
| natural_generated | baseline_subset（子集 1：基础子集搜索） | repaired | 0af15e417406 | [数值](natural_generated_carl_guided_tail_repaired_0af15e417406.csv) |
| natural_generated | full_budget_adaptive（子集 2：满预算自适应） | maintained | 000237634501 | [数值](natural_generated_carl_adaptive_expanded_tail_maintained_000237634501.csv) |
| natural_generated | equal_cost_adaptive（子集 3：等预算自适应） | maintained | 003e387992f4 | [数值](natural_generated_carl_adaptive_matched_tail_maintained_003e387992f4.csv) |
| natural_generated | baseline_subset（子集 1：基础子集搜索） | persistent | 038304f7f317 | [数值](natural_generated_carl_guided_tail_persistent_038304f7f317.csv) |
| natural_generated | full_budget_adaptive（子集 2：满预算自适应） | persistent | 0b158fe50dff | [数值](natural_generated_carl_adaptive_expanded_tail_persistent_0b158fe50dff.csv) |
| natural_generated | equal_cost_adaptive（子集 3：等预算自适应） | regression | 462e75565b65 | [数值](natural_generated_carl_adaptive_matched_tail_regression_462e75565b65.csv) |
| natural_generated | baseline_subset（子集 1：基础子集搜索） | regression | 40c78be9fcee | [数值](natural_generated_carl_guided_tail_regression_40c78be9fcee.csv) |

所有候选的持续失效、新增事故、失效类型转换及进度变化均保留于本地完整逐例表。上述案例按固定规则选取，历史动画仅保留核验记录。

| 面板 | 候选 | 修复 | 保持 | 持续失效 | 新增回归 | 其他交通失效 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| tail_generated | baseline_subset（子集 1：基础子集搜索） | 68 | 4903 | 24 | 4 | 1 |
| tail_generated | full_budget_adaptive（子集 2：满预算自适应） | 46 | 4884 | 46 | 23 | 1 |
| tail_generated | equal_cost_adaptive（子集 3：等预算自适应） | 61 | 4892 | 31 | 15 | 1 |
| natural_generated | baseline_subset（子集 1：基础子集搜索） | 36 | 4944 | 17 | 3 | 0 |
| natural_generated | full_budget_adaptive（子集 2：满预算自适应） | 24 | 4940 | 29 | 7 | 0 |
| natural_generated | equal_cost_adaptive（子集 3：等预算自适应） | 36 | 4943 | 17 | 4 | 0 |
