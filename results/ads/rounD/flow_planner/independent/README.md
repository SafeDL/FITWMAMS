# rounD 独立安全评价

三臂使用同一场景、背景实现和求解决策随机流。生成终测包含 5,000 个长尾实例和 5,000 个常规实例，按场景根、物理身份和外生身份隔离。录像固定回归包含录像 02、05、08、21 的 2,338 个窗口。三臂为官方 `Official`、同预算自然保持 `Natural-Keep-Only` 和发布纯权重 `Tail-Repaired`。全部执行使用原生 LQR、25 Hz HighwayEnv 与相同的观测边界。[协议](execution_protocol.json) · [封存实例](sealed_panels.json) · [统一排除身份](excluded_identities.json)

2,338 个录像窗的三臂共重新执行 7,014 次。每窗使用原文件中的实测初始状态与实测窗前历史，按封存批次和对应策略随机流回归。三臂逐例端点和物理轨迹均通过身份与 SHA-256 核验。沿路线生成窗前历史的原回归表保留在历史证据目录。[重跑核验](measured_history/execution_receipt.json) · [原回归表](measured_history/route_history_control/recorded.csv)

| 配对层 | 综合违规 Official → Tail-Repaired | 碰撞 Official → Tail-Repaired | 越界 Official → Tail-Repaired |
| --- | ---: | ---: | ---: |
| 5,000 长尾 | 1,854 → 1,613（−4.82 pp） | 1,646 → 1,392（−5.08 pp） | 208 → 221 |
| 5,000 常规 | 1,307 → 1,098（−4.18 pp） | 1,200 → 971（−4.58 pp） | 108 → 127 |
| 2,338 录像窗 | 437 → 306（−5.60 pp） | 393 → 249（−6.16 pp） | 44 → 57 |

相对 `Natural-Keep-Only`，长尾的综合违规和碰撞分别下降 4.74、5.00 个百分点，常规分别下降 4.16、4.52 个百分点。对两基线、两生成层的八项综合违规与碰撞差值，精确配对双侧保守 95% 区间上界均小于零。相对官方原版，长尾综合违规区间为 [−6.57, −3.06] pp，常规为 [−5.81, −2.55] pp。四段录像按整录像重采样。实测历史回归中，相对官方原版的综合违规率差区间为 [−6.42, −4.53] pp，碰撞为 [−7.14, −5.03] pp，越界为 [+0.36, +0.98] pp。[生成统计](generated.csv) · [录像统计](recorded.csv) · [逐录像统计](recorded_by_recording.csv) · [验收判定](independent_result.json)

相对官方原版，共同安全窗平均进度差为长尾 −0.287 m、常规 +0.036 m、录像 −0.258 m。长尾前、后、侧向碰撞分别由 376、766、504 起变为 270、647、475 起，侧向变化区间跨零。三层均出现越界净增。个体转移表记录消除、新增和持续失效。[生成配对及历史录像转移](paired_transitions.csv) · [转移计数](transition_matrix.csv) · [实测历史消除与新增](recorded.csv)

背景物理准入在自车 ADS 执行前完成。长尾、常规分别抽取 24,672 和 17,088 个候选，物理检查通过 5,072 和 5,058 个，随后各封存 5,000 个。三臂逐例终点及轨迹由每臂的 CSV 和收据关联。[准入计数](admission_counts.csv) · [拒收归因](admission_rejections.csv) · [综合安全图](../../../../../figures/ads/rounD/flow_planner/independent/generated_safety.png) · [进度图](../../../../../figures/ads/rounD/flow_planner/independent/progress.png) · [录像回归图](../../../../../figures/ads/rounD/flow_planner/independent/measured_history/recorded_measured_history_safety.png)

背景车走廊审计在各层抽取 48 个窗。在官方臂，`constrained_tracking` 分别改变 1,751/5,457 个长尾物理帧、1,902/5,652 个常规物理帧和 1,703/6,902 个录像物理帧，约为 32.09%、33.65% 和 24.67%。以加速度至少变化 0.1 m/s² 或转向至少变化 0.02 rad 计，三个分层各保留 1,751、1,901 和 1,703 帧。地图边界约束是环岛背景车执行中频繁发生的控制修正。[逐窗账本](corridor_audit_windows.csv) · [分层汇总](corridor_audit_summary.csv)

| 配对案例 | 回放 | 25 Hz 逐帧证据 |
| --- | --- | --- |
| 长尾前向冲突修复 | [GIF](../../../../../figures/ads/rounD/flow_planner/independent/playbacks/tail_forward_conflict_repaired.gif) | [CSV](playbacks/tail_forward_conflict_repaired.csv) |
| 长尾低速后向修复 | [GIF](../../../../../figures/ads/rounD/flow_planner/independent/playbacks/tail_low_speed_rear_repaired.gif) | [CSV](playbacks/tail_low_speed_rear_repaired.csv) |
| 常规共同安全 | [GIF](../../../../../figures/ads/rounD/flow_planner/independent/playbacks/natural_both_safe.gif) | [CSV](playbacks/natural_both_safe.csv) |
| 长尾持续失效 | [GIF](../../../../../figures/ads/rounD/flow_planner/independent/playbacks/tail_persistent.gif) | [CSV](playbacks/tail_persistent.csv) |
| 长尾新增失效 | [GIF](../../../../../figures/ads/rounD/flow_planner/independent/playbacks/tail_added.gif) | [CSV](playbacks/tail_added.csv) |

```bash
conda activate tread
python -m ads.flow_planner.rounD.independent_panel
python -m ads.flow_planner.rounD.independent_evaluate
for arm in Official Natural-Keep-Only Tail-Repaired; do
    python -m ads.flow_planner.rounD.independent_evaluate --recorded-measured --arm "$arm" \
        --output "$PWD/results/ads/rounD/flow_planner/independent/measured_history/$arm"
done
python -m ads.flow_planner.rounD.measured_history_evidence
python -m ads.comparison.frozen_safety
```
