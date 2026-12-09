# highD 机动完成指标

旧识别器在窗口开始时已出现横向运动的情况下，用半车道宽猜测源车道，可能错移一条车道。修正后，观察到单次跨线时采用实际跨线前车道；方向、运动速度、平滑及稳定观察要求保持原值。跨线与窗内稳定完成分别统计。

| Test 条件 | 按预期方向跨线 | 窗内稳定：旧→新 |
| --- | ---: | ---: |
| 27 个短窗，扩散参考跟踪 | 27/27 | 17/27→19/27 |
| 相同短窗，扩散参考完整模型 | 81/81 | 51/81→57/81，三次重复后事件等权为 19/27 |
| 相同短窗，日志参考完整模型 | 81/81 | 81/81→81/81 |
| 215 个长日志窗，完整模型 | 645/645 | 633/645→639/645，事件等权为 213/215 |
| 原 175 个事件，完整模型 | 525/525 | 全窗口 171/525→195/525；其中大量源窗口截断，不能解释为完整换道成功率 |

扩散参考来自冻结运行组件对这些真实来源条件的参考构造，属于参考与执行检查，不是把生成轨迹作为人类真值或增加真实样本。27 个短窗均已跨线，其余 8 个未满足固定窗口的稳定结束要求，不能写成没有换道。175 事件中严格源完整的子集仍为 4 个，稳定完成仍为 9/12；ADE／FDE 不受修正影响。Train 长日志完整模型为 1,933/1,961→1,935/1,961；Val 为 939/942，保持不变。

原策略／历史承接策略的道路完成换道率由 53.922／140.541 修正为 **54.747／141.036 次／千车公里**，真实参照仍为 200.475。自主发起率、速度／时距 JSD 和原始运动均未改变。这是计量修正，不能作为模型性能提升。

重算覆盖 19,659 条已存事实执行记录（Test 5,772、Train 9,805、Val 4,082）及 576 次已存道路运行；294 条受控干预轨迹的完成标签不变。先复现旧标签，再使用修正识别器；没有新增道路积分。Test 沿用开发诊断后的资料，不称新盲测。

## 数值与复核

- [逐执行新旧标签](event_labels.csv)、[分组汇总](summary.csv)、[修正事实表](factual_corrected_event_runs.csv)及[事实汇总](factual_corrected_summary.json)。
- [修正道路逐运行表](road_corrected_runs.csv)、[录像等权表](road_corrected_recording_metrics.csv)、[道路配对汇总](road_corrected_paired_summary.json)及[合并机动标签](road_maneuver_events.csv)。
- [历史事实核查](verification.json)、[历史道路核查](road_verification.json)，图件身份见[统一清单](../../figures/figure_manifest.json)。
- 原识别器直接读取[原执行源码](../source_snapshot.zip)中的 `hierarchical_world_model/src/npc_experiments/lateral.py`，逐字节相同的单独识别器包已删除；`audit_execution_sources.zip` 保留整理前评价源码。`asset_freeze.json` 保存 10 项原资产的 SHA256。归档身份中的旧路径用于追溯当时执行；现行源码使用本目录。

使用 tread 环境执行 `python hierarchical_world_model/highD/audit_maneuver_completion.py verify`，检查原始轨迹哈希、分母、完成数、冻结资产与图件。需要重算时依次执行该入口的 `factual`、`road`、`summarize` 阶段；它们只读已存轨迹，不训练模型、不仿真、不发布策略。

10 项冻结资产中，7 项直接逐字节核验。`mobil.json` 的 `selection_report` 和 `selection.json` 的 `evidence.npc_calibration` 迁至 `model_assets/selection_history.json`，复核时在内存中还原旧链接并验证原文件摘要。世界配置从[执行快照](../../interaction/execution_source_snapshot.zip)取得原 YAML，先验证原始摘要，再按[迁移清单](../../../../../storage_migration.json)解析时序缓存和源 schema 的路径，逐字段比对当前配置。动力学、策略及其他配置字段的变化均会使验证失败。

逐帧轨迹位于 `raw/` 和事实回归目录。复核入口按 `input_files.json` 中的原路径和 SHA-256 读取轨迹，`long_development_event_runs.csv` 提供 Train 与 Val 的原标签。
