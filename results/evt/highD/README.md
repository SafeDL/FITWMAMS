# highD 自然驾驶风险与极值标定

EVT 在全部 96,055 个自然驾驶片段上统一拟合和筛选，得到 2,964 条尾部事件，供 Flow 建模测试场景分布。

[留出录像校准](risk_validation/tail_calibration.csv)使用 Train＋Val 拟合，在 10,151 个 Test 窗检验超越率。[源事件对照](risk_validation/source_method_comparison.csv)按事件统计失效，每个入选事件执行 4 次。

## 从自然窗口到尾部事件

| 数据 | 用途 |
| --- | --- |
| 本地 `natural_segments.csv`、`natural_risk_traces.npz` | 按片段编号关联自然窗口及逐帧风险。 |
| [拟合模型](evt_model.json) · [全量拟合摘要](evt_summary.json) | 确定正式事件库使用的风险阈值。 |
| [阈值扫描](threshold_sensitivity.csv) · [拟合诊断图](../../../figures/evt/highD/gpd_diagnostics.png) | 检查尾部拟合与参数对阈值的敏感性。 |
| [事件库](event_bank/) · [尾部事件清单](manifests/evt_tail_all.csv) | 关联事件身份、录像及训练分层。 |
| [源事件验证](risk_validation/README.md) | 查看独立评估副本的校准和源事件对照。 |

[数据生成顺序](../../../process_dataset/README.md) · [highD 数据分配](../../../natural_dataset/highD/prepared/README.md#数据分配) · [长尾与自然先验 Flow](../../normalizing_flow/highD/README.md)

## 四数据集整录像留出校准

[校准主表](../dataset_comparison/calibration.csv) 汇总 highD、exiD、rounD 和 inD 在五档目标超越概率上的观测率与按录像重采样的区间。[交互构成](../dataset_comparison/interaction_counts.csv) 给出各域的窗口数和尾部窗口数。使用 `python -m process_dataset.exid_ind.calibrate_topology_evt summary` 从已有各域结果重算这两张表。
