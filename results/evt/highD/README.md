# 自然驾驶风险与 EVT

EVT 在全部 96,055 个自然驾驶片段上统一拟合和筛选，得到 2,964 条尾部事件，供 Flow 建模测试场景分布。

## 文件用途

- `natural_segments.csv`、`natural_risk_traces.npz`：96,055 个清洗片段及逐帧风险；
- [evt_model.json](evt_model.json)、[evt_summary.json](evt_summary.json)：全量拟合模型与摘要；
- `threshold_sensitivity.csv` 保存阈值扫描。[全量拟合六联图](../../../figures/evt/highD/gpd_diagnostics.png)集中展示风险分布、尾部生存函数、平均超额、阈值稳定性、Q–Q 和 P–P；
- `event_bank/`：统一事件表、逐录像选择阈值和摘要；
- `manifests/evt_tail_all.csv`：全部 2,964 个尾部事件，由事件库入口一并导出；
- [原始轨迹回放](../../../figures/evt/highD/playbacks)：25 fps 原速回放原始 highD 轨迹，不是生成式仿真。

后续 Flow 读取同一尾部标签，闭环风险评价读取同一 EVT 模型。阈值及拟合诊断以报告为准，生成顺序见 [process_dataset](../../../process_dataset/README.md)。

## 原始轨迹回放

[尾部回放](../../../figures/evt/highD/playbacks/evt_tail) 保存当前 EVT 尾部中风险最高的五段轨迹；[随机审阅](../../../figures/evt/highD/playbacks/random_audit) 使用种子
`20260813`，保存换道、严格切入和无换道片段各两段。GIF 均为 25 fps、6 秒，
只核查 highD 数据筛选和风险语义，不是生成结果。

## 四数据集整录像留出校准

[校准主表](../dataset_comparison/calibration.csv) 汇总 highD、exiD、rounD 和 inD 在五档目标超越概率上的观测率与按录像重采样的区间。[交互构成](../dataset_comparison/interaction_counts.csv) 给出各域的窗口数和尾部窗口数。使用 `python -m process_dataset.scripts.calibrate_multi_topology_evt summary` 从已有各域结果重算这两张表。
