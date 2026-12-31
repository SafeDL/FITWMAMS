# highD 残差 Diffusion 与背景车轨迹重建

保存 PCHIP 参考轨迹加条件残差扩散模型的权重与评测。输入为 68 维 `C0/M/K`，输出背景车标称参考轨迹。

完整 Test 含 10,151 个场景，其中 9,841 个有有效背景车目标，每个条件生成 16 次。完整指标见 [evaluation_summary.json](evaluation_summary.json)。

在这 9,841 个窗中，直接用相同实测结点做 PCHIP，ADE 为 0.04314 m，残差 Diffusion 的每窗 16 个样本平均 ADE 为 0.05273 m，样本集合均值轨迹的 ADE 为 0.04249 m。原评测的 `zero_latent` 曲线使用全零初始噪声运行同一扩散模型。纯 PCHIP 的逐窗配对和整录像重采样统计见[逐窗数据](pchip_reference_pairs.csv)和[四域汇总](../dataset_comparison/paired_reference_accuracy.csv)。

四域汇总在同一窗口保留首抽 ADE 0.05268 m、16 抽最小 ADE 0.03894 m 和两两样本平均距离 0.04317 m。冻结逐窗归档提供逐抽 ADE，原权重与随机流的只读重放补齐了均值轨迹、零潜变量和样本间距。[四域逐窗源表](reference_multidraw_pairs.csv)

[八抽匹配诊断](../../../diffusion/comparison/matched_windows.py)在这 9,841 窗上统一取前 8 抽。[逐窗重放](../../../diffusion/comparison/highway_draw_replay.py)与 [16 抽评测](../../../diffusion/comparison/multidraw.py)共用批次和随机流。`mean8_ade` 先计算每抽的 ADE 再取平均，均值轨迹的 ADE 则先平均位置再计算误差。

评测给定真实位置结点，衡量结点之间的轨迹重建；固定结点的端点误差不代表未来预测精度。使用当前 Diffusion 的完整 Test 动作执行评测已完成，单独保存在[世界模型结果](../../hierarchical_world_model/highD/README.md)。

文件用途：

- `dataset_contract.json`：数据格式与仅在 Train 拟合的标准化参数。
- `training.json`：训练摘要和逐轮记录。
- `evaluation_summary.json` / `evaluation_per_sequence.npz`：汇总指标、逐场景误差和绘图数据。
- `diagnostic_case_frames.csv`：双栏诊断图中两例的逐帧误差，比较 PCHIP、首抽和前八抽范围。
- `checkpoints/`：唯一最佳 EMA 权重。
- `cohorts/`：切入场景索引及来源说明。
- [highD 图件](../../../figures/diffusion/highD/)：训练曲线和评测诊断两张 PNG。

运行方法见[代码说明](../../../diffusion/README.md)。
