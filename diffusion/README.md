# 背景车轨迹扩散模型

模型以结构、初态与稀疏位置结点为条件，预测相对 PCHIP 插值轨迹的位置残差，生成约 6 秒的背景车标称参考轨迹。训练与标准化仅用合格 Train 观测并保留尾部，Val 选择权重与解码配置。Test 重建给定实测结点，场景生成使用 [Flow](../normalizing_flow/README.md) 采样的结点，轨迹交给[分层交通世界](../hierarchical_world_model/README.md)跟踪。

[自然驾驶数据集](../natural_dataset/README.md) · [highD 共享数据](../natural_dataset/highD/prepared/README.md) · [四域重建结果](../results/diffusion/dataset_comparison/paired_reference_accuracy.csv)

## 实现与结果

| 子目录 | 内容 | 入口 / 产物 |
| --- | --- | --- |
| [shared/](shared/) | 非直道路网共用的噪声调度、时间步编码与 `MaskedResidualDiffusion`（18 步采样） | [schedule.py](shared/schedule.py) · [masked_residual.py](shared/masked_residual.py) |
| [highD/](highD/) | 68 维 `C0/M/K` 条件与 149 步 Transformer（50 步 DDIM）、切入索引、训练与复核 | [config.yaml](highD/config.yaml) · [highD 结果](../results/diffusion/highD/README.md) |
| [exid_ind/](exid_ind/) | `exiD`（45 轮）与 `inD`（余弦调度 + EMA、等渗单调投影与 0.50 零潜变量解码）共用 Frenet 管线 | [exiD 协议](../results/diffusion/exiD/reference_test_protocol.json) · [inD 解码选择](../results/diffusion/inD/reference_val_selection.json) |
| [rounD/](rounD/) | 环岛路网 Frenet 训练、Val 残差强度选择、0.50 锚定平滑与地图回退消融 | [rounD 结果](../results/diffusion/rounD/README.md) |
| [comparison/](comparison/) | 四域多抽统计补齐、中位增益／退化案例重放与科研图绘制 | [四域源表](../results/diffusion/dataset_comparison/paired_reference_accuracy.csv) · [图件](../figures/diffusion/) |
| [tests/](tests/) | highD 契约／续训与路线单调投影、配对校验及 Val 选择单元测试 | [test_diffusion.py](tests/test_diffusion.py) |

## 运行与核对

在仓库根目录激活 `tread`。训练需要对应数据与计算设备，评价和绘图会写入结果。highD 的冻结结果可直接查阅[数据约定](../results/diffusion/highD/dataset_contract.json)与[评价摘要](../results/diffusion/highD/evaluation_summary.json)。

| 任务 | 命令 |
| --- | --- |
| highD 预处理、训练与评价 | `python -m diffusion.highD.prepare`、`python -m diffusion.highD.train`（续训加 `--resume`）、`python -m diffusion.highD.evaluate` |
| exiD、inD 训练与冻结复核 | `python -m diffusion.exid_ind.reference exiD verify` / `inD verify`（训练将 `verify` 改为 `train`） |
| exiD、inD 留出统计与解码选择 | `python -m diffusion.exid_ind.evaluation exiD` / `inD`（`inD` Val 选解码器加 `--split val`） |
| rounD 训练、强度选择与消融 | `python -m diffusion.rounD.reference`、`python -m diffusion.rounD.ablation`、`python -m diffusion.rounD.anchored_ablation --scope val`（或 `test`） |
| highD、rounD 多抽统计 | `python -m diffusion.comparison.multidraw highD` / `rounD` |
| 案例重放与图件重绘 | [案例轨迹](comparison/case_evidence.py) · [诊断样例](comparison/diagnostic_cases.py) · `python -m diffusion.comparison.plot_diagnostics`（只重绘四域对照加 `--comparison`） |
| 单元测试 | `python -m pytest -q diffusion/tests` |

四域同窗评价按冻结参考名单匹配交通响应窗口。生成逐窗误差见 [highD 重放](comparison/highway_draw_replay.py)与[匝道、环岛和交叉口重放](comparison/curved_draw_replay.py)。已有逐窗文件时，调用 [matched_windows.py](comparison/matched_windows.py) 的 `matched_tables()` 可在内存中复算[匹配数量](../results/diffusion/dataset_comparison/matched_counts.csv)、[分录像结果](../results/diffusion/dataset_comparison/matched_by_recording.csv)与[汇总分数](../results/diffusion/dataset_comparison/matched_scores.csv)。

[四域同窗重建](../results/diffusion/dataset_comparison/paired_reference_accuracy.csv)给定实测位置结点，衡量插值与残差解码的误差，不能解释为仅凭历史预测未来的精度。四域首个随机样本的平均位移误差均高于 PCHIP。多抽均值、零潜变量和实际部署解码须分开报告。

同窗评价基于各域冻结窗口、位置结点与可见时段，非直道路网的 ADE 按观测帧加权、FDE 取背景车末个可见帧，rounD 单列地图回退结果。[exiD 资产](../results/diffusion/exiD/assets.json) · [inD 资产](../results/diffusion/inD/assets.json) · [inD 协议](../results/diffusion/inD/reference_test_protocol.json)

## 事实精度与条件多样性

[四域图](../figures/diffusion/dataset_comparison/position_scores.png) · [按录像重抽的源表](../results/diffusion/dataset_comparison/position_scores.csv) · [逐窗复算](comparison/distribution_score.py)

固定实测结点和有效 NPC 帧，以同一窗的候选位置 $x_1,\ldots,x_K$ 和事实坐标 $y$ 为输入。令 $D$ 为所有不同样本对的平均欧氏距离，$A$ 为各次采样到事实位置的平均距离。按[能量分数的定义](https://arxiv.org/pdf/1507.03479#page=7)，独立同分布抽样时的估计量为 $A-D/2$，有限等权候选集本身的分数为 $A-(K-1)D/(2K)$，均越低越好。确定性预测的分数退化为其 ADE。这里先按位置评分再平均，无法据此确定整条轨迹的时间相关性或多车联合分布。highD 按窗等权，其他域按可见 NPC 帧加权。rounD 为强度 0.50 的锚定分支，实际部署的地图回退均值另列。

| 域 | 窗 × 候选 | PCHIP ADE | 零潜变量 ADE | 第一抽 ADE | 候选间距 | 有限集分数 | 独立抽样分数相对 PCHIP 的差值及 95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| highD | 9,841 × 16 | 4.31 | 4.17 | 5.27 | 4.32 | 3.25 | −1.20 [−1.23, −1.17] |
| exiD | 960 × 8 | 15.18 | 13.80 | 19.20 | 16.46 | 11.95 | −4.25 [−5.02, −3.62] |
| rounD | 3,154 × 8 | 30.15 | 28.36 | 31.65 | 14.86 | 25.18 | −5.89 [−6.26, −5.57] |
| inD | 384 × 8 | 23.97 | 23.70 | 24.94 | 7.14 | 21.75 | −2.67 [−3.00, −2.32] |

单位均为 cm。每域以整录像配对重抽 10,000 次，rounD 仅 4 段录像，区间对新路网的代表性有限。第一抽在四域均比 PCHIP 误差大。零潜变量的点重建与整组候选的位置分布各有证据。随机解码的多样性不能直接归给仅部署确定性解码的分支。最佳抽样使用事实真值挑选，只作覆盖诊断。

以下命令按数据集计算位置分数并汇总。已有 Test 分析按冻结回归解释。

```bash
for domain in highD exiD rounD inD; do
    python -m diffusion.comparison.distribution_score --dataset "$domain"
done
python -m diffusion.comparison.distribution_score
```
