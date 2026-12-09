# 背景车轨迹扩散模型

四个数据集各有入口和独立权重。exiD 与 inD 共用掩码 Frenet 残差训练器。用 `python -m diffusion.exiD verify` 和 `python -m diffusion.inD verify` 核对相应权重、窗口清单及 Train/Val 隔离。环岛模型沿路由预测 Frenet 残差，生成的名义参考交给交通世界检验可执行性。[highD 训练](highD/train.py) · [rounD 参考](rounD/reference.py) · [环岛跟踪检验](../hierarchical_world_model/rounD/reference_feasibility.py)

根据初始状态 `C0`、车辆存在标记 `M` 和稀疏位置结点 `K`，生成最多六辆背景车未来 5.96 秒的位置软计划，共 149 个未来位置点。

PCHIP（Piecewise Cubic Hermite Interpolating Polynomial，分段三次 Hermite 保形插值）把初始位置和稀疏位置结点连成名义轨迹。扩散模型在名义轨迹上生成位置残差，合成软计划。highD 的 68 维条件只编码 `C0/M/K`。软计划由[世界模型](../hierarchical_world_model/README.md)的确定性跟踪器执行，需要调整时一次性交给 NPC 策略。自车由 ADS 或回放控制。

训练和标准化使用全部自然驾驶 Train，Val 选择权重，Test 评估，空车位的输入置零。数据直接读取[共享数据](../natural_dataset/highD/prepared/README.md)，本目录不复制轨迹。自然 Test 给定真实结点，衡量结点之间的重建精度；生成场景则使用 Flow 采样的结点。

| 代码 | 用途 |
| --- | --- |
| `src/data.py` | 共享数据读取、条件编码、参考与残差转换 |
| `src/model.py` | 条件编码器、去噪模型和采样 |
| `src/train.py`、`src/evaluation.py` | 训练、权重加载与评测 |
| `tests/` | 条件、数据划分和轨迹转换检查 |

参数见 [`config.yaml`](config.yaml)，在项目根目录依次运行：

```bash
conda activate tread
python diffusion/highD/prepare.py
python diffusion/highD/train.py
python diffusion/highD/evaluate.py
python diffusion/highD/verify.py
```

`prepare.py` 生成标准化参数与切入评测索引；中断后可用 `train.py --resume` 续训。当前正式权重与完整 Test 评测见[结果说明](../results/diffusion/highD/README.md)，动作执行评测见[世界模型结果](../results/hierarchical_world_model/highD/README.md)。数值以对应报告为准。

exiD 和 inD 的每段 Test 录像按固定规则抽取 64 个含背景车的窗口，各臂共用实测位置结点、地图和可见时段。ADE 按观测车帧加权，FDE 按背景车末个可见帧计算。rounD 的回归还比较地图回退、方向性残差与实际道路跟踪。[rounD 回归](../results/diffusion/rounD/README.md)

inD 修复使用 21 段 Train 录像的 7,363 窗进行 22,000 次更新。余弦学习率和 EMA 权重按 Val 损失选中第 87 轮，最低损失 0.5514。NPC 沿路坐标在相邻结点间单调投影。六段 Val 录像的 384 窗选中 0.50 倍零潜变量解码。六段 Test 录像的 384 窗中，八抽均值 ADE 为 0.23845 m，PCHIP 为 0.23974 m，5 段录像改善。零潜变量 ADE 为 0.23702 m，6 段全部改善。按冻结配置执行的全窗道路跟踪率由 Val 的 72.14% 提至 72.40%，由 Test 的 66.67% 提至 67.71%，通过 Diffusion 门禁 1。[Val 选型](../results/diffusion/inD/reference_val_selection.json) · [Test 门禁](../results/diffusion/inD/reference_test_protocol.json) · [训练曲线](../figures/diffusion/inD/training_curves.png)

四域配对表保留同窗 PCHIP、均值轨迹、零潜变量、固定单抽、最小 ADE 和两两样本距离。highD 沿用冻结的 9,841 窗及 16 抽，曲域使用 8 抽。exiD 的 960 窗按部署尺度 1.0 只读评估，单抽 ADE 为 19.20 cm，零潜变量比 PCHIP 降低 1.37 cm，录像聚类 95% 区间为 [−1.73, −1.06] cm。rounD 同表列出 3,154 窗的地图回退部署均值。录像聚类区间使用 10,000 次重采样。曲域案例按均值 ADE 差选择正、负组的中位窗口，色带覆盖八抽同帧取值范围。[exiD 评估凭据](../results/diffusion/exiD/reference_test_protocol.json) · [四域配对图](../figures/diffusion/dataset_comparison/paired_reference_accuracy.png) · [配对源表](../results/diffusion/dataset_comparison/paired_reference_accuracy.csv)

```bash
python -m diffusion.src.curved_reference_evidence exiD
python -m diffusion.src.curved_reference_evidence inD
python -m diffusion.src.reference_multidraw highD
python -m diffusion.src.reference_multidraw rounD
python -m diffusion.src.plot_reference_evidence
python -m diffusion.src.reference_case_evidence
python -m diffusion.src.diagnostic_cases
python -m diffusion.src.plot_reference_diagnostics
```

highD 的 `evaluation_diagnostics.png` 与曲域的 `sampling_diagnostics.png` 比较同窗 PCHIP、冻结随机流的首抽和八抽事后最小 ADE。highD 取归档 16 抽的前 8 抽，rounD 取锚定残差，inD 取冻结权重的 0.50 倍锚定抽样臂。分图 a 中 highD 对窗口等权，曲域按观测背景车帧数加权。分图 b 对各窗 ADE 差等权，负值表示更贴近录像。分图 c、d 各取首抽相对 PCHIP 的改善组、劣化组里最接近中位差的窗口，显示每帧观测背景车的平均位置误差与八抽范围。highD 的灰色竖线标记 2、4 秒位置结点，窗末结点为 5.96 秒。曲域参与者的结点随各自可见区间布置。

有 `diagnostic_case_frames.csv` 时可直接绘制采样诊断图。单域诊断可用 `--dataset highD` 等参数。曲域的 `evaluation_diagnostics.png` 展示按残差均值选择的 Frenet 案例。配对总图读取已生成的四域多抽统计。
