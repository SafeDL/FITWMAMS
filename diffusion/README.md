# 背景车轨迹扩散模型

以结构、初态与稀疏位置结点为条件，在 PCHIP 名义轨迹上预测约 6 s 背景车位置残差与软计划；标准化和训练仅用合格 Train 观测（保留尾部），Val 选权重与解码配置，Test 重建用实测结点、场景生成用 Flow 采样结点并交由分层交通世界跟踪与交接。[自然驾驶数据集](../natural_dataset/README.md) · [highD 共享数据](../natural_dataset/highD/prepared/README.md) · [场景条件 Flow](../normalizing_flow/README.md) · [分层交通世界](../hierarchical_world_model/README.md)

| 子目录 | 内容 | 入口 / 产物 |
| --- | --- | --- |
| [shared/](shared/) | 跨曲域共用的噪声调度、时间步编码与 `MaskedResidualDiffusion`（18 步采样） | [schedule.py](shared/schedule.py) · [masked_residual.py](shared/masked_residual.py) |
| [highD/](highD/) | 68 维 `C0/M/K` 条件与 149 步 Transformer（50 步 DDIM）、切入索引、训练与复核 | [config.yaml](highD/config.yaml) · [highD 结果](../results/diffusion/highD/README.md) |
| [exid_ind/](exid_ind/) | `exiD`（45 轮）与 `inD`（余弦调度 + EMA、等渗单调投影与 0.50 零潜变量解码）共用 Frenet 管线 | [exiD 协议](../results/diffusion/exiD/reference_test_protocol.json) · [inD 解码选择](../results/diffusion/inD/reference_val_selection.json) |
| [rounD/](rounD/) | 环岛路网 Frenet 训练、Val 残差强度选择、0.50 锚定平滑与地图回退消融 | [rounD 结果](../results/diffusion/rounD/README.md) |
| [comparison/](comparison/) | 四域多抽统计补齐、中位增益／退化案例重放与科研图绘制 | [四域源表](../results/diffusion/dataset_comparison/paired_reference_accuracy.csv) · [图件](../figures/diffusion/) |
| [tests/](tests/) | highD 契约／续训与曲域单调投影、配对校验及 Val 选择单元测试 | [test_diffusion.py](tests/test_diffusion.py) |

| 任务 | 命令（项目根目录 `tread` 环境） |
| --- | --- |
| highD 预处理到复核 | `python -m diffusion.highD.prepare`、`train`（中断加 `--resume`）、`evaluate`、`verify`，依次执行 |
| exiD、inD 训练与冻结复核 | `python -m diffusion.exid_ind.reference exiD verify` / `inD verify`（训练将 `verify` 改为 `train`） |
| exiD、inD 留出统计与解码选择 | `python -m diffusion.exid_ind.evaluation exiD` / `inD`（`inD` Val 选解码器加 `--split val`） |
| rounD 训练、强度选择与消融 | `python -m diffusion.rounD.reference`、`python -m diffusion.rounD.ablation`、`python -m diffusion.rounD.anchored_ablation --scope val`（或 `test`） |
| highD、rounD 多抽统计 | `python -m diffusion.comparison.multidraw highD` / `rounD` |
| 案例重放与图件重绘 | 先运行 `python -m diffusion.comparison.case_evidence` 和 `python -m diffusion.comparison.diagnostic_cases`，再运行 `python -m diffusion.comparison.plot_evidence` 和 `python -m diffusion.comparison.plot_diagnostics` |
| 单元测试 | `python -m pytest -q diffusion/tests` |

同窗评价基于各域冻结窗口、位置结点与可见时段，曲域 ADE 按观测帧加权、FDE 取背景车末个可见帧，rounD 单列地图回退结果。[exiD 资产](../results/diffusion/exiD/assets.json) · [inD 资产](../results/diffusion/inD/assets.json) · [inD 协议](../results/diffusion/inD/reference_test_protocol.json)
