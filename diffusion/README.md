# 背景车轨迹扩散模型

扩散模型以结构、初态和稀疏位置结点为条件，在 PCHIP 名义轨迹上预测位置残差。highD 的 68 维条件编码 `C0/M/K`，输出 5.96 秒内六个槽位的背景车软计划。曲域采用路由 Frenet 坐标和参与者活动掩码。exiD 与 inD 共用训练器，并加载各自的冻结权重。[highD 数据与残差转换](src/data.py) · [曲域参考](src/curved_reference.py) · [rounD 参考](rounD/reference.py)

训练和标准化使用合格 Train 观测，Val 用于选权重和解码配置。Test 重建使用实测位置结点，场景生成使用 Flow 采样的结点。交通世界用名义跟踪器执行软计划，根据实际交互交给自主 NPC。[共享数据](../natural_dataset/highD/prepared/README.md) · [交通世界](../hierarchical_world_model/README.md)

| 任务 | 命令或入口 |
| --- | --- |
| highD 预处理到复核 | `python -m diffusion.highD.prepare`、`train`、`evaluate`、`verify`，依次执行 |
| exiD、inD 核对冻结权重 | `python -m diffusion.exiD verify`、`python -m diffusion.inD verify` |
| rounD 名义参考与可执行性 | [参考采样](rounD/reference.py) · [道路跟踪](../hierarchical_world_model/rounD/reference_feasibility.py) |
| 重算曲域配对统计 | `python -m diffusion.src.curved_reference_evidence exiD` 或 `inD` |
| 重算 highD、rounD 的多抽统计 | `python -m diffusion.src.reference_multidraw highD` 或 `rounD` |
| 重绘比较图与逐窗诊断 | 用 `python -m diffusion.src.reference_case_evidence` 和 `python -m diffusion.src.diagnostic_cases` 生成案例数据，再运行 `python -m diffusion.src.plot_reference_evidence` 和 `python -m diffusion.src.plot_reference_diagnostics` |

命令在项目根目录的 `tread` 环境运行。highD 训练参数见配置，训练中断可加 `--resume`。[highD 配置](config.yaml) · [highD 结果](../results/diffusion/highD/README.md) · [rounD 结果](../results/diffusion/rounD/README.md)

同窗评价使用各域冻结的录像窗口、位置结点和可见时段，分列 PCHIP、冻结首抽、事后最佳抽样、样本多样性及部署解码。曲域 ADE 按背景车观测帧加权，FDE 取背景车末个可见帧。inD 的锚定尺度与零潜变量解码由 Val 选定，rounD 单列地图回退结果。[四域源表](../results/diffusion/dataset_comparison/paired_reference_accuracy.csv) · [inD 解码选择](../results/diffusion/inD/reference_val_selection.json) · [exiD 留出协议](../results/diffusion/exiD/reference_test_protocol.json) · [图件](../figures/diffusion/)
