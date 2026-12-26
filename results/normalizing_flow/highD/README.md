# highD 长尾与自然先验 Flow

`checkpoints/`、`reports/` 和 `samples/` 保存长尾分布结果；科研图统一位于根目录 `figures/normalizing_flow/highD/`，`natural/` 保存自然交通分布模型。两者使用相同 Flow 结构，但分别拟合、分别保存权重及统计。

长尾模型使用全部 2,964 条 EVT 尾部事件拟合 `p(M) p(C0|M) p(K|C0,M)`。车辆尺寸 `D` 按车辆存在模式从经验分布采样，不参与 Flow 训练。

| 文件或目录 | 内容 |
| --- | --- |
| `checkpoints/scenario_flow.pt` | 全部尾部事件拟合的正式权重 |
| `reports/training_summary.json`、`reports/training_history.csv` | 训练设置与记录 |
| [evaluation_summary.json](reports/evaluation_summary.json) | 目标分布拟合、对照方法与物理约束检查 |
| [cross_validation.json](reports/cross_validation.json) | 按录像分组的五折评测，与最终全量拟合分开 |
| `samples/` | 固定种子生成的场景条件 |
| [figures/](../../../figures/normalizing_flow/highD) | 拟合与评测 PNG |

当前样本分布指标优于 Gaussian 和 GMM-8，但五折密度似然并未领先；`D` 的统计衡量经验重采样，不是 Flow 拟合精度。具体数值以报告为准。

2026-11-10 完整车身核查发现，旧物理报告使用未旋转车框，不能代表实际仿真几何合法率。活动代码已修复并加入固定道路约束；冻结样本中的 5 个重叠、168 个背景越界，以及投影和拒绝结果见[修复复测](../../ads/highD/validation/road_geometry/README.md)。旧样本、权重和统计保持原值，新分布不冒充原冻结评价结果。

按 `id` 复查闭环轨迹时，分别查阅[主轮 30 次执行](../../ads/highD/validation/road_geometry/executions.json)与[道路补充轮 2 次执行](../../ads/highD/validation/road_geometry/road_executions.json)。初态投影通过后，仍需检查整段执行中的背景车越界。

输入放在共享数据目录，运行入口见 [normalizing_flow](../../../normalizing_flow/README.md)。

`natural/` 使用 Train＋Val 的全部 85,904 个自然片段，不做 EVT 筛选，训练 20 轮。权重位于本地 `natural/checkpoints/scenario_flow.pt`，数据结构、训练摘要和历史记录集中在 [natural/reports/](natural/reports/)。它构成自然生成分布 $Q_{\mathrm{natural}}$ 的初态与结点分布，结合冻结 Diffusion 和世界模型用于自然生成评价及能力保持材料。Test 不参与这个 Flow 的拟合。

在仓库根目录激活 `tread`，运行 `python -m normalizing_flow.highD verify` 核对长尾权重、场景条件、采样结果与几何复测。自然先验训练使用单独的[配置](../../../normalizing_flow/highD/natural.yaml)。
