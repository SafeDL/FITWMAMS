# 长尾场景条件 Flow

highD、rounD、exiD 和 inD 各自在本域录像上拟合三阶段 Flow。highD 用自回归样条，三个曲线道路数据集用样条耦合。两类模型的条件初态与运动结点均使用本目录随附的 `nflows` 库。[highD 入口](highD/__main__.py) · [rounD 训练](rounD/staged_flow.py) · [exiD](exiD/) · [inD](inD/) · [共用训练](src/curved_flow.py) · [nflows 源码与许可](nflows/)

将 EVT 筛出的长尾场景建成可采样的条件分布，为世界模型提供初始交通状态和稀疏位置结点：

```text
p(M) · p(C0 | M) · p(K | C0,M)
```

- `M`：六个背景车槽位是否有车。
- `C0`：自车初始速度及背景车相对位置、速度，共 26 维。
- `K`：六辆背景车在 2、4、5.96 秒的位置结点，共 36 维。
- `D`：七辆车的长宽，按 `M` 从尾部经验分布采样，不进入 Flow 损失。

最终模型使用全部尾部事件拟合目标分布，另用录像级五折检查折外表现。采样结果 `(M,C0,K,D)` 交给 [Diffusion](../diffusion/README.md) 构造软计划。

活动生成入口按实际旋转车框修正初态；组合世界时进一步施加固定道路边界，再以最终 C0 条件生成 K。给定初态的入口拒绝非法 C0。投影及无法表示状态的拒绝属于生成分布的一部分，原始 Flow 因子密度不等于投影后的精确密度；[修复复测](../results/ads/highD/validation/road_geometry/README.md)保留原始无效率、修正幅度与拒绝记录。

| 代码 | 用途 |
| --- | --- |
| `src/data.py`、`src/features.py` | 共享场景条件、录像划分和初态提取 |
| `src/constraints.py`、`src/transforms.py` | 位置结点与模型坐标转换 |
| `src/scenario.py`、`src/model.py` | 分布模型、采样和权重加载 |
| `src/train.py`、`src/evaluation.py`、`src/metrics.py` | 全量拟合、五折评测和分布检查 |
| `tests/` | 条件分解、归一化与物理投影检查 |

运行接口直接使用 `DirectScenarioFlow.sample_scenarios()`；固定初态时使用 `sample_constraints()`；配对测试可通过 `sample_constraints_from_base_randomness()` 提供相同随机输入。世界模型统一调用这些方法。

在项目根目录运行 `python -m normalizing_flow.highD verify` 可复核已发布的 highD 结果。它读取冻结权重和 2,964 个历史样本，把当前投影逐值对照已保存的车框复测结果，并检查当前采样器在同一种子下两次生成的各项输出。投影规则变更及原始样本的几何缺陷见[复测记录](../results/ads/highD/validation/road_geometry/README.md)。

以下命令按 [highD 长尾配置](highD/tail.yaml) 准备数据、训练和生成评测结果。

```bash
conda activate tread
python -m normalizing_flow.highD prepare
python -m normalizing_flow.highD train
python -m normalizing_flow.highD evaluate
```

自然分布使用 [highD 自然配置](highD/natural.yaml)，运行 `python -m normalizing_flow.highD train-natural`。预处理、车辆模式与尺寸支持均使用 Train＋Val，训练轮数取自配置的 `training.epochs`，权重和训练报告保存到 `results/normalizing_flow/highD/natural/`。

`prepare` 生成[全量共享场景条件](../natural_dataset/highD/prepared/README.md)，长尾模型训练时选择 EVT 尾部。正式权重、固定种子样本、拟合与五折评测见[结果说明](../results/normalizing_flow/highD/README.md)。

exiD 和 inD 分别用 `python -m normalizing_flow.exiD verify` 与 `python -m normalizing_flow.inD verify` 核对各自三阶段 Flow、观测清单及自然 Flow 的录像隔离。用 `train` 构建和训练所选域。

运行 `python -m normalizing_flow.src.curved_flow_evidence exiD` 或 `inD` 生成冻结权重的提案分布和固定初态证据。每类模型按拟合母集的地图分层比例抽取 2,048 份提案，各层抽取 4 个可投影的观测初态并各复采 32 组结点。长尾参照使用正式尾部拟合母集，自然参照使用 Train＋Val。投影前后合法率、边缘距离与配对轨迹离散度存在各域结果目录。运行 `python -m normalizing_flow.src.plot_distribution_evidence` 从已保存证据重绘三曲域图件，rounD 同时保留单阶段对照。[图件](../figures/normalizing_flow/)
