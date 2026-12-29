# 自然驾驶数据与风险事件

各域按录像读取车辆轨迹并构建约 6 秒的交互窗口。共享算子在自车航向系计算旋转安全包络侵入，按峰值和累计暴露汇总窗口风险。正式 POT–GPD 标定使用完整合格事件母集。外推诊断按整录像隔离，用 Train＋Val 拟合、留出录像检查目标超越率。[自然驾驶数据集](../natural_dataset/README.md) · [四域标定表](../results/evt/dataset_comparison/calibration.csv)

[风险分层](shared/risk_bands.py)用于划分场景风险区间。复核 highD 留出录像的概率标定与 ADS 失效发现时，分别读取[尾部校准](../results/evt/highD/risk_validation/tail_calibration.csv)与[源事件对照](../results/evt/highD/risk_validation/source_method_comparison.csv)。

| 子目录 | 内容 | 入口 / 产物 |
| --- | --- | --- |
| [shared/](shared/) | 四域共用的旋转安全包络风险、Lanelet2 几何、种子与摘要、POT–GPD 标定与 IO 工具 | [safety_envelope_risk.py](shared/safety_envelope_risk.py) · [multi_topology_evt.py](shared/multi_topology_evt.py) · [recording_split.py](shared/recording_split.py) |
| [highD/](highD/) | highD 读取、预处理、自然窗口、EVT、事件库与源事件实验（统一直道行驶方向，25 Hz 下 150 个状态点，起点确定六个背景槽位） | [`__main__.py`](highD/__main__.py) · [config.yaml](highD/config.yaml) · [natural_segments.py](highD/natural_segments.py) · [event_bank.py](highD/event_bank.py) |
| [exid_ind/](exid_ind/) | exiD（93 段录像，60 m 邻域）与 inD（33 段录像，30 m 邻域）共用的 Lanelet2 路网、分隔车道判断、槽位提取与标定 | [configs.yaml](exid_ind/configs.yaml) · [carriageways.py](exid_ind/carriageways.py) · [lanelet_graph.py](exid_ind/lanelet_graph.py) · [curved_slots.py](exid_ind/curved_slots.py) |
| [rounD/](rounD/) | Neuweiler 22 段录像的入环、环内和出环窗口、路网与风险排序对照 | [events.py](rounD/events.py) · [road.py](rounD/road.py) · [risk_comparison.py](rounD/risk_comparison.py) |
| [comparison/](comparison/) | 四域标定选型、POT 拟合与留出诊断 | [选型入口](comparison/refit_evt.py) · [EVT 图件](../figures/evt/) |
| [tests/](tests/) | 风险算子、EVT、事件库、自然窗口、Lanelet2 与 rounD 对照单元测试 | [test_process_dataset.py](tests/test_process_dataset.py) |

## highD 数据与事件库

在仓库根目录激活 `tread`。只核对结果时查阅[事件与标定结果](../results/evt/highD/README.md)和[数据用途审计](../natural_dataset/highD/prepared/data_usage_audit.json)。以下是构建流程，需要原始录像并会写入事件库和共享缓存。路径及默认参数见 [config.yaml](highD/config.yaml)。

```bash
python -m process_dataset.highD extract
python -m process_dataset.highD fit-evt
python -m normalizing_flow.highD prepare
python -m process_dataset.highD prepare-sequences
python -m process_dataset.highD build-event-bank
```

流程依次保存自然窗口、EVT 标定、场景条件、时序缓存和完整尾部事件库。重建时序缓存用 `python -m process_dataset.highD prepare-sequences --rebuild`。[共享缓存](../natural_dataset/highD/prepared/README.md) · [highD 风险结果](../results/evt/highD/README.md)

## 其他数据集与标定汇总

| 任务 | 实现或命令 | 结果 |
| --- | --- | --- |
| 匝道与交叉口标定 | `python -m process_dataset.exid_ind.calibrate_topology_evt exiD`，交叉口使用 `inD` | [exiD](../results/evt/exiD/evt_test_calibration.csv) · [inD](../results/evt/inD/evt_test_calibration.csv) |
| 环岛事件提取 | `python -m process_dataset.rounD.events` | [rounD 源事件对照](../results/evt/rounD/comparison/README.md) |
| 四域汇总 | `python -m process_dataset.exid_ind.calibrate_topology_evt summary` | [校准](../results/evt/dataset_comparison/calibration.csv) · [交互构成](../results/evt/dataset_comparison/interaction_counts.csv) |
| highD 源事件验证 | [实验实现](highD/run_risk_construction.py) · [风险计算](shared/risk_construction.py) | [历史协议、统计与复核条件](../results/evt/highD/risk_validation/README.md) |

运行 `python -m pytest -q process_dataset/tests` 检查处理与标定逻辑。构建和汇总命令会写结果文件。

### 逐域拟合与录像留出

[最大值外推回测](comparison/tail_extrapolation.py)将原五档标定与样本最大值以外的预测分开。在 `tread` 中运行 `python -m process_dataset.comparison.tail_extrapolation`。[逐折表](../results/evt/dataset_comparison/tail_extrapolation.csv)中 `frozen` 用 Train＋Val 重拟合，对齐旧 Test 的千分之一水平与命中数。`small_fit` 在开发录像内按原五折每次拟合一折、评价其余四折。评价录像跨轮重复。以拟合最大值为固定查询点，对照 GPD、同阈值指数尾、经验生存率与秩基线。另查 $1/(2n_{\rm fit})$ 水平是否越过最大值和是否在评价录像命中。支持外事件单列并保留在实测分母中。旧 Test 四域均未观测到超过拟合最大值的事件。回测保留原事件库和参数。结果见[外推回测记录](../doc/EXPERIMENTS.md#61-哪些组件解释了前面的变化)，超过拟合最大值的条件见[风险标尺证明](../lean4/TailRisk.lean)。

下面的原始诊断图对应已冻结的生成器训练口径。新筛选使用[四域选型表](../results/evt/dataset_comparison/selection.csv)。四域都以 Train＋Val 拟合的评估副本作图。highD 的合图将阈值扫描与 200 次整录像重选排在左列，右列展示尾部拟合、分位数对照、逐录像超阈率和五档留出校准。其余三域的合图左列给出平均超额、形状参数、千分之一水平与超额 Q–Q，右列给出拟合生存曲线、留出生存曲线、逐录像 1% 水平命中率和五档校准。各域的风险分布图单独使用全母集标定。阴影为以录像为单位重抽 10,000 次的逐点 95% 区间，未重估拟合参数。对数轴上阴影下界触零时裁到 0.35 个窗口，原值在各域 `heldout_tail_survival.csv`。主库采样仍使用全母集标定，highD 原 `gpd_diagnostics.png` 保留其原有用途。

| 数据集 | 评估图 | 留出录像 | 1% 水平实测 | 0.1% 水平实测 | 五档平均绝对误差（百分点） |
| --- | --- | ---: | ---: | ---: | ---: |
| highD | [阈值、拟合与验证](../figures/evt/highD/evt_reliability.png) · [留出](../figures/evt/highD/heldout_tail_diagnostics.png) | 9 | 122/10,151 | 9/10,151 | 0.0878 |
| exiD | [全量分档](../figures/evt/exiD/exid_risk_tail.png) · [阈值、拟合与留出](../figures/evt/exiD/evt_reliability.png) | 15 | 333/23,741 | 46/23,741 | 0.2838 |
| rounD | [全量分档](../figures/evt/rounD/round_risk_tail.png) · [阈值、拟合与留出](../figures/evt/rounD/evt_reliability.png) | 4 | 48/3,169 | 3/3,169 | 0.2898 |
| inD | [全量分档](../figures/evt/inD/ind_risk_tail.png) · [阈值、拟合与留出](../figures/evt/inD/evt_reliability.png) | 6 | 98/12,735 | 8/12,735 | 0.1098 |

[五档计数和区间](../results/evt/dataset_comparison/calibration.csv)显示，名义 0.1% 在 exiD 实测约 0.194%，在 inD 约 0.063%。rounD 最稀有档仅 3 个超越窗。对最深尾部应同时给出实际分母、阈值敏感性和支持边界。自动化的可验证目标是给定目标频率后选取阈值、标出可用范围并回查留出误差。固定风险值的单调映射保持排序，等量筛选不自动得到更多 ADS 失效。

### 四域重新标定与同地点对照

[当前筛选规则](../results/evt/dataset_comparison/selection.csv) · [图](../figures/evt/dataset_comparison/refit.png) · [比较分母、损失和区间](../results/evt/dataset_comparison/refit.csv) · [实现](comparison/refit_evt.py) · [下游复验](../results/ads/dataset_comparison/README.md#四域控制余量筛选与修复回归)

每个域只向场景筛选提供一套参数。按 Train＋Val 整录像五折，逐折重拟合原稳定性选阈规则和 POT 候选。候选尾部比例为 2.1%、2.5%、3%、4%、5%、7.5%、10%、15%、20%，比较自由形状 GPD 和指数子模型。全局与地点分位数的地点权重取 0、0.5、1。局部超越数少于 80 或实际尾部比例不覆盖 2% 时回退全局。rounD 只有一个地点，机动分组仅作诊断。

先要求五折平均超越误差不超过原规则，再在合格的 EVT 中最小化五折平均分位损失。五个目标超越率为 2%、1%、0.5%、0.2%、0.1%，分位损失按超越率倒数加权。保留原规则参与竞争，所以开发折的两项选择指标均不会高于原值。这个约束只保证选型样本内的比较。既有 Test 仅作回顾性回归，未按 Test 排名选型。

| 域 | 筛选使用的 EVT | 开发折误差，原 → 选中 | Test 误差，原 → 选中 | 母集 1% 水平命中窗，原 → 选中 |
| --- | --- | ---: | ---: | ---: |
| [highD](../results/evt/highD/refit_parameters.csv) | 全域稳定性选阈 GPD | 0.1949 → 0.1949 | 0.0878 → 0.0878 | 975 → 975 |
| [exiD](../results/evt/exiD/refit_parameters.csv) | 7 地点 GPD，4% | 0.1915 → 0.1812 | 0.2838 → 0.0883 | 1,605 → 1,564 |
| [rounD](../results/evt/rounD/refit_parameters.csv) | 全域稳定性选阈 GPD | 0.2051 → 0.2051 | 0.2898 → 0.2898 | 177 → 177 |
| [inD](../results/evt/inD/refit_parameters.csv) | 4 地点 GPD，5% | 0.2141 → 0.1902 | 0.1098 → 0.0684 | 748 → 765 |

误差为五档超越率的平均绝对误差，单位为百分点。highD 的 2.1% GPD 和 rounD 的 3% 指数模型虽有较低开发分位损失，但开发折误差分别为 0.1967 和 0.2059，均高于原值。rounD 的该候选 Test 误差为 0.2835。inD 的同地点经验分位 Test 误差为 0.0149，低于所选 EVT。exiD、inD 所选模型相对原模型的 Test 误差差值按录像配对重抽 10,000 次，95% 区间均覆盖零。现有证据支持按地点自动校准的可行性，未知地点的收益尚待验证。

**下游接口。** 固定上述配置后用全母集重估源风险水平，`refit_parameters.csv` 只保存生效的一套模型及必要的整体回退行，组号 −1 代表整体。`challenge_levels` 将 `z100` 传给开发场景筛选。未选中配置只在复核表中保留拟合指标。`threshold_selection_cv.csv` 的 `selected` 为最终选择，`grid_winner` 仅表示原候选网格中的最低损失方案。`refit_by_recording.csv` 记录各评估副本在 Test 的分母和超越计数。跨域执行表的 `heldout_evt_mae_pp` 对应冻结事件库，`screening_heldout_evt_mae_pp` 对应筛选规则。

拟合起点 $u$ 用于确定统计超额，1% 风险水平 $z_{100}$ 用于标记场景。直接把分地点拟合起点替换到原训练库会改变 exiD 4,466 个和 inD 1,406 个窗口的尾部归属。因此原事件库、训练条件、权重和独立面板继续使用冻结输入，新的地点标定只接入生成后筛选。[只换 1% 线的配对回归](../results/ads/dataset_comparison/README.md#只更换-evt-筛选线的下游检查)发现 exiD 复验碰撞减少，inD 复验总数和碰撞数都下降。分地点标定本轮限于开发，正式任务保留原输入。

### 只用开发录像的嵌套验证

[外层五折表](../results/evt/dataset_comparison/nested.csv) · [计算脚本](comparison/nested_evt.py)。外层每次留出一批完整录像，内层用另外四批重新执行上述选型，包括原稳定性规则。每段开发录像只在一个外层验证折出现。统计五折各自误差的平均值，避免相反偏差在合并计数中抵消。外层重选与用全部开发录像选择一次的模型可以不同。

| 域 | 开发录像 | 原稳定性规则 | 整体经验 | 同地点经验 | 完整选型 |
| --- | ---: | ---: | ---: | ---: | ---: |
| highD | 51 | 0.1949 | 0.1992 | — | 0.1928 |
| exiD | 78 | 0.1915 | 0.1839 | 0.1849 | 0.1854 |
| rounD | 18 | 0.2051 | 0.2233 | — | 0.2018 |
| inD | 27 | 0.2141 | 0.2025 | 0.1833 | 0.2051 |

逐折阈值、超越数和分组在各域 `nested_by_recording.csv`。外层误差的点估计均略低于原稳定性规则，highD 和 rounD 外层加权分位损失略高。
