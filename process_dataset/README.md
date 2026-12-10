# 自然驾驶数据与风险事件

各域按录像读取车辆轨迹并构建约 6 秒的交互窗口。共享算子在自车航向系计算旋转安全包络侵入，按峰值和累计暴露汇总窗口风险。正式 POT–GPD 标定使用完整合格事件母集。外推诊断按整录像隔离，用 Train＋Val 拟合、留出录像检查目标超越率。[自然驾驶数据集](../natural_dataset/README.md) · [四域标定表](../results/evt/dataset_comparison/calibration.csv)

| 子目录 | 内容 | 入口 / 产物 |
| --- | --- | --- |
| [shared/](shared/) | 四域共用的旋转安全包络风险、Lanelet2 几何、种子与摘要、POT–GPD 标定与 IO 工具 | [safety_envelope_risk.py](shared/safety_envelope_risk.py) · [multi_topology_evt.py](shared/multi_topology_evt.py) · [recording_split.py](shared/recording_split.py) |
| [highD/](highD/) | highD 读取、预处理、自然窗口、EVT、事件库与源事件实验（统一直道行驶方向，25 Hz 下 150 个状态点，起点确定六个背景槽位） | [__main__.py](highD/__main__.py) · [config.yaml](highD/config.yaml) · [natural_segments.py](highD/natural_segments.py) · [event_bank.py](highD/event_bank.py) |
| [exid_ind/](exid_ind/) | exiD（93 段录像，60 m 邻域）与 inD（33 段录像，30 m 邻域）共用的 Lanelet2 路网、分隔车道判断、槽位提取与标定 | [configs.yaml](exid_ind/configs.yaml) · [carriageways.py](exid_ind/carriageways.py) · [lanelet_graph.py](exid_ind/lanelet_graph.py) · [curved_slots.py](exid_ind/curved_slots.py) |
| [rounD/](rounD/) | Neuweiler 22 段录像的入环、环内和出环窗口、路网与风险排序对照 | [events.py](rounD/events.py) · [road.py](rounD/road.py) · [risk_comparison.py](rounD/risk_comparison.py) |
| [comparison/](comparison/) | 四域留出标定总图与逐域 POT／留出诊断 | [plot_cross_topology_evt_calibration.py](comparison/plot_cross_topology_evt_calibration.py) · [EVT 图件](../figures/evt/) |
| [tests/](tests/) | 风险算子、EVT、事件库、自然窗口、Lanelet2 与 rounD 对照单元测试 | [test_process_dataset.py](tests/test_process_dataset.py) |

## highD 数据与事件库

在项目根目录的 `tread` 环境依次运行。默认参数来自 [config.yaml](highD/config.yaml) 和对应脚本。

```bash
python -m process_dataset.highD extract
python -m process_dataset.highD fit-evt
python -m normalizing_flow.highD prepare
python -m process_dataset.highD prepare-sequences
python -m process_dataset.highD build-event-bank
```

流程依次保存自然窗口、EVT 标定、场景条件、时序缓存和完整尾部事件库。重建时序缓存用 `python -m process_dataset.highD prepare-sequences --rebuild`，原始实测轨迹 GIF 用 `python -m process_dataset.highD render-playbacks`。[共享缓存](../natural_dataset/highD/prepared/README.md) · [highD 风险结果](../results/evt/highD/README.md)

## 其他数据集与标定汇总

- exiD、inD：`python -m process_dataset.exid_ind.calibrate_topology_evt exiD` / `inD`；rounD：`python -m process_dataset.rounD.events`。
- `python -m process_dataset.exid_ind.calibrate_topology_evt summary` 汇合四域标定和源交互构成。总图用 `python -m process_dataset.comparison.plot_cross_topology_evt_calibration`，逐域诊断用 `python -m process_dataset.comparison.plot_topology_evt_diagnostics`。[源交互构成](../results/evt/dataset_comparison/interaction_counts.csv)
- `python -m process_dataset.highD.audit_risk_construction` 核对独立源事件实验，执行与重绘入口为 `run_risk_construction` 与 `plot_risk_construction`。[实验报告](../results/evt/highD/risk_validation/README.md)
- `python -m process_dataset.highD.audit_data_usage` 核对 highD 录像划分、Flow 和 Diffusion 训练统计。单元测试：`python -m pytest -q process_dataset/tests`。
