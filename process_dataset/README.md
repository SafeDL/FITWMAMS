# 自然驾驶数据与风险事件

各域按录像读取车辆轨迹并构建约 6 秒的交互窗口。共享算子在自车航向系计算旋转安全包络侵入，按峰值和累计暴露汇总窗口风险。正式 POT–GPD 标定使用完整合格事件母集。外推诊断按整录像隔离，用 Train＋Val 拟合、留出录像检查目标超越率。[风险算子](src/safety_envelope_risk.py) · [曲域标定](src/multi_topology_evt.py) · [四域标定表](../results/evt/dataset_comparison/calibration.csv)

| 数据集 | 配置与入口 | 窗口构造 |
| --- | --- | --- |
| highD | [配置](highD/config.yaml)和下方命令 | 统一高速直道行驶方向，25 Hz 下保留 150 个状态点。起点确定六个背景槽位，保留完整可用的换道及前后轨迹。 |
| exiD | `python -m process_dataset.src.calibrate_topology_evt exiD` | 93 段录像，60 m 邻域。用 Lanelet2 连通关系排除对向分隔车道来车。[配置](exiD/config.yaml) · [分隔车道判断](exiD/carriageways.py) |
| rounD | `python -m process_dataset.rounD.events` | 从 Neuweiler 的 22 段录像抽取入环、环内和出环窗口，保存车辆路由与可见时段。[窗口与路网](rounD/) |
| inD | `python -m process_dataset.src.calibrate_topology_evt inD` | 33 段录像，30 m 邻域。复用机动车窗口提取和 Lanelet2 槽位处理。[配置](inD/config.yaml) · [槽位提取](src/curved_slots.py) |

## highD 数据与事件库

在项目根目录的 `tread` 环境依次运行。默认参数来自数据集配置和对应脚本。

```bash
python -m process_dataset.highD.extract_natural_segments
python -m process_dataset.highD.fit_evt
python -m normalizing_flow.highD prepare
python -m process_dataset.highD.prepare_sequences
python -m process_dataset.highD.build_event_bank
```

流程依次保存自然窗口、EVT 标定、场景条件、时序缓存和完整尾部事件库。重建时序缓存用 `prepare_sequences --rebuild`，原始实测轨迹 GIF 用 `python -m process_dataset.highD.render_natural_event_playbacks`。[原始数据](../natural_dataset/README.md) · [共享缓存](../natural_dataset/highD/prepared/README.md) · [highD 风险结果](../results/evt/highD/README.md)

## 标定汇总与复核

- `python -m process_dataset.src.calibrate_topology_evt summary` 汇合四域标定和源交互构成。跨域总图用 `python -m process_dataset.src.plot_cross_topology_evt_calibration`，逐域留出和拟合诊断用 `python -m process_dataset.src.plot_topology_evt_diagnostics`。[源交互构成](../results/evt/dataset_comparison/interaction_counts.csv) · [EVT 图件](../figures/evt/)
- `python -m process_dataset.highD.audit_risk_construction` 核对独立源事件实验。对应执行和重绘入口为 `run_risk_construction` 与 `plot_risk_construction`。[实验报告](../results/evt/highD/risk_validation/README.md)
- `python -m process_dataset.highD.audit_data_usage` 核对 highD 录像划分、Flow 和 Diffusion 训练统计。预处理单元测试使用 `python -m pytest -q process_dataset/tests`。
