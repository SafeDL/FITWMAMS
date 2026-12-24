# 共享工具

| 层 | 文件 | 用途 |
| --- | --- | --- |
| 路径与溯源 | [artifact_paths.py](artifact_paths.py) | 规范化运行路径并严格校验数据/权重 SHA-256 摘要 |
| | [dataset_paths.py](dataset_paths.py) | 分域资产、评价输出及具名运行目录 |
| | [upstream_source.py](upstream_source.py) | 核对上游源码工作树与安装来源 |
| | [external_workspace.py](external_workspace.py) | 查找原生 nuPlan 大体积数据所在的工作区 |
| 绘图与回放 | [plot_style.py](plot_style.py) · [playback_style.py](playback_style.py) | 科研图与场景回放的字体、配色、道路和坐标样式 |
| | [figure_paths.py](figure_paths.py) · [figure_qa.py](figure_qa.py) | 统一 300 dpi 栅格存储，核查字体、排版与图元碰撞 |
| 统计与常量 | [evt.py](evt.py) | POT–GPD 尾部拟合和概率变换 |
| | [idm_ego.py](idm_ego.py) | 固定 HighwayEnv IDM 自车参数键集合 |

重绘可通过 `FITWMAMS_FIGURE_AUDIT_SCRIPTS` 指定已有的 nature-figure 审计脚本目录，通过 `FITWMAMS_FONT_DIR` 指定 Times New Roman 字体目录。实验入口随阶段源码维护。[数据预处理](../process_dataset/README.md) · [Flow](../normalizing_flow/README.md) · [Diffusion](../diffusion/README.md) · [交通世界](../hierarchical_world_model/README.md) · [ADS](../ads/README.md)

目录、脚本命名和工程清理约定见[编码与清理规范](../doc/CLEAN.md)。
