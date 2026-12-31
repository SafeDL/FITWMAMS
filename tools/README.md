# 工程路径、来源核验与科研绘图

| 层 | 文件 | 用途 |
| --- | --- | --- |
| 路径与溯源 | [artifact_paths.py](artifact_paths.py) | 解析迁移后的资产路径，在内存中比对协议与本地源码引用，保留磁盘上的原始记录 |
| | [dataset_paths.py](dataset_paths.py) | 分域资产、评价输出及具名运行目录 |
| | [upstream_source.py](upstream_source.py) | 核对上游源码工作树与安装来源 |
| | [external_workspace.py](external_workspace.py) | 按环境变量、挂载位置或项目本地目录定位 nuPlan 工作区 |
| 绘图 | [plot_style.py](plot_style.py) | 科研图的字体、配色和坐标样式 |
| | [figure_paths.py](figure_paths.py) · [figure_qa.py](figure_qa.py) | 统一 300 dpi 栅格存储，核查字体、排版与图元碰撞 |
| 统计与常量 | [evt.py](evt.py) | POT–GPD 尾部拟合和概率变换 |
| | [idm_ego.py](idm_ego.py) | 固定 HighwayEnv IDM 自车参数键集合 |
| Colab 协同 | [colab.env](colab.env) · [colab_ctl.sh](colab_ctl.sh) | 项目隔离配置与 CLI-first 会话 / Drive 控制器 |
| | [colab_bundle.py](colab_bundle.py) | 双通道代码快照（`bundle`/`github`）与全量只读数据底座打包 |
| | [colab_runner.py](colab_runner.py) | 声明式原子分片清单、云端 SSD 自举、确定性冒烟与软超时自停 |
| | [colab_verify.py](colab_verify.py) | 云端产物本机四道入库验核与原子晋升 |

## 路径与命名

[数据集路径](dataset_paths.py)按 `highD`、`exiD`、`rounD`、`inD` 保留数据集原名。`ads_directory(dataset, planner)` 返回 `results/ads/<数据集>/<策略>/`，策略目录写作 `carl`、`diffusion_planner`、`flow_planner` 或 `vector_planner`。对照[策略与结果目录](../results/ads/README.md#从策略名定位实验)查阅。

按[编码与清理规范](../doc/CLEAN.md)用研究内容或功能命名文件与目录，保留实验身份。Python 类名使用 `PascalCase`，函数与变量使用 `snake_case`，常量使用 `UPPER_CASE`。

## 核验与绘图

从仓库根目录激活 `tread`，运行 `python -m tools.upstream_source` 核对[本地上游源码](../external_resources/upstream_code/README.md)。运行 `python -m tools.external_workspace` 查看[工作区](../external_resources/nuplan_workspace/README.md)的实际位置，运行 `python -m pytest -q tools/tests` 检查共享工具。全仓测试使用 `PYTHONUTF8=1 python -m pytest -q -p no:cacheprovider`，确保读写含中文的冻结清单时使用 UTF-8，测试范围见 [pytest.ini](../pytest.ini)。

重绘可通过 `FITWMAMS_FIGURE_AUDIT_SCRIPTS` 指定已有的 nature-figure 审计脚本目录，通过 `FITWMAMS_FONT_DIR` 指定 Times New Roman 字体目录。实验入口随阶段源码维护。[数据预处理](../process_dataset/README.md) · [Flow](../normalizing_flow/README.md) · [Diffusion](../diffusion/README.md) · [交通世界](../hierarchical_world_model/README.md) · [ADS](../ads/README.md)

[实验结果索引](../results/README.md) · [图件与数值来源](../figures/README.md) · [Colab 协同工作流](../doc/colab_workflow.md)
