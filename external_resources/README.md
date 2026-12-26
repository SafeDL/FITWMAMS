# 上游源码与 nuPlan 工作区

| 目录 | 用途 |
| --- | --- |
| [upstream_code/](upstream_code/README.md) | 记录 Flow-Planner、CaRL 与 nuPlan devkit 的来源和固定版本。源码在本地单独检出。 |
| [nuplan_workspace/](nuplan_workspace/README.md) | 通过 `third_party/` 下的符号链接访问上述依赖。数据路径由[工作区解析器](../tools/external_workspace.py)确定。 |

从仓库根目录运行 `python -m tools.external_workspace` 定位工作区，再运行 `python -m tools.upstream_source` 核对[本地检出与来源清单](upstream_code/checkouts.json)。两条命令均使用已有文件。

工程内随库保存的依赖另见 [HighwayEnv](../HighwayEnv/README.md) 和 [Flow 的 nflows 后端](../normalizing_flow/nflows/)。模型适配与实验入口见 [ADS](../ads/README.md) 和[分层交通世界](../hierarchical_world_model/README.md)。
