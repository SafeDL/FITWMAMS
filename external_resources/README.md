# 上游源码与 nuPlan 工作区

| 目录 | 用途 |
| --- | --- |
| [upstream_code/](upstream_code/README.md) | 记录 Flow-Planner、CaRL 与 nuPlan devkit 的来源和固定版本。源码在本地单独检出。 |
| [nuplan_workspace/](nuplan_workspace/README.md) | 通过 `third_party/` 下的符号链接访问上述依赖。数据路径由[工作区解析器](../tools/external_workspace.py)确定。 |

工程内随库保存的依赖另见 [HighwayEnv](../HighwayEnv/README.md) 和 [Flow 的 nflows 后端](../normalizing_flow/nflows/)。模型适配与实验入口见 [ADS](../ads/README.md) 和[分层交通世界](../hierarchical_world_model/README.md)。
