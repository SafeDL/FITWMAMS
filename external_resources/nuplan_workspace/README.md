# nuPlan 工作区与依赖路径

本地 `third_party/` 通过符号链接复用[上游源码](../upstream_code/README.md)。链接名沿用调用方约定。

| 链接名 | 对应的上游目录 |
| --- | --- |
| `FITWMAMS_flow_planner` | `upstream_code/flow_planner/` |
| `carl` | `upstream_code/carl/` |
| `nuplan-devkit` | `upstream_code/nuplan-devkit/` |

[工作区解析器](../../tools/external_workspace.py)优先读取 `FITWMAMS_EXTERNAL_ROOT` 下的 `nuplan_workspace/`。未设置该变量时先检查挂载位置，最后使用本目录。在仓库根目录运行 `python -m tools.external_workspace` 可打印实际路径。

原生保持样本使用的录像与地图需在本地提供。相关读取逻辑见[数据准备](../../ads/common/nuplan/prepare_data.py)与[环岛保持样本](../../ads/flow_planner/rounD/handback_native.py)。
