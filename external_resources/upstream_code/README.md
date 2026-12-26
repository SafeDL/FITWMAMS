# ADS 上游源码与版本核验

[来源清单](checkouts.json)记录上游提交、安装路径与校验信息。以下三个目录属于[本地检出](.gitignore)，克隆本工程时不随库下载。

| 本地目录 | 上游名称 | 工程用途 |
| --- | --- | --- |
| `flow_planner/` | Flow-Planner | [策略推理](../../ads/flow_planner/policy.py)与环岛闭环评价 |
| `carl/` | CaRL | 原生观测编码、渲染与执行接口，见 [exiD 适配](../../ads/carl/exiD/) |
| `nuplan-devkit/` | nuPlan devkit | nuPlan 接口与 LQR 配置，见[工作区布局](../nuplan_workspace/README.md) |

在仓库根目录激活 `tread` 后运行 `python -m tools.upstream_source`。[核验程序](../../tools/upstream_source.py)按登记的提交与补丁检查现有工作树。核对 CaRL 的本地改动时请同时查看[工作区补丁](carl-workspace.patch)。
