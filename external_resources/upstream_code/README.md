# 上游源码

| 目录 | 在本工程中的用途 |
| --- | --- |
| [flow_planner/](flow_planner/) | 高速与环岛实验共用的官方 Flow-Planner 发布源码，部署时核对提交与权重。 |
| [carl/](carl/) | CaRL 原生观测编码、渲染及执行接口。 |
| [nuplan-devkit/](nuplan-devkit/) | 本地固定版本的 nuPlan 仿真接口与 LQR 配置。 |

CaRL 快照内的原生 nuPlan 训练说明引用了已退场的数据协议和启动脚本。当前可用依赖见[工作区说明](../nuplan_workspace/README.md)，exiD 的训练与复核见 [CaRL 实验入口](../../results/ads/exiD/carl/README.md)。
