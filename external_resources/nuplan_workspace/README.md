# nuPlan 工作区依赖

纯原生 `nuPlan` 闭环仿真评测脚本及产物已从本仓库退出。本目录仅保留 `data/`（指向 [数据协议](../../results/ads/nuplan/data_protocol/)）和 `third_party/`（指向 [上游源码](../upstream_code/)）软链接，以维持 `highD` `Diffusion-Planner` 保持特征、`rounD` `Flow-Planner` 与 `exiD` `CaRL` 的运行及路径解析依赖。

固定版本、来源及校验值集中在上游源码目录。[上游核验清单](../upstream_code/checkouts.json)

