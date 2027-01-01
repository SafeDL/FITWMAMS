# ADS 闭环测试与安全修复

在 `highD`、`exiD`、`rounD`、`inD` 上测试五套 ADS。开发、供材和独立验收按种子场景与物理实例隔离，主种子为 `20260926`。[分层交通世界](../hierarchical_world_model/README.md) · [隔离核验](../results/ads/dataset_comparison/closed_loop/acceptance_isolation.csv)

[策略名称、目录和选材名单](../results/ads/README.md#从策略名定位实验) · [跨域统计口径](../results/ads/dataset_comparison/README.md#等预算发现与策略参数微调) · [科研图与源表](../figures/README.md)

## 发现、选材与策略参数微调

1. [等预算对比](comparison/discovery_alignment.py)按每次 450,000 个物理步统计行为去重有效失效、可避免失效案例、独立种子覆盖数与最大单种子占比。交还验证使用单独的[离线预算](comparison/closed_loop_supply.py)。
2. [交还验证](common/handback.py)在有限候选中优先选指导步数短、动作偏差小的可行方案。[覆盖选材](comparison/natural_repair_selection.py)按风险区间、移交结构、种子场景和多尺度轨迹计算边际增益。增益归零后停止，五套策略各选 309 至 463 例。
3. [策略参数微调](comparison/natural_repair_training.py)使用交还前指导、交还后安全恢复及自然驾驶保持数据。非直道路网采用多步运动学与走廊对齐。[开发隔离](comparison/natural_repair_dev_gate.py)只用冻结准入名单核对测试身份。
4. [核心层评价](comparison/natural_repair_eval.py)复用每套策略长尾、自然各 5,000 个场景，另在 1,024 个场景中比较三种交通世界。[固定 32 例对照](comparison/closed_loop_training.py)的[验收](comparison/closed_loop_acceptance_report.py)使用每层 7,500 个场景。两次评价共享核心层，分别报告。

## 代码组织

`failure_search/` 实现失效发现算法，`comparison/` 组织各项实验并汇总结果，模型目录实现观测转换、推理与训练。历史搜索结果中的 `search/` 是实验产物目录。

exiD 与 inD 共用[实例身份与约束](common/new_ads_cases.py)、[实录窗准入](common/new_ads_admission.py)和[适配数据重建](common/new_ads_adaptation_data.py)。重建观测状态时按规划器分别处理车辆进入视野的首帧，保证与各自冻结样本一致。

| 子目录 | 内容 | 入口 / 产物 |
| --- | --- | --- |
| [common/](common/) | 25 Hz HighwayEnv 闭环、观测与动作接口、可避免失效复验和交通响应 | [仿真环境](common/environment.py) · [反事实交通世界](common/counterfactual_world.py) |
| [failure_search/](failure_search/) | 场景筛选、预算分配与多尺度轨迹覆盖 | [预算分配](failure_search/discovery_budget.py) · [覆盖效用](failure_search/submodular_coverage.py) · [轨迹距离](failure_search/trajectory_diversity.py) |
| [comparison/](comparison/) | 等预算发现、供材、策略参数微调、配对评价与出图 | [发现](comparison/discovery_alignment.py) · [配对](comparison/natural_repair_eval.py) · [投稿统计核验](comparison/submission_audit.py) |
| [configs/](configs/) | 运行主种子（`20260926`）、并发与世界资产路径配置 | [highd.yaml](configs/highd.yaml) |
| [tests/](tests/) | 分域单元测试与公共夹具，守护数据隔离、因果边界与执行一致性 | [公共夹具](tests/conftest.py) · [失效发现](tests/test_failure_search.py) · [路网规划器](tests/test_curved_planners.py) |
| [carl/](carl/) | CaRL 在 highD 直道与 exiD 匝道上的适配、训练与评价 | [highD 结果](../results/ads/highD/carl/repair/README.md) · [exiD 结果](../results/ads/exiD/README.md) |
| [diffusion_planner/](diffusion_planner/) | Diffusion Planner 在 highD 上的推理与策略参数微调 | [highD 结果](../results/ads/highD/diffusion_planner/repair/README.md) |
| [flow_planner/](flow_planner/) | Flow-Planner 推理接口与 rounD 环岛闭环修复 | [rounD 结果](../results/ads/rounD/flow_planner/README.md) |
| [vector_planner/](vector_planner/) | VectorPlanner 在 inD 无信号交叉口的准入、搜索与修复 | [inD 结果](../results/ads/inD/README.md) |

## 复核

在仓库根目录运行测试。测试使用 UTF-8 读写含中文的配置和回执，无需启动正式训练或新增场景。

```bash
conda activate tread
PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider ads/tests
```

**查阅结果**　论文配对效应取自[核心层统计](../results/ads/dataset_comparison/closed_loop/paired_score_statistics.csv)和[跨世界统计](../results/ads/dataset_comparison/closed_loop/cross_world_score_statistics.csv)。核对原始计数、消融与隔离范围见[复核说明](../results/ads/dataset_comparison/README.md#复核范围)。[配对统计实现](comparison/closed_loop_acceptance_report.py)按冻结名单核验场景、策略权重与配对身份。

**只读复算**　以下命令读取本地权重、训练回执和执行分片，按原顺序和精度核对封存表。缺少分片或数值不符时停止，不启动补跑。开发发现命令同时打印封存的门控判定，`False` 表示候选未通过。

```bash
python -m ads.comparison.quota_cache
python -m ads.comparison.quota_spectrum report
python -m ads.comparison.closed_loop_discovery_report --verify
python -m ads.comparison.discovery_alignment summarize --verify
python -m ads.comparison.closed_loop_acceptance_report --verify
python -m ads.comparison.cross_world_robustness --verify
python -m ads.comparison.natural_repair_eval acceptance --verify
python -m ads.comparison.natural_repair_eval cross_world --verify
python -m ads.comparison.submission_audit --verify
```

保留命令中的 `--verify`。`--summarize-only` 仍会写表。风险配额只运行上列只读入口，保持原始设计、批次和代码摘要不变。

固定 32 例的 25 套历史候选权重已清理。只读复算通过训练协议、回执、[训练汇总](../results/ads/dataset_comparison/closed_loop/training_summary.csv)与封存分片核对策略身份。重新执行这些历史候选须恢复对应权重。当前主方案、基准、保持对照和 DP-B 的权重核验继续读取原文件。

**场景重跑与隔离**　highD 的 [streams.csv](../results/ads/highD/safety/streams.csv) 登记了 3,584 个场景。本地 `results/ads/highD/safety/scenarios/` 保留自然、长尾和机制场景各 1,024 个，均已逐个核对 `file_sha256`。标定和结点对照各 256 个场景仅保留清单。重跑开发门控和机制对照时，[开发门控](comparison/natural_repair_dev_gate.py)与[交通模式对照](comparison/highD/traffic_modes.py)按实例编号读取对应的 NPZ 文件。

独立验收另需[长尾](../results/ads/dataset_comparison/risk_quota/quota_admission.csv)和[自然](../results/ads/dataset_comparison/risk_quota/natural_admission.csv)清单登记的 660 个输入批次，其中核心层占 440 个。当前工作区缺少这些输入，已有逐例结局可用于统计复算，尚不能直接在原场景上追加策略。阶段 13 的两个独立匹配池另按[补充实验归档说明](../results/README.md#补充实验分片的恢复与复核)恢复。

开发发现的只读复算核对隔离回执并重算跨轮重叠。完整重查仍需[原始准入和预留身份清单](../results/ads/dataset_comparison/README.md#复核范围)。例如 inD 三轮[供材隔离](../results/ads/dataset_comparison/closed_loop/supply_isolation.csv)各登记 75,064 个配额排除身份，现有配对名单与跨区间记录只能核对其中 45,064 个。

安装依赖前核对[上游源码与工作区](../external_resources/README.md)。Python 依赖见 [requirements.txt](requirements.txt)，nuPlan devkit 从本地检出目录安装，命令为 `python -m pip install --no-deps -e external_resources/upstream_code/nuplan-devkit`。Diffusion Planner 从权重配置读取标准化参数，[加载和导出](common/nuplan/export.py)保留官方模型接口。CaRL 上游协议见 [LICENSE](carl/upstream/LICENSE)。
