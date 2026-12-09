# 数据目录

nuPlan 数据按版本集中保存；评测场景清单、训练输入与核验记录都跟随该版本管理。原始日志、地图、保持材料及划分核验记录保留；正式结果位于 `exp/`。

```text
 data/
 ├── maps/                         四城地图
 ├── nuplan-v1.1/
 │   ├── splits/
 │   │   ├── train_replay/          605 个训练日志
 │   │   ├── train_development/     153 个训练开发日志
 │   │   ├── trainval/              1,381 个验证日志
 │   │   └── test/                  1,349 个测试日志
 │   ├── benchmarks/scenario_filter/               Val14、Test14、Test14-hard 场景筛选配置
 │   ├── retention/                Diffusion Planner 的训练保持与开发材料
 │   └── manifests/                来源清单及内容核验
```

## nuPlan 评测划分

| 名称 | 配置文件（`nuplan-v1.1/benchmarks/scenario_filter/`） | 原始数据库 | 选择规则 |
| --- | --- | --- | --- |
| Val14 | `val14.yaml` | `splits/trainval/` | 作者固定的 1,118 个验证场景 |
| Test14 | `test14-random.yaml` | `splits/test/` | 14 类，每类最多 20 个 |
| Test14-hard | `test14-hard.yaml` | `splits/test/` | 作者固定的 272 个候选 token |

三份配置复制自 Diffusion Planner 作者发布的配置，内容保持不变；正式实验还在各自输出目录保存当次快照。Test14 与 Test14-hard 使用同一份测试数据库，通过场景筛选区分。实际完成数量由仿真报告确认。

`trainval/` 沿用 nuPlan 的目录命名，本工作区其中仅存放完整验证日志。`run_closed_loop.sh` 根据 `SCENARIO_SPLIT` 自动选择对应日志目录、场景构建器和共享配置。

本次测试数据已逐个核对 1,349 个数据库的文件集合、大小及 ZIP CRC32，并记录 SHA256、检查必要 SQLite 表。解压后的全部数据库和 LICENSE 保留，重复 ZIP 已删除。[测试数据核验](nuplan-v1.1/manifests/test_verification.json)

数据来源与核验：

- [地图及验证数据核验](nuplan-v1.1/manifests/download_verification.json)
- [训练日志来源](nuplan-v1.1/manifests/nuplan_train_source_pool.json)
- [训练划分与内容核验](nuplan-v1.1/manifests/nuplan_train_verification.json)

## 修复训练材料与 highD

`nuplan-v1.1/retention/` 保存 Diffusion Planner 的训练保持和开发样本。Diffusion Planner 统一使用一个目录、一套 NPZ 实体：

```text
retention/diffusion_planner/
├── replay/                    12,685 个训练保持样本
├── development/               2,979 个开发样本
├── materials.json             当前完整集合清单
├── materials_subset.json      早期子集清单：2,000 个 replay、200 个 development
├── identity.json              来源与官方特征配置身份
└── outcomes.jsonl             全部候选的编码结果，用于断点续做
```

两份材料清单引用同一套样本文件。当前安全增强训练读取 `materials.json`，早期对照配置读取 `materials_subset.json`；子集归属、样本内容及 Train／开发用途保持不变。这里的完整集合指当前来源池的全部有效样本，不是官方训练全集。合并时已逐个核对全部 15,664 个 NPZ 的 SHA256，文件内容、inode、大小和修改时间均未改变。

highD 原始数据和共享 Train／Val／Test 数据继续在 FITWMAMS 工程保存，保持现有训练读取位置：

| 数据 | 当前位置 |
| --- | --- |
| highD 原始录像表格 | `/home/hp/FITWMAMS/highD_dataset/` |
| 场景条件、真实时序、驾驶行为数据 | `/home/hp/FITWMAMS/results/highd_shared_training_data/` |
| highD 策略修复材料与评价证据 | `/home/hp/FITWMAMS/results/ads/` 所属实验 |

共享数据包含 Train 72,771、Val 13,133、Test 10,151 个片段。详情见 [highD 数据说明](../../../../natural_dataset/highD/prepared/README.md)。

历史实验中的原始路径与哈希记录当时的执行身份；现有来源和核验材料见本目录的 manifests/。

未通过正式安全门槛的条件迁移专用窗口和索引已删除，原始 nuPlan 日志、地图和Diffusion Planner 的共享保持材料继续保留。
