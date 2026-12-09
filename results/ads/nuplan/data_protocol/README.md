# nuPlan 数据协议

nuPlan 地图和原始日志位于外盘工作区。本目录保存 `highD` Diffusion Planner 所用的保持数据协议与核验记录，并提供原始数据链接。[工作区](../../../../external_resources/nuplan_workspace/README.md)

```text
 data/
 ├── maps/                         四城地图
 ├── nuplan-v1.1/
 │   ├── splits/
 │   │   ├── train_replay/          605 个训练日志
 │   │   ├── train_development/     153 个训练开发日志
 │   │   ├── trainval/              1,381 个验证日志
 │   │   └── test/                  1,349 个测试日志
 │   ├── retention/                Diffusion Planner 的训练保持与开发材料
 │   └── manifests/                来源清单及内容核验
```

## 原始数据划分与核验

`trainval/` 沿用 nuPlan 的目录命名，存放完整验证日志。`test/` 的 1,349 个数据库已核对文件集合、大小、ZIP CRC32 和必要的 SQLite 表，核验清单记录了 SHA-256。[测试数据核验](nuplan-v1.1/manifests/test_verification.json)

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
| highD 原始录像表格 | `natural_dataset/highD/data/` |
| 场景条件、真实时序、驾驶行为数据 | `natural_dataset/highD/prepared/` |
| highD 策略修复材料与评价证据 | `results/ads/highD/` |

共享数据包含 Train 72,771、Val 13,133、Test 10,151 个片段。[highD 数据说明](../../../../natural_dataset/highD/prepared/README.md)
