# FITWMAMS 远程 Colab 与 Google Drive 协同实验工作流

本文档记录 FITWMAMS 在 **Linux 工作站（Intel i9-14900K / 32 核 / 125 GiB RAM / RTX 4090 D 24 GB）** 下，基于官方 **`google-colab-cli 0.8.1`** 与 **`rclone`** 协同执行 [doc/current_exp.md](current_exp.md)（`Z1–Z4`、`P0-1–P0-7`、`P1-1–P1-3`）的正式工程规范与工具链用法。

**核心原则**：
1. **数据完整性零妥协**：不要担心数据大，凡是实验必需、影响复现或影响口径一致性的原始轨迹、预处理缓存、槽位资产、模型权重与历史供材数据，**该上传就全量一次上传、永久复用**；仅排除已证实不参与仿真/训练/评测的纯无关文件（`manuscript/`、`figures/`、`.git/` 与未被引用的航拍底图 PNG/TIF）。
2. **效率优先、尽力主动调动 Colab 算力（务实复现）**：本机负责零仿真复算、身份冻结和入库核验；对于新的仿真、训练与独立评测任务（按第 3 节正式键及后续 `P2` 预案调度，P1 须预先决定是否启动），**只要云端能带来端到端净提速或分担本机满载队列，应尽力主动探测并调动 Colab GPU 算力与本机 `RTX 4090 D` 并行推进**。按务实复现口径，允许混用不同 GPU 族（记录 `gpu_family` 供溯源），跨 GPU 浮点重放前缀采用 `np.allclose`（`rtol=1e-4, atol=1e-4`）而非逐位相等；仅 `batch=1` 部署延迟基准（`P2-5` 延迟项）绑定单一硬件。若受配额、无卡或弱 vCPU 拖累反而降低整体效率，则果断回退本机并及时释放会话。**不变的科学底线**：`MASTER_SEED=20260926`、`shield=False`、真实 `25 Hz` 物理仿真、步数预算、`nonfinite=0`、冻结排除集零重叠以及九张封存白名单表无损。
3. **项目硬隔离与防收回零白跑**：严守 `gdrive:FITWMAMS` 与 `fitwmams-<exp>` 命名隔离；长任务采用声明式原子分片、`.tmp` → `sha256` → `os.replace` → `.done.json` 提交以及贴顶软超时 `[CHECKPOINT_STOP]` 优雅自停。

---

## 1. 账号、项目隔离与配额边界

本机与同账号下其他研究项目共用 Google 账号，但 **Google Drive 根目录与 Colab 会话前缀完全隔离**：

| 配置项 | 取值 | 说明 |
| --- | --- | --- |
| **Google / Colab / Drive 账号** | `jiangzm22@gmail.com` | 实测可用配额：`1,288.15` 计算单元（2026-12-31 查验） |
| **本项目 Drive 根目录** | `gdrive:FITWMAMS` | Colab 内挂载路径：`/content/drive/MyDrive/FITWMAMS` |
| **Drive 标准子目录** | `datasets/`、`checkpoints/`、`metrics/`、`logs/` | 统一由 `tools/colab_ctl.sh init-remote` 创建与校验 |
| **本项目会话前缀** | `fitwmams-<exp>` | 例：`fitwmams-smoke`、`fitwmams-p0_6-w0`；配置见 [tools/colab.env](../tools/colab.env) |
| **本机隔离暂存区** | `results/colab_staging/` | 已列入 `.gitignore`，存放待上传打包件、拉回分片与入库回执 |
| **禁止访问的兄弟项目目录** | `gdrive:av-causal-risk`、`gdrive:meta-learning-av-testing` | [tools/colab_ctl.sh](../tools/colab_ctl.sh) 与 [tools/colab_bundle.py](../tools/colab_bundle.py) 已硬拦截 |

> **安全与配额纪律**：
> - OAuth 凭据仅保存在本机 GNOME Keyring（`colab`）与本机 `rclone.conf` 中，**严禁贴入聊天、写入仓库或提交 Git**。
> - 私有 GitHub 令牌仅在冻结期拉取时通过 **Colab Secrets** 或运行时环境变量 `GITHUB_TOKEN` 内存注入，严禁写入 `.git/config`、脚本或 Notebook。
> - **严禁执行 `colab stop --all`**；每次作业结束或软超时自停后，只释放本项目的单会话：`./tools/colab_ctl.sh stop <exp>`。
> - 调用 `colab` 前必须 `unset PYTHONPATH`（已内置于 [tools/colab_ctl.sh](../tools/colab_ctl.sh)），避免本地 conda/CARLA 路径污染子进程。

---

## 2. Linux CLI-First 架构与硬件同构策略

相比早期 Windows 浏览器/VS Code 方案，本机已具备官方 Linux CLI `google-colab-cli 0.8.1`（`/home/hp/.local/bin/colab`）与 `rclone`（`/home/hp/.local/bin/rclone`），全程可通过命令行非交互调度（仅 `drivemount` 与首次 OAuth 需用户交互授权）。

### 2.1 GPU 选型与务实混卡溯源策略

- 六个正式实验键优先申请 `L4`/`A100`；若受无卡限制，按第 2.3 节在端到端净加速成立时使用 `T4`。按务实数值一致原则（呼应 [INVARIANTS.md §16](INVARIANTS.md)），**允许本机 `RTX 4090 D` 与 Colab `T4`/`L4`/`A100`/`H100` 分担同一实验、同一 `pairing_key` 或同一评测池的分片/批次**，各分片与批次记录实际 `gpu_family` 供溯源；Gate 1 默认对混卡输出告警而非硬阻断（仅显式传 `--strict-same-gpu` 时硬阻断）。
- 下列挂载命令仅供有人值守时使用。夜间任务按第 6.1 节运行。

### 2.2 常用控制命令（[tools/colab_ctl.sh](../tools/colab_ctl.sh)）

```bash
# 1. 检查会话、计算单元余额与 Drive 目录
./tools/colab_ctl.sh status

# 2. 初始化远程实验目录（checkpoints/metrics/logs 下建立 <exp> 子目录）
./tools/colab_ctl.sh init-remote p0_6

# 3. 推送单文件/目录 或 按 files-from 直传 multi-GB 底座（仅使用非破坏性 rclone copy）
./tools/colab_ctl.sh push-data results/colab_staging/bundles/code_*.tar.gz datasets/code_bundles --dry-run
./tools/colab_ctl.sh push-files results/colab_staging/bundles/natural-tracks_rounD.files_from.txt datasets/natural-tracks_rounD . --dry-run

# 4. 创建单会话、挂载 Drive（交互式）、远程命令、拉回结果并释放
./tools/colab_ctl.sh new p0_6 --gpu L4
./tools/colab_ctl.sh drivemount p0_6
./tools/colab_ctl.sh ssh p0_6 -- nvidia-smi
./tools/colab_ctl.sh exec p0_6 -f run_p0_6.py
./tools/colab_ctl.sh pull-results checkpoints/p0_6 results/colab_staging/pull/p0_6
./tools/colab_ctl.sh stop p0_6
```

其余已绑定 `fitwmams-<exp>` 前缀的透传子命令：`upload`、`download`、`install`、`url`、`log`、`run`、`ls`、`session-name`。

### 2.3 效率优先的 Colab 主动调动与协同调度准则

1. **启动前主动探测与并行分流**：开启多片搜索、批量精炼或独立新池任务（含后续 `P2` 返修预案）前，先执行 `./tools/colab_ctl.sh status` 核查余额与活跃会话，并按 `A100/L4 → T4` 顺序探测当前可用机型与并发上限；有 `L4`/`A100` 或多实例配额时，优先将独立实验或剩余分片/批次直接派发至云端，与本机 `RTX 4090 D` 并行以压缩总墙钟。
2. **短冒烟净加速门槛与果断回退**：新机型首次承接任务时先跑 1 个短分片/小批次，连同打包上传、环境装包、拉回与归档计入端到端墙钟。仅当云端提供真实净提速或能有效分担本机满载队列时持续派发；若遇 `L4`/`A100` 持续 `HTTP 503` 且仅剩单台 2 核老 Xeon + `T4` 导致 CPU 仿真密集任务实测慢 `4×–12×`（且本机未满载或收尾更短），立即停止派发并用 `./tools/colab_ctl.sh stop <exp>` 释放会话，避免空耗计算单元。
3. **务实上云与本机留守边界**：
   - **均允许云端并行或混卡协同**：独立冻结多轮搜索（如 `p0_6`、`P2-3`）、独立验证/训练池（如 `p0_7`/`p1_1`/`P2-2`/`P2-4`/`P2-5` 独立新池，支持本机 `RTX 4090 D` 与 Colab 不同 GPU 族续跑或分片）、样本全量重建与离线消融（`P2-1`）、按实例解耦的离线精炼分片（`p1_2`），以及跨 GPU 浮点重放审计（如 `p1_3`，前缀校验采用 `np.allclose(rtol=1e-4, atol=1e-4)`，非浮点字段如 `visible` 仍严格匹配）。
   - **仅限单一硬件的例外**：与论文声明部署硬件强绑定的 `batch=1` 单步延迟基准（`P2-5` 延迟项）。
   - **不放松的核心不变量**：`MASTER_SEED=20260926`、`shield=False`、真实 `25 Hz` 物理仿真、步数预算、`nonfinite=0`、冻结排除集零重叠以及原有九张封存白名单表无损。
4. **云端效率与一次通过实测要点**：
   - **依赖与路径对齐**：统一运行 [tools/colab_remote_setup.sh](../tools/colab_remote_setup.sh) 锁定与本机 `tread` 一致的版本；容器侧保留真实目录 `/home/hp/FITWMAMS`（反向软链 `/content/work/FITWMAMS -> /home/hp/FITWMAMS`）并还原关键缓存 `st_mtime_ns`，以满足 `matches_dataset_contract` 与 `load_shared_components` 强校验。
   - **传输分级与断连保护**：`< 50 MB` 单文件优先用 `colab upload`，`200 MB+` 资产或万级碎文件先打单 `tar.gz` 再经流式传输或 `rclone copy`（避免万级碎文件触发 Drive API 限速）；远端长作业用 `setsid -f` 脱离 SSH，防止终端断连导致作业中断。

---

## 3. 正式实验与分片映射

按[新版实验计划](current_exp.md)执行。分片清单只接受下表六个正式实验键。固定主种子 `20260926`、`shield=False` 和 25 Hz 物理仿真。执行前冻结代码、工作区差异、权重摘要、身份集、随机流、预算及复验规则。下表本机任务均使用已有封存输入，新增物理步为零。

| 编号 | 入口或运行端 | 分片与核验单位 |
| --- | --- | --- |
| Z1 | 本机 CPU | 按策略、先验和对照核验过滤前有效性四格及截尾，再计算共同有效的 4×4 安全结局转移矩阵 |
| Z2 | 本机 CPU | 按实例、种子场景和策略随机流对齐三个交通世界，分别核验两个对照的共同有效分母 |
| Z3 | 本机 CPU | 定向共形世界下按域、站点和风险档复算完整长尾库存的违规暴露 |
| Z4 | 本机 CPU | 按原轮次及发现顺序去重，再复算观测支持内的覆盖与效用，保留全部物理步 |
| P0-1 | 本机 CPU | 四域各 64×32 次条件采样，共 8,192 次，逐站核验配额替换与暴露 |
| P0-2 | `p0_2` · 4 片 | 每域 1,024 例，制动、切入各 512 例，每例四分支，配对键 `{domain}:p0_2`，合计上限 2,441,216 步 |
| P0-3 | 本机 CPU | 3×1,024 例两跳移交效率及四域冻结风格模型的社会维度响应 |
| P0-4 | 本机 CPU | 复核配额传导、条件未来与入训示范的关联，以及等容量下的风险和交互结构覆盖 |
| P0-5 | 本机 CPU | 4,424 例最短交还指导精炼及局部必要性与互补性拆解 |
| P0-6 | `p0_6` · 42 片 | exiD、rounD 各 3 轮，每轮七组同用 `{domain}:run{run}` 和公共随机种子，每片 450,000 步，合计 18,900,000 步 |
| P0-7 | `p0_7` · 1 片 | rounD Flow-Planner 新建长尾、自然各 5,000 例，同池运行 `Base`、`Natural-Keep-Only`、`keep_verify`、`463` |
| P1-1 | `p1_1` · 1 片 | highD CaRL 支持内重选 306 条，微调 250 步。新建长尾、自然各 5,000 例，同池运行 `Base`、`Natural-Keep-Only`、`348`、`306` |
| P1-2 | `p1_2` · 24 片 | exiD 1,307 例分 10 片，rounD 1,761 例分 14 片。按域冻结去重 Q 顺序，按 `[start, stop)` 精炼，每例上限 16,688 步 |
| P1-3 | `p1_3` · 5 片 | 每套策略 100 Q，按 highD CaRL、highD Diffusion Planner、exiD、rounD、inD 顺序再取 1、2、100、100、100 例耗尽实例。共 803 例，新增 8 种动作双次复验并重验原动作 |

`p0_6` 七组为 `adaptive_default`、`cem`、`no_cost`、`plain_Q`、`plain_F`、`cem_novelty_matched`、`uniform_op`。两项四权重配对各自的评测上限为 5,960,000 步，生成和准入另行据实计费，主对比分别为 `463 vs keep_verify` 和 `306 vs 348`。独立验证池单独报告，禁止跨池合并。`p1_2` 先对两方法按 `instance_id` 去重，精炼后将共享实例归还各自方法，再按完整顺序统一归集 `Q → H → K_d*`，禁止逐片独立计算饱和容量。

六个正式键均写入清单的 `target_results_dir`。`p0_2` 位于 `results/hierarchical_world_model/dataset_comparison/handover_deepening/conformal_audit`。其余五项在 `results/ads/dataset_comparison/closed_loop/` 下，依表序对应 `search_controlled_ablation`、`matched_scale_repair_verification/rounD_keep_verify`、`matched_scale_repair_verification/highD_support306`、`search_to_handback_conversion`、`avoidability_library_audit`。

### 3.1 冻结排除集

在本机仓库根目录激活 `tread` 后复核既有排除集。各任务复用同一份 `m3-comparison` 包，旧包须补齐本次冻结文件并重新核验摘要。

```bash
python -m ads.comparison.frozen_exclusions verify
python -m ads.comparison.frozen_exclusions summary
```

`verify` 按 `closed_loop/frozen_exclusions/manifest.json` 逐源校验哈希并重算身份集。每域的 `quota_pool.csv` 和 `natural_pool.csv` 必须各有 7,500 行，四列身份分别完整、唯一且零漏收。`missing_legacy_sources` 列出无法复核的历史输入。零重叠仅针对可核验的冻结身份集。

`build` 用于实验前首次冻结。阶段 13 的输出已经写入工作区，部分逐例表仅用策略名或分片目录标明数据域，当前构建器无法从这些表自动识别域。复核本批实验时保留原清单及四域排除集。

`p0_6`、`p0_7`、`p1_1` 的入口在各自工作进程内使用 `with use_frozen_exclusions(domain) as frozen:` 初始化采样器并查询历史。对完整候选记录调用 `overlaps(row, frozen)` 核查所有身份字段，另行维护新池内部去重。上下文退出后恢复原查询函数，避免多线程共享补丁。

---

## 4. 双通道代码同步与全量不打折扣只读数据底座

### 4.1 双通道代码同步（[tools/colab_bundle.py](../tools/colab_bundle.py)）

- **默认通道 `bundle`（开发期未提交修改快照，源码未压缩实测 `11.17 MiB` / 1,668 文件）**：直接打包 `ads/`、`diffusion/`、`hierarchical_world_model/`、`normalizing_flow/`、`process_dataset/`、`HighwayEnv/`、`tools/`、`external_resources/upstream_code/` 及 `pytest.ini`，锁定当前精确工作区并计算 `tree_sha256` 与 `archive_sha256`，自动排除 `manuscript/`、`figures/`、`.git/`、`results/`、`__pycache__/` 与二进制权重后缀，无需向 Colab 投放 GitHub PAT。
- **冻结通道 `github`（里程碑复现）**：代码提交并推送至 GitHub 后，用 `github-spec` 生成含精确 `git_commit` 的规格 JSON（自动剥离 URL 凭据）；私有库令牌仅在 Colab 运行时通过 `GITHUB_TOKEN` 环境变量或 Secrets 注入。

```bash
# 开发期默认：生成纯代码快照包（~8 MB）并上传至 Drive
python -m tools.colab_bundle code-snapshot --dry-run
python -m tools.colab_bundle code-snapshot
./tools/colab_ctl.sh push-data results/colab_staging/bundles/code_*.tar.gz datasets/code_bundles
./tools/colab_ctl.sh push-data results/colab_staging/bundles/code_*.manifest.json datasets/code_bundles

# 冻结期可选：生成不含任何 PAT 的 GitHub 拉取规格
python -m tools.colab_bundle github-spec --git-ref HEAD --out results/colab_staging/bundles/github_code.json
```

### 4.2 全量不打折扣只读数据底座总表（一次上传，永久复用，合计 ~26.3 GB）

**凡参与实验、影响口径或支撑重算的数据一律全量上传，不作任何裁剪或抽样折中**；仅排除已通过全仓检索确认无运行依赖的无关目录/文件（见表后说明）。`tar.gz` 模式上传至 `gdrive:FITWMAMS/datasets/<pack>.tar.gz`（附 `.manifest.json`），`mirror` 模式使用 `rclone copy --files-from` **直接断点续传**至 `gdrive:FITWMAMS/datasets/<safe_pack_name>/`（零额外本地磁盘翻倍，注意冒号 `:` 统一转写为 `_`）。

| 资产包名 | 精确包含内容 | 实测体量 | 传输模式 / Drive 远端路径 |
| --- | --- | ---: | --- |
| `maps-schema` | `natural_dataset/{exiD,inD,rounD}/maps` 下全部 `.osm/.xodr` + `highD/prepared/scenario_conditions/` + `data_usage_audit.json` / `README.md` | 39.71 MiB | `tar.gz` → `datasets/maps-schema.tar.gz` |
| `ads-pretrained` | `ads/{carl,diffusion_planner,flow_planner}/artifacts/*.pth` | ~110 MB | `tar.gz` → `datasets/ads-pretrained.tar.gz` |
| `m1-m2-frozen` | `results/evt` + `results/normalizing_flow` + `results/diffusion` + `results/hierarchical_world_model/{dataset_comparison,highD,exiD,rounD,inD}`（仅排除单独拆包的 `slots/` 与 `execution/`，零遗漏） | 799.78 MiB | `tar.gz` → `datasets/m1-m2-frozen.tar.gz` |
| `hwm-slots:exiD` | `results/hierarchical_world_model/exiD/slots`（全量） | ~3.3 GB | `mirror` → `datasets/hwm-slots_exiD/` |
| `hwm-slots:rounD` | `results/hierarchical_world_model/rounD/execution`（全量） | ~475 MB | `mirror` → `datasets/hwm-slots_rounD/` |
| `hwm-slots:inD` | `results/hierarchical_world_model/inD/slots`（全量） | ~179 MB | `mirror` → `datasets/hwm-slots_inD/` |
| `m3-comparison` | `results/ads/dataset_comparison`（全量汇总、白名单与隔离表） | ~112 MB | `tar.gz` → `datasets/m3-comparison.tar.gz` |
| `m3-domain:highD` | `results/ads/highD`（全量权重、供材、发现与修复） | ~1.7 GB | `mirror` → `datasets/m3-domain_highD/` |
| `m3-domain:exiD` | `results/ads/exiD`（全量） | ~765 MB | `mirror` → `datasets/m3-domain_exiD/` |
| `m3-domain:rounD` | `results/ads/rounD`（全量，含 `keep_verify/weights.pth`） | ~1.5 GB | `mirror` → `datasets/m3-domain_rounD/` |
| `m3-domain:inD` | `results/ads/inD`（全量） | ~1.1 GB | `mirror` → `datasets/m3-domain_inD/` |
| `natural-tracks:highD` | `natural_dataset/highD/data`（全量原始轨迹 CSV） | ~4.5 GB | `mirror` → `datasets/natural-tracks_highD/` |
| `natural-tracks:exiD` | `natural_dataset/exiD/data`（全量原始轨迹 CSV） | ~5.1 GB | `mirror` → `datasets/natural-tracks_exiD/` |
| `natural-tracks:inD` | `natural_dataset/inD/data`（全量原始轨迹 CSV） | ~1.8 GB | `mirror` → `datasets/natural-tracks_inD/` |
| `natural-tracks:rounD` | `natural_dataset/rounD/data`（全量原始轨迹 CSV） | ~620 MB | `mirror` → `datasets/natural-tracks_rounD/` |
| `highd-prepared-full` | `natural_dataset/highD/prepared/{sequence_cache,driver_behavior}`（全量） | ~4.23 GB | `mirror` → `datasets/highd-prepared-full/` |
| `eval-core-440` | 四域 `5,000+5,000` 核心层 440 个验收输入批次（`{tail,natural}/{*.pkl.gz,cost.csv,admission.csv.gz,protocol.json}`） | 视恢复后体量 | `mirror` → `datasets/eval-core-440/`（条件包） |

正式任务以清单 `required_packs` 为准。各键共用 `maps-schema`、`ads-pretrained`、`m1-m2-frozen`、`m3-comparison`，另取涉及域的 `m3-domain:<domain>` 及对应的 `hwm-slots:<domain>`（highD 用 `highd-prepared-full`）。表中体量为历史估算，传输时核对本次包清单。

聚合别名包：`hwm-slots-all`（约 4.0 GB）、`m3-ads-all`（约 5.1 GB）、`natural-tracks-all`（约 12.0 GB）。

> 打包排除 `manuscript/`、`figures/` 与 `.git/`。`maps-schema` 仅收录矢量地图和 highD 场景条件资料，原始航拍底图留在本地。
>
> **关于 `eval-core-440` 的当前工作区缺口提醒（2026-12-31 实测）**：
> - `highD`（`results/ads/highD/safety/acceptance`）：`tail`、`natural` 均缺失；
> - `exiD`（`results/ads/exiD/carl/diagnostic_search/acceptance`）：`tail`、`natural` 均缺失；
> - `rounD`（`results/ads/rounD/flow_planner/diagnostic_search/acceptance`）：`tail`、`natural` 均缺失；
> - `inD`（`results/ads/inD/vector_planner/diagnostic_search/acceptance`）：`tail` 存在、`natural` 缺失。
> `eval-core-440` 用于核对历史核心层原始批次，缺失时打包器会阻断。新版六个键均不依赖此包，不恢复或重建已清理批次。

**一次性上传命令示例**：

```bash
# 查看全部包注册信息
python -m tools.colab_bundle list-packs

# 1) 小中型核心底座（tar.gz）
for pack in maps-schema ads-pretrained m1-m2-frozen m3-comparison; do
  python -m tools.colab_bundle asset-pack "$pack"
  ./tools/colab_ctl.sh push-data "results/colab_staging/bundles/${pack}.tar.gz" datasets
  ./tools/colab_ctl.sh push-data "results/colab_staging/bundles/${pack}.manifest.json" datasets
done

# 2) 全量大型底座（mirror 直传，断点续传且零本地翻倍）
for pack in hwm-slots:exiD hwm-slots:rounD hwm-slots:inD \
            m3-domain:highD m3-domain:exiD m3-domain:rounD m3-domain:inD \
            natural-tracks:highD natural-tracks:exiD natural-tracks:inD natural-tracks:rounD \
            highd-prepared-full; do
  safe="${pack//:/_}"
  python -m tools.colab_bundle asset-pack "$pack"
  ./tools/colab_ctl.sh push-files "results/colab_staging/bundles/${safe}.files_from.txt" "datasets/${safe}" .
done
```

---

## 5. 云端高速 SSD 自举、路径兼容与 5 分钟确定性冒烟

Colab 启动后 **禁止在 `/content/drive` FUSE 上直接高频读写数据或日志**。挂载模式用 [tools/colab_runner.py](../tools/colab_runner.py) 自举，夜间模式用第 6.1 节的非交互传输。两种模式都将代码和完整所需底座置于容器本地 SSD `/content/work/FITWMAMS`：

1. **硬编码路径无损兼容**：[diffusion/highD/config.yaml](../diffusion/highD/config.yaml) 含有 `/home/hp/FITWMAMS/...` 绝对路径。`bootstrap` 自动在容器内创建软链 `/home/hp/FITWMAMS -> /content/work/FITWMAMS`，不修改仓库内任何冻结配置与 SHA-256。
2. **依赖安装**：传 `--install-deps` 自动使用 `uv pip install --system` 以 `--no-deps -e` 注册 `HighwayEnv` 与 `external_resources/upstream_code/nuplan-devkit`（其余依赖按 [ads/requirements.txt](../ads/requirements.txt) 补齐）。
3. **5 分钟确定性冒烟校验**：采集 GPU/CUDA/PyTorch/NumPy/磁盘指纹、校验 `tools.upstream_source` 检出摘要、执行固定种子 `20260926` 下 `EVT` 解析分位与 `Tango/Newcombe/McNemar` 数值校验（`atol=1e-12`），并在 Drive `logs/fitwmams-smoke/` 完成一次 `.tmp` → `sha256` 回读 → `os.replace` 原子探针。

```bash
# 在 Colab 容器内执行自举（bundle 默认通道）
python -m tools.colab_runner bootstrap \
  --work-root /content/work/FITWMAMS \
  --code-source bundle \
  --code-archive /content/drive/MyDrive/FITWMAMS/datasets/code_bundles/code_<head>_<tree8>.tar.gz \
  --code-manifest /content/drive/MyDrive/FITWMAMS/datasets/code_bundles/code_<head>_<tree8>.manifest.json \
  --drive-datasets-dir /content/drive/MyDrive/FITWMAMS/datasets \
  --packs maps-schema,ads-pretrained,m1-m2-frozen,m3-comparison,m3-domain_exiD,hwm-slots_exiD,m3-domain_rounD,hwm-slots_rounD \
  --install-deps

# 若改用冻结期 GitHub 通道（需提前注入 GITHUB_TOKEN 环境变量）
python -m tools.colab_runner bootstrap \
  --work-root /content/work/FITWMAMS \
  --code-source github \
  --github-spec /content/drive/MyDrive/FITWMAMS/datasets/code_bundles/github_code.json \
  --drive-datasets-dir /content/drive/MyDrive/FITWMAMS/datasets \
  --packs maps-schema,ads-pretrained,m1-m2-frozen \
  --install-deps

# 5 分钟确定性冒烟校验（本地调试可加 --local-only）
python -m tools.colab_runner smoke \
  --repo-root /content/work/FITWMAMS \
  --drive-root /content/drive/MyDrive/FITWMAMS \
  --exp-name fitwmams-smoke \
  --out-receipt /content/drive/MyDrive/FITWMAMS/logs/fitwmams-smoke/smoke_receipt.json
```

---

## 6. 原子分片与软超时

阶段 0A 仅声明分片参数。清单中 `command=None` 时可用 `run --dry-run` 检查分配，正式运行须先绑定实际入口并冻结最终清单，或冻结相同的 `--command-override`。未绑定时抛出 `ValueError`。单片不可中途拆分，`--est-shard-min` 应覆盖该片生成、准入和评测的完整耗时。下面先说明挂载模式。

1. **声明式清单冻结**：本机为每个实验生成 `manifest.json`（绑定 `exp_id`、`master_seed=20260926`、`shield=False`、`target_results_dir`、`pairing_key`、代码哈希与各原子分片参数），写入 `results/colab_staging/manifests/` 并上传至 Drive。
2. **断点幂等续跑与残片清理**：每次启动自动扫描 Drive `checkpoints/<exp_id>/` 下 `<shard_id>.done.json`；凡 `status=="ok"`、`manifest_sha256` 一致且 `<shard_id>.tar.gz` 的 `sha256` 与 `output_sha256` 吻合者直接跳过。中断残留的同名 `.tmp` 文件自动清理后重跑。
3. **原子提交**：分片先在本地 SSD `<work_dir>/out/<exp_id>/<shard_id>/` 计算（子进程强制 `OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、`NUMEXPR_NUM_THREADS=1`、`PYTHONUTF8=1`），完成后打包压缩 → 拷贝为 Drive `<shard_id>.tar.gz.tmp` → 回读校验 `sha256` → `os.replace` 为正式文件 → 最后原子落盘 `<shard_id>.done.json`（含 `gpu_family`、`code_sha256`、`wall_seconds` 与不变量字段）。
4. **贴顶软超时优雅自停**：
   - **12h 运行时档**：建议 `--max-wall-hours 11.2 --safety-margin-min 25`；
   - **24h 运行时档（Pro / Pro+）**：建议 `--max-wall-hours 23.0 --safety-margin-min 25`。
   每启动下一片前检查 `elapsed + max(est_shard_sec, avg_sec) + safety_margin_sec > max_wall_sec`（同时响应 `SIGTERM`/`SIGINT`），超限立即停止派发、刷新进度 JSON、执行 `os.sync()` 并输出 `[CHECKPOINT_STOP]`（退出码 `0`），重开会话执行同一命令即无缝续跑。
5. **多实例无锁并发**：如 `p0_6`（42 片）、`p1_2`（24 片）支持双/三实例并发传入 `--shard-mod 0/2`、`1/2`（各写互不重叠的 `shard_k` 与 `progress_worker_K_of_M.json`）。同一 `pairing_key` 允许在可用 GPU 族（含本机 `RTX 4090 D` 与 Colab `L4`/`A100`/`T4`）间混卡分担，各分片忠实记录 `gpu_family` 供溯源。

```bash
# 本机生成冻结清单（p0_6 为 42 片）
python -m tools.colab_runner plan-manifest p0_6 --code-manifest results/colab_staging/bundles/code_<head>_<tree8>.manifest.json

# 云端双实例无锁并发（实例 0 与实例 1 各自执行；占位命令需在对应实验入口落地后绑定）
python -m tools.colab_runner run \
  --manifest /content/drive/MyDrive/FITWMAMS/datasets/manifests/p0_6.manifest.json \
  --checkpoint-dir /content/drive/MyDrive/FITWMAMS/checkpoints/p0_6 \
  --work-dir /content/work \
  --shard-mod 0/2 \
  --max-wall-hours 11.2
```

### 6.1 无值守夜间协同模式

白天完成首次 OAuth 授权并检查会话和配额。夜间不执行交互式 `colab drivemount`。Drive 保留完整资产包作为长期副本，夜间由工作站直接向临时 SSD 注入已校验的代码、清单和资产。每片完成即拉回工作站并后台归档，避免会话收回时丢失全部进度。

以下示例使用已创建的 `fitwmams-p0_6` 会话。`payload` 指向本机按仓库相对路径展开的干净快照，含 `required_packs` 的全部内容、最终绑定命令的 `manifest.json` 和核对过的 `SHA256SUMS`。续跑时在快照的 `checkpoints/` 放回同一清单下已验证的完成回执和归档。目标工作目录应为空。

```bash
set -euo pipefail
unset PYTHONPATH
exp=p0_6
session="fitwmams-$exp"
payload="results/colab_staging/payload/$exp"
work=/content/work/FITWMAMS
pull="results/colab_staging/pull/$exp"
mkdir -p "$pull"
colab ssh -s "$session" -- mkdir -p "$work"
tar -C "$payload" -czf - . | colab ssh -s "$session" -- tar -xzf - -C /content/work/FITWMAMS
colab ssh -s "$session" -- "cd $work && sha256sum -c SHA256SUMS"
```

按第 5 节准备依赖和软链，使用 `smoke --local-only` 完成不挂载 Drive 的冒烟。云端在仓库根目录按第 6 节运行，将清单、检查点和工作目录分别指定为 `--manifest manifest.json --checkpoint-dir checkpoints --work-dir /content/work`。另一个本机进程按最终清单轮询对应的 `.done.json`，每发现一片完成，即在同一 Bash 环境调用下列函数，传入该片 `shard_id`。

```bash
recover_fitwmams_shard() {
  local id="$1" file
  local temp
  temp=$(mktemp -d "$pull/.download.XXXXXX")
  for file in "$id.done.json" "$id.tar.gz"; do
    colab download -s "$session" "$work/checkpoints/$file" "$temp/$file" || return 1
  done
  python - "$temp" "$id" "$payload/manifest.json" <<'CHECK' || return 1
import json
import sys
from pathlib import Path
from tools.colab_bundle import sha256_file

folder, shard, manifest = sys.argv[1:]
done = json.loads((Path(folder) / f"{shard}.done.json").read_text())
if (done["status"] != "ok" or done["shard_id"] != shard
        or done["manifest_sha256"] != sha256_file(Path(manifest))
        or done["output_sha256"] != sha256_file(Path(folder) / f"{shard}.tar.gz")):
    raise SystemExit("分片或清单校验失败")
CHECK
  mv "$temp/$id.tar.gz" "$temp/$id.done.json" "$pull/"
  rmdir "$temp"
  rclone copy "$pull" "gdrive:FITWMAMS/checkpoints/$exp" --immutable \
    --include "/$id.tar.gz" --include "/$id.done.json" &
  archive_pids+=("$!")
}
archive_pids=()
# 调度器对每个新完成的分片调用 recover_fitwmams_shard "$shard_id"
# 回收循环结束后等待所有归档任务
for pid in "${archive_pids[@]}"; do wait "$pid"; done
```

下载失败时保留隔离临时目录供排查，只重试失败片。归档失败时从本机重传，禁止覆盖远端不同内容。`[CHECKPOINT_STOP]` 表示尚有待运行分片。根据清单核对已完成和待运行列表，确认已完成片全部回收并归档后再释放本项目会话。全量回收后直接对本机 `pull` 目录执行第 7 节验核，无须再次从 Drive 下载。

---

## 7. 本机四道入库验核与清理闭环（[tools/colab_verify.py](../tools/colab_verify.py)）

云端产物 **严禁直接覆盖本地 `results/`**。先拉回隔离暂存区 `results/colab_staging/pull/<exp_id>/`，再依次通过四道硬门后原子晋升至对应新建子目录：

| 闸门 | 验核内容 | 失败动作 |
| --- | --- | --- |
| **Gate 1：溯源与 GPU 记录** | `manifest_sha256` 一致、全部分片 `.done.json` 与 `.tar.gz` 齐备且 `sha256` 吻合、无残留 `.tmp`、所有分片 `code_sha256`/`git_commit` 一致、记录同 `pairing_key` 实际 `gpu_family` | 溯源缺失/哈希损坏硬阻断；跨 GPU 默认放行并写告警（仅显式 `--strict-same-gpu` 时硬阻断） |
| **Gate 2：不变量与防覆写** | `master_seed == 20260926`、`shield is False`、临时解包检查所有 JSON/CSV 满足 `nonfinite == 0`、`physical_steps <= budget_physical_steps`、归档无路径穿越、目标严禁命中白名单封存文件或覆盖既有非空文件 | 硬阻断 |
| **Gate 3：本机独立统计复算** | 对所有含 `(pairs, before, after, eliminated, added)` 的 CSV/JSON 校验四格整数守恒，并用 `ads.comparison.submission_audit` 复算 `difference_pp`、`Tango 95/99%`、`Newcombe 95/99%`、`mcnemar_exact_p`，要求误差 `< 1e-12` | 硬阻断 |
| **Gate 4：白名单回归与原子晋升** | 执行 `python -m ads.comparison.submission_audit --verify` 确认原有九表无损；通过后将产物按 `<target_results_dir>/<shard_id>/...` 原子 `os.replace` 迁入，核验回执写入 `results/colab_staging/ingested/<exp_id>.receipt.json` | 硬阻断 |

```bash
# 仅挂载模式需要先拉取，夜间模式直接从 verify 开始
# 拉取产物 → 四道只读验核 → 原子晋升入库
./tools/colab_ctl.sh pull-results checkpoints/p0_6 results/colab_staging/pull/p0_6
python -m tools.colab_verify verify \
  --manifest results/colab_staging/manifests/p0_6.manifest.json \
  --staging-dir results/colab_staging/pull/p0_6
python -m tools.colab_verify ingest \
  --manifest results/colab_staging/manifests/p0_6.manifest.json \
  --staging-dir results/colab_staging/pull/p0_6
```

入库核验通过且结果确认无误后，按 [CLEAN.md](CLEAN.md) 清理 `results/colab_staging/pull/<exp_id>/` 与过期临时包（保留 `ingested/<exp_id>.receipt.json` 溯源回执）。

---

## 8. 推荐执行顺序

1. 本机完成 Z1–Z4 与 P0-1、P0-3、P0-4、P0-5，核验排除集并冻结代码和资产清单。
2. 依次调度 `p0_2 → p0_6 → p0_7`。每项回收后执行四道验核和九表回归。先确认分片已安全回收，再释放对应会话。
3. 按预登记决定执行 P1 各项。禁止依据 P0 显著性追加实验或轮次。P2 留作返修预案。
4. **协同算力探测习惯**：每启动一个新的多分片或独立新池阶段（含后续 `P2` 返修波次）前，按第 2.3 节主动探测 Colab 可用机型与并发上限，只要端到端净效率为正（除 `batch=1` 部署延迟外允许混卡协同与 `np.allclose` 数值复核），优先组织本机与 Colab 并行分担。

> **多工作站共享账号提示**：运行前用 `./tools/colab_ctl.sh status` 核查当前活跃会话与计算单元余额；只启停 `fitwmams-*` 会话，不干扰同账号其他工作站正在运行的任务。
