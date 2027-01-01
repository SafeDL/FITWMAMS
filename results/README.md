# FITWMAMS 实验结果与工程导航

## 中文初稿 v9 正式取数索引

[正文](../manuscript/中文初稿+v9.docx)与[补充材料](../manuscript/中文初稿+v9+补充材料.docx)围绕自动驾驶长尾场景测试展开。依次验证测试分布、交互式交通仿真、等预算失效搜索，最后用策略修复检验失效案例的应用价值。正式实验按[白名单与冲突裁决规则](../doc/INVARIANTS.md#7-论文正式实验白名单与历史数据禁用范围)取数。

**表 II 校核**　rounD Flow-Planner 在 5,511,741 个物理步下，自由抽样、低风险配额和高风险配额的可避免失效数依次为 **287 / 291 / 333**。v9 表 II 第 6 列已按封存分片校正。[配额源表](ads/dataset_comparison/risk_quota/quota_comparison.csv)按 `domain=rounD`、`planner=flow_planner`、`size=1200`、`method=evt`、`profile=3:2:1` 取 `equal_qualified`。inD 同档为 289。四域共同 600 例的补充图按另一规模单列。

| 论文问题 | 当前源表 | 取数口径 |
| --- | --- | --- |
| 表 I、S4 · 自然数据与模型规模 | [源窗分母](ads/dataset_comparison/source_denominators.csv) · 全量标定 [highD](evt/highD/evt_model.json)、[exiD](evt/exiD/evt_population.json)、[rounD](evt/rounD/evt_population.json)、[inD](evt/inD/evt_population.json) · [模型规模和开销](ads/dataset_comparison/closed_loop/efficiency_summary.csv) | `tail` 是总尾窗，`tail_retained` 是可表示尾窗。[整录像留出校准](evt/dataset_comparison/calibration.csv)单列，不能替代全量标尺 |
| 表 II · 风险配额能否调控测试难度 | [固定初态](ads/dataset_comparison/risk_quota/conditional_knots.csv) · [同池分档](ads/dataset_comparison/risk_quota/quota_bands.csv) · [配额对比](ads/dataset_comparison/risk_quota/quota_comparison.csv) · [跨世界富集](ads/dataset_comparison/closed_loop/risk_enrichment_across_worlds.csv) | 主配额取 `method=evt`，exiD 每组 600 例，其余域 1,200 例。四域共同 600 例另列。跨世界富集按 `world` 分列 |
| 表 III · 场景保持与响应 | [联合验证](hierarchical_world_model/dataset_comparison/handover_deepening/integrated/) · [传播消融](hierarchical_world_model/dataset_comparison/handover_deepening/upgrades/cascade_summary.csv) · [接管后行为](hierarchical_world_model/dataset_comparison/handover_deepening/four_pillars/pillar1_post_handover_realism.csv) · [外部对照](hierarchical_world_model/dataset_comparison/handover_deepening/external_npc/) | 主方案取 `M2-Final` 开头的行。事实误差按可评分窗口统计。exiD 为 23,665 / 23,703，inD 为 1,702 / 1,813。回放与全自主对照见[首轮同窗结果](hierarchical_world_model/dataset_comparison/conformal_handover/factual_accuracy.csv) |
| 表 IV · 环境对策略排序的影响 | [逐策略结局](hierarchical_world_model/dataset_comparison/handover_deepening/four_pillars/pillar4_planner_outcomes.csv) · [排序相关性](hierarchical_world_model/dataset_comparison/handover_deepening/four_pillars/pillar4_ranking_consistency.csv) | 在同一策略组内比较环境，保留并列和反转 |
| 表 V、S5 · 等预算失效发现 | [五套策略首轮](ads/dataset_comparison/closed_loop/discovery_alignment_run0_summary.csv) · [两域三轮](ads/dataset_comparison/closed_loop/discovery_exid_round_3round_summary.csv) · [可避免性](ads/dataset_comparison/closed_loop/search_avoidability.csv) · [失效构成](ads/dataset_comparison/closed_loop/search_diversity.csv) · [分站点覆盖](ads/dataset_comparison/closed_loop/search_diversity_sites.csv) | 每次 450,000 物理步，首轮和三轮均值分报 |
| 表 V · 交还与选材 | [交还复验](ads/dataset_comparison/closed_loop/handback_intersection_summary.csv) · [选材容量](ads/dataset_comparison/closed_loop/natural_repair_capacity.csv) · [逐方案计数](ads/dataset_comparison/closed_loop/natural_repair_acceptance_outcomes.csv) | 交还按 `scope=single_ads` 合并三轮。容量取 `candidate=minimal_k_star_natural`，逐方案结局按对照分列 |
| 表 VI–VII、S6–S8 · 修复效果 | [实录范围内](ads/dataset_comparison/closed_loop/observed_support_sensitivity.csv) · [核心层配对统计](ads/dataset_comparison/closed_loop/paired_score_statistics.csv) · [跨世界配对统计](ads/dataset_comparison/closed_loop/cross_world_score_statistics.csv) · [风险分解](ads/dataset_comparison/closed_loop/round_b1_risk_decomposition.csv) · [交互敏感性](ads/dataset_comparison/closed_loop/round_b1_social_sensitivity.csv) · [12 格分层](ads/dataset_comparison/closed_loop/strata_12cell_table.csv) | 五套策略全部报告。核心层长尾、自然各 5,000 个，跨世界每套 1,024 个。按 `pairs` 报有效配对数 |

**补充表 S7 的固定 32 例与 DP-B 对照**按 5,000 个核心场景复算。[多方案配对表](ads/dataset_comparison/closed_loop/natural_repair_acceptance_paired_effects.csv)含主方案与旧候选的同场比较。[DP-B](ads/highD/diffusion_planner/closed_loop/acceptance/DP-B/) 相对 Base 的结果需按[核心层读取逻辑](../ads/comparison/closed_loop_acceptance_report.py)对齐策略分片。上层 `acceptance_paired_effects.csv` 含扩展层，每种先验 7,500 个场景。

**历史材料的使用范围**　[实验记录](../doc/EXPERIMENTS.md)用于追溯方法演变、首次开封和停止依据。阶段 10 的 `acceptance_{outcomes,paired_effects,risk_causal_strata}.csv`、`cross_world_{outcomes,paired_effects}.csv` 与[固定 32 例图件](../figures/README.md#主实验与回放)仅供原协议复核和对照溯源。其扩展层、保守区间及历史图件不得替代表 VI–VII 的核心层和跨世界配对统计。

## 阶段 13 补充证据

下表按[预登记项目](../doc/current_exp.md)对应研究问题。核验新实验的隔离范围时，以[冻结排除清单](ads/dataset_comparison/closed_loop/frozen_exclusions/manifest.json)为准，运行 `python -m ads.comparison.frozen_exclusions verify` 可按原始来源逐项核对。各补充实验沿用自己的分母，不能追加到正文主表。

| 研究问题 | 原始证据 | 使用范围 |
| --- | --- | --- |
| §1 · DP-B 与到达时间判据 | [制动抽样记录](ads/highD/diffusion_planner/repair/braking/student/training.csv) · [权重来源](ads/highD/diffusion_planner/repair/braking/student/weights.csv) · [占用区间](../hierarchical_world_model/src/deepening_models.py) | 区分抽样次数与不同种子数。到达判据使用收缩后的纵向半宽 |
| M1 · 风险配额与违规暴露 | P0-1 [跨档可达性](ads/dataset_comparison/risk_quota/mechanism_audit/reachability.csv)与[替换](ads/dataset_comparison/risk_quota/mechanism_audit/replacements.csv) · Z3 [同库存分档对照](ads/dataset_comparison/risk_quota/conformal_band_exposure_audit/contrasts.csv) | 区分固定初态重采样、站点配额替换和固定交通世界下的档间对照 |
| M2 · 冲突检出与传播 | P0-2 [检测器](hierarchical_world_model/dataset_comparison/handover_deepening/conformal_audit/detectors.csv)与[分支配对](hierarchical_world_model/dataset_comparison/handover_deepening/conformal_audit/paired.csv) · P0-3 [级联边际效应](hierarchical_world_model/dataset_comparison/handover_deepening/upgrades/cascade_marginal_audit/marginal.csv)与[风格门控](hierarchical_world_model/dataset_comparison/handover_deepening/style_gate_audit/response.csv) | 四域各 1,024 例。冲突检出用无响应分支离线评分，传播与风格分别检验 |
| M3 · 等步搜索与复验 | Z4 [支持内覆盖](ads/dataset_comparison/closed_loop/support_restricted_search_audit/search.csv) · P0-6 [七组逐轮结果](ads/dataset_comparison/closed_loop/search_controlled_ablation/summary/per_run.csv)与[三轮均值](ads/dataset_comparison/closed_loop/search_controlled_ablation/summary/mean_3runs.csv) · P1-3 [替代动作库](ads/dataset_comparison/closed_loop/avoidability_library_audit/audit_summary.csv) | 支持内筛选保留原计费。七组比较限 exiD、rounD。动作库耗尽仅表示未检出安全替代 |
| M1–M3 · 从搜索到交还与选材 | P0-4 [实例来源](ads/dataset_comparison/closed_loop/closed_loop_interface_audit/lineage.csv)与[等容量覆盖](ads/dataset_comparison/closed_loop/closed_loop_interface_audit/coverage.csv) · P0-5 [精炼](ads/dataset_comparison/closed_loop/handback_refinement_audit/refinement.csv)与[互补性](ads/dataset_comparison/closed_loop/handback_refinement_audit/complement.csv) · P1-2 [全池转化](ads/dataset_comparison/closed_loop/search_to_handback_conversion/conversion_summary.csv) | 分别统计复验通过、交还通过和入训数量。共享案例按[去重计费表](ads/dataset_comparison/closed_loop/search_to_handback_conversion/unique_billing.csv)核算 |
| 修复 · 安全结局与共同有效对 | Z1 [结局转移](ads/dataset_comparison/closed_loop/safety_transition_audit/transitions.csv)与[有效性](ads/dataset_comparison/closed_loop/safety_transition_audit/validity_joint.csv) · Z2 [跨世界共同有效对](ads/dataset_comparison/closed_loop/cross_world_common_valid_audit/paired.csv) | 区分碰撞、越界和二者同时发生。共同有效对与逐环境有效对分报 |
| 修复 · 独立匹配验证 | P0-7 [rounD 保持对照](ads/dataset_comparison/closed_loop/matched_scale_repair_verification/rounD_keep_verify/evaluation/supplementary_paired.csv) · P1-1 [highD CaRL 支持内重训](ads/dataset_comparison/closed_loop/matched_scale_repair_verification/highD_support306/evaluation/supplementary_paired.csv) | 两个独立验证池各含长尾、自然各 5,000 例。按各自有效对报告，不并入表 VI 和 20 项 Holm 校正 |

### 补充实验分片的恢复与复核

日常核对直接读取上表的封存结果。以下分片存放在 `gdrive:FITWMAMS/checkpoints/`。九张投稿统计表的 `--verify` 仍可在本地运行。

| 项目 | Drive 下的相对路径 | 本地保留与完整复算条件 |
| --- | --- | --- |
| P0-2 | `p0_2/p0_2_full.tar.gz` | 保留四域冻结协议和 8 张 CSV。将归档解到临时目录，在解出的 `conformal_audit/` 上运行[受控反事实审计](../hierarchical_world_model/comparison/controlled_counterfactual_audit.py)的 `truth-table` 和 `summarize`，可逐表核对。 |
| P0-7 | `p0_7/rounD_keep_verify_pool.tar.gz` | 保留准入名单、计费、封存协议及评价分片。完整复算还要核对归档中的 200 个输入批次。 |
| P1-1 | `p1_1/highD_support306_pool.tar.gz` | 同上。另保留 [306 例重训权重](ads/dataset_comparison/closed_loop/matched_scale_repair_verification/highD_support306/training/weights.pth)。 |
| P1-3 | `p1_3/<策略>/<实例编号>.json` | 本地保留[逐例结局](ads/dataset_comparison/closed_loop/avoidability_library_audit/audit_cases.csv.gz)、五组汇总、名单与摘要。803 份原始动作记录已逐例核对。[冻结清单](ads/dataset_comparison/closed_loop/avoidability_library_audit/roster_manifest.json)中的脚本摘要与[当前脚本](../ads/comparison/avoidability_library_audit.py)不同，完整运行 `summarize` 仍需冻结版本。 |

从仓库根目录激活 `tread` 环境后，可用以下命令复核两个匹配池。各池使用独立的临时目录，复算只写评价副本。归档中的 `pool/` 包含原始协议与分片。

```bash
(
    set -eu
    base=results/ads/dataset_comparison/closed_loop/matched_scale_repair_verification
    work=$(mktemp -d)
    trap 'rm -rf -- "$work"' EXIT
    for key in p0_7 p1_1; do
        case "$key" in
            p0_7) study=rounD_keep_verify ;;
            p1_1) study=highD_support306 ;;
        esac
        tmp="$work/$key"
        mkdir "$tmp"
        archive="${study}_pool.tar.gz"
        for file in "$archive" "$archive.sha256"; do
            rclone copyto "gdrive:FITWMAMS/checkpoints/$key/$file" "$tmp/$file" --immutable
        done
        (cd "$tmp" && sha256sum -c "$archive.sha256" && tar -xzf "$archive")
        cp -a "$base/$study/evaluation" "$tmp/"
        python -m ads.comparison.matched_scale_repair_eval summarize \
            --study "$study" --pool-dir "$tmp/pool" --out-dir "$tmp/evaluation"
        for table in cost.csv supplementary_paired.csv; do
            cmp "$base/$study/evaluation/$table" "$tmp/evaluation/$table"
        done
    done
)
```

## 从实现到结果

方法和适用范围见[研究路线](../doc/RESEARCH.md)，科研图及绘图脚本见[图件索引](../figures/README.md)，运行环境与全仓测试见[共享工具](../tools/README.md#核验与绘图)，外部依赖见[上游源码与工作区](../external_resources/README.md)。

| 研究环节 | 实现 | 优先查阅的证据 |
| --- | --- | --- |
| 自然驾驶风险标定 | [轨迹与地图](../natural_dataset/README.md) · [事件提取与极值拟合](../process_dataset/README.md) | [整录像留出校准](evt/dataset_comparison/calibration.csv) · [交互构成](evt/dataset_comparison/interaction_counts.csv) |
| 长尾场景生成与风险控制 | [条件 Flow](../normalizing_flow/README.md) · [残差 Diffusion](../diffusion/README.md) | [同窗重建](diffusion/dataset_comparison/paired_reference_accuracy.csv) · [风险配额](ads/dataset_comparison/risk_quota/quota_comparison.csv) |
| 背景交通响应 | [分层交通世界](../hierarchical_world_model/README.md) · [HighwayEnv](../HighwayEnv/README.md) | [两跳移交与外部对照](hierarchical_world_model/dataset_comparison/handover_deepening/) |
| 失效发现与策略参数微调 | [ADS](../ads/README.md) · [五套策略与目录名](ads/README.md) | [等预算发现](ads/dataset_comparison/closed_loop/discovery_alignment_run0_summary.csv) · [选材容量](ads/dataset_comparison/closed_loop/natural_repair_capacity.csv) · [核心层配对](ads/dataset_comparison/closed_loop/paired_score_statistics.csv) · [跨世界配对](ads/dataset_comparison/closed_loop/cross_world_score_statistics.csv) |

论文制表使用原始数值，区分绝对率差（百分点）和相对变化（%）。[投稿统计与复核范围](ads/dataset_comparison/README.md#复核范围)列出可直接复算的九张表，以及原场景重跑所需的本地输入。

## 按数据集定位

| 研究阶段 | highD | exiD | rounD | inD |
| --- | --- | --- | --- | --- |
| 风险标定与事件 | [EVT](evt/highD/) · [独立验证](evt/highD/risk_validation/) | [EVT](evt/exiD/) | [EVT](evt/rounD/) | [EVT](evt/inD/) |
| 三阶段 Flow | [highD](normalizing_flow/highD/) | [exiD](normalizing_flow/exiD/) | [rounD](normalizing_flow/rounD/) | [inD](normalizing_flow/inD/) |
| 残差 Diffusion | [highD](diffusion/highD/) | [exiD](diffusion/exiD/) | [rounD](diffusion/rounD/) | [inD](diffusion/inD/) |
| 分层交通世界 | [highD](hierarchical_world_model/highD/) | [exiD](hierarchical_world_model/exiD/) | [rounD](hierarchical_world_model/rounD/) | [inD](hierarchical_world_model/inD/) |
| ADS 搜索与修复 | [CaRL](ads/highD/carl/closed_loop/) · [Diffusion Planner](ads/highD/diffusion_planner/closed_loop/) | [CaRL](ads/exiD/carl/closed_loop/) | [Flow-Planner](ads/rounD/flow_planner/closed_loop/) | [VectorPlanner](ads/inD/vector_planner/closed_loop/) |

## 目录与命名

- 分域结果使用 `results/<模块>/<数据集>/`。风险标定由 `process_dataset/` 生成，写入 `results/evt/`。`exid_ind/` 是匝道与交叉口共用的源码目录，产物分别归入 `exiD/` 和 `inD/`。
- 同口径汇总在各模块的 `dataset_comparison/`。ADS 在数据集下再按策略分目录，例如 [highD CaRL 的选材名单](ads/highD/carl/closed_loop/natural_repair/selection/roster.csv)。[统计口径](ads/dataset_comparison/README.md)区分当前核心层、固定 32 例对照与早期独立评价。
- 新结果优先复用已有目录，用文件名区分指标或实例。数据隔离、程序分批读写或冻结校验需要独立路径时才增设子目录。沿用数据集原始大小写，保留种子、录像编号、实例身份及既有冻结键。时间和修订写在说明内。路径解析见[共享工具](../tools/README.md)，命名规则见[清理规范](../doc/CLEAN.md)。

## 复核范围

原始轨迹、权重和大部分逐例批次按[版本库忽略规则](../.gitignore)保存在本地。冻结清单记录实验当时的身份。查看汇总表、从本地批次复算和重新仿真所需的输入各不相同，详见 [ADS 复核说明](../ads/README.md#复核)。

highD 的 [CaRL](ads/highD/carl/repair/independent/paper_evidence/README.md) 和 [Diffusion Planner](ads/highD/diffusion_planner/repair/paper_evidence/README.md) 保留配对逐帧 CSV。自然事件按片段编号关联本地 `evt/highD/natural_segments.csv` 与 `evt/highD/natural_risk_traces.npz`，受控干预轨迹在本地 `hierarchical_world_model/highD/bridge/intervention_traces.npz`。
