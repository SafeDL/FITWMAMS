# 长尾风险控制、反事实交通移交与失效纠正闭环：核心创新增强实验计划

**状态：全部固化脚本与受控物理实验处于“计划待执行”状态。** 本计划以 [研究设计与方法路线](RESEARCH.md) 第 3.5 节三项核心方法贡献（M1 / M2 / M3）及三段闭环接口证据为纲，同时落实两项铁律：

1. **抑制过度防御**（遵守 [长期约定与不变量](INVARIANTS.md) 第 14、16 条）：坚决剔除违背不变量、低统计功效自伤、测试集反馈驱动补丁以及从零重建已清理历史缓存的冗余防御任务；
2. **凡决定执行的实验，一律做到可比较的一致规模，绝不偷懒缩水**：新增实验全部与正文主表对齐统一规模与严格同池配对——M2 受控冲突检出跑满与表 III(b) 一致的 **`4 × 1,024` 全池**；M3 式 (13) 复杂路网消融跑满与表 V(b) 一致的 **`exiD/rounD × 3 轮 × 450,000` 步全组同步（必含 `uniform_op` 的 `7` 组）**；M3 `rounD` 匹配保持对照跑满与表 VI 一致的 **`5,000 + 5,000`（`10,000` 场景）四权重同步配对池**（`highD CaRL 306` 同规模独立验证池入 `P1`）；按需 `P1` 同源转化与复验审计均采用 `100%` 全池贯通或一致配额，不做小抽样或异源拼表。

首投默认 `P0` 主线严格执行物理步上限为 **`27,301,216` 步**（`P0-2` `2,441,216` + `P0-6` 七组搜索消融 `18,900,000` + `P0-7` `rounD` 四权重评测 `5,960,000`）；另计 `P0-7` 独立零重叠 `5,000 + 5,000` 场景生成与准入按封存核心层实测口径约 **`5,667,811` 步 / `6.08 h`**（合计总物理步约 **`~32.97M` 步**），RTX 4090 D 串行累计约 **`28.6–32.1 h`**（分 **`2–3` 个连续窗口**或分段调度完成）。文中标注的作者侧只读内存初核数值**尚未经正式固化脚本落盘，亦未纳入 [取数索引](../results/README.md) 正式白名单**。所有工作均在既有封存 M1 / M2 / 冻结 ADS 底座上开展，不推翻三段闭环路线，不重训基础模型。

---

## 1. 先行文档硬伤纠偏（0 仿真，优先改文核准）

依据 [长期约定与不变量](INVARIANTS.md) 第 14(6) 条，优先修正两处经源码与封存权重核实的文档—实现口径冲突：

1. **`DP-B` 训练来源纠错**：核查 [weights.csv](../results/ads/highD/diffusion_planner/repair/braking/student/weights.csv)、[brake_trial.py](../ads/comparison/highD/brake_trial.py) 与 `results/ads/highD/diffusion_planner/repair/braking/student/`（`preflight.csv`、`training.csv`、`anchors/`）证实：正式权重 `DP-B`（SHA-256 前缀 `5f7fc9c8`）由既有 `conservative` `250` 步权重起步，使用 `Adam`（学习率 `1e-5`、`batch=8`、`32` 步）从包含 `242` 个不同种子场景的制动锚点池中执行 `256` 次抽取，实际覆盖 `165` 个不同种子；**候选池与实际使用种子均与统一配方 `K_d* = 309` 名单无交集**，配置 A（零系数）保持原初始化权重。处置：保留 `DP-B` 封存实测成绩（长尾 `133→51`、自然 `108→41`）及其架构专用探索标杆定位，仅修正文稿“同一 `309` 示范池”表述，无需重训。
2. **M2 到达时间判据实现对齐**：核查 [deepening_models.py](../hierarchical_world_model/src/deepening_models.py) 中 `entry_interval()` 与 [paired_control.py](../hierarchical_world_model/exid_ind/paired_control.py) 中 `arrival()` 证实：收缩后的纵向判定半宽为 `1.45 + l/2 - w`，实现未显式截断至 `0`（负半宽对应空占用集合、零半宽在精确重合时仍可命中，无到达记 `+∞`）。处置：同步正文与补充材料式 (S1) 表述，不改动封存门控代码。

> **资产务实边界（遵守 `INVARIANTS` §16）**：本地已核验完好的核心资产包括全部封存逐例验收分片、正式权重、四域冻结 M1 生成器（`scenario_flow` + `residual_diffusion`）、四域 Benchmark B 各 `1,024` 场景机制池及 `highD` `2,048` 场景隔离开发面板（[streams.csv](../results/ads/highD/safety/streams.csv) + `3,584` 份完整场景 NPZ）。历史核心验收 `440` 输入批次、扩展评价 `220` 批次、`matching/reserved.csv.gz` 与逐录像快慢通道样本/评分缓存已按 [ads/README.md](../ads/README.md) 清理；**首投不重启已清理历史缓存的零起点重建，而是对所有新增对照在冻结一致规模的新零重叠池或完整机制池上同步评测，保证 100% 组间严格可比。**

---

## 2. 核心创新增强总览与一致规模矩阵

| 梯队与编号 | 支撑的核心创新（对齐 [RESEARCH.md §3.5](RESEARCH.md#35-核心贡献)） | 一致规模设计与核心产出 | 新增物理步上限 | RTX 4090 D 预估 |
| --- | --- | --- | ---: | --- |
| **Z1–Z4** | M1 / M2 / M3 证据底座固化 | 全量封存分片固化：过滤前有效性四格 + 共同有效 `4×4` 结局转移矩阵、三世界共同有效配对、定向共形同库存逐档/逐站暴露、严格支持内搜索覆盖 | `0` | CPU 秒至分钟级 |
| **P0-1** | **M1** 固定初态可控性与配额传导 | 全量 `8,192` 次固定初态跨档可达曲线（右删失统计）+ 逐站配额替换（`3:2:1→2:2:2→1:2:3`）向五套 ADS 合并暴露的单调传导 | `0` | `0 GPU h` |
| **P0-2** | **M2** 定向共形反事实移交（最强独立创新） | **对齐表 III(b) 完整规模：四域全量 `4 × 1,024` 场景 × 四分支**（标称 / 干预无响应 / 单跳 / 完整两跳）；复用已封存单尺度全向 `box_q`（零缓存重建）并零步加评单尺度定向判据，固定分支 2 无响应轨迹离线评分；附空间判据真值表 | `2,441,216` | `3–5 h` |
| **P0-3** | **M2** 有界两跳级联与社会证据门控 | 全量 `3 × 1,024` 单因素两跳移交边际效率（`3.84` vs 无界 `6.0` 次/例）+ 四域最终 `style_0.25.pt` 单社会维零漂移与参数响应核验 | `0` | `0 GPU h` |
| **P0-4** | **三段闭环接口贯通**（破除“系统集成”质疑） | M1→ADS 配额传导 + M1 条件未来 `K` 扰动直供 `560` 条入训示范 + **等容量 `1,834` 条下的风险—交互结构覆盖增益（`457 vs 438`）** | `0` | `0 GPU h` |
| **P0-5** | **M3** 强制交还最短充分指导 | 全量 `4,424` 例精炼较粗网格 `{1,2,4,8}` 进一步缩短 `1,201` 例（`27.15%`）、省 `1,699` 原生决策步；局部必要性与 `711` / `750` 互补拆解 | `0` | `0 GPU h` |
| **P0-6** | **M3** 式 (13) 复杂路网 `7` 组同步受控搜索消融 | **对齐表 V(b) 规模：同统一冻结排除集与公共随机流下 `7` 组同步满跑 `exiD/rounD × 3 轮 × 450,000` 步**（含必选 `uniform_op`），绝不混拼缺排除集的历史基线 | `18,900,000` | `17.0–17.3 h` |
| **P0-7** | **M3** `rounD Flow-Planner` 匹配保持对照（对齐表 VI 规模） | **对齐表 VI 规模：新建 `5,000 + 5,000`（`10,000` 场景）零重叠统一池，四权重同步精确配对**（`Base` / 原 `Keep` / `keep_verify` / `463` 修复），单列补充材料独立验证表 | `5,960,000`（另含准入估算约 `5.67M`） | `2.5–3.7 h` + 准入约 `6.08 h`（合计 `8.6–9.8 h`） |
| **P1-1** | **M3** `highD CaRL` 支持内 `306` 重训与匹配池（按需） | **对齐表 VI 规模：支持内重饱和 `306` 条并新建 `5,000 + 5,000` 零重叠统一池，四权重同步配对**（`Base` / `Keep` / `348` / `306`），单列补充材料独立验证表 | `5,960,000`（另含准入估算约 `1.52M`） | `1.7–2.7 h` + 准入约 `1.06 h`（合计 `2.8–3.8 h`） |
| **P1-2** | **闭环加分**：搜索→有效指导 `H` `100%` 全池转化（按需） | **`100%` 全池贯通，不做小抽样**：对 `exiD/rounD` 同源开发池 `CEM` 与 `adaptive_default` 全部 `3,068` 例去重 `Q` 运行全量交还精炼与覆盖归集，直接产出完整 `Q → H → K_d*` | 实测均步约 `~20.13M`（上限 `51.20M`） | `8–10 h`（`14 h` 容错窗口） |
| **P1-3** | **M3** 可避免性复验库等配额全策略审计（按需） | **五套 ADS 一致配额**：每套抽取 `100` 不同 `Q` + 至多 `100` 耗尽（不足全取，共 `803` 物理实例），嵌套增配 `8` 种替代动作双次复验并重验原动作 | `2,182,999` | `1.5–3.0 h` |
| **P2-1–P2-5** | **审稿返修预案（首投不跑，一旦启动均按一致规模）** | `P2-1` 已清理 M2 样本全量重建与 6 组离线消融；`P2-2` M1 同窗 `2×2` 全量与条件 `GMM-8`（`64×32` + `1,200` 配额）；`P2-3` 独立冻结多轮搜索；`P2-4` 学习曲线/指导长度/多种子/`DP-B` 受控损失；`P2-5` 外部 NPC 对齐 **`4 × 1,024`**、`batch=1` 延迟、第二架构与全策略确认池 | 返修单独登记 | 首投不运行 |

---

## 3. 前置零仿真全量只读固化（`Z1`–`Z4`，0 新增物理步）

将以下四项封装为只读脚本写入独立审计子目录，不触碰封存权重与原九张白名单源表，完成后须通过 `python -m ads.comparison.submission_audit --verify`：

- **Z1　安全结局 `4×4` 转移矩阵与有效性四格**：入口 [submission_audit.py](../ads/comparison/submission_audit.py)、[closed_loop_acceptance_report.py](../ads/comparison/closed_loop_acceptance_report.py)。**先在过滤前全部预分配配对身份上统计**双方有效、单方有效、双方无效及截尾重叠四格；**再在双方有效且未截尾的共同子集上**输出相对 `Base` 与 `Natural-Keep-Only` 的安全 / 仅碰撞 / 仅越界 / 双发生 `4×4` 转移矩阵。初核 `rounD` 长尾（`N=4,920`）相对 `Base` 新增仅越界精确分解为 `47` 例来自原安全 + `31` 例来自原仅碰撞（越界净增 `42` 例），自然池对应 `38` + `9`（净增 `31` 例），直接取代文稿中原 `40/37` 粗下界。
- **Z2　三交通世界共同有效统一分母配对稳定性**：入口 [natural_repair_eval.py](../ads/comparison/natural_repair_eval.py)（`read_cross_world()`）、[cross_world_robustness.py](../ads/comparison/cross_world_robustness.py)。按 `instance_id + root_id + policy_stream` 对齐三套正式交通世界，分别报告相对 `Base`（初核共同有效 `1,022 / 1,022 / 974 / 833 / 918`，`15` 项综合违规 `14` 降 `1` 平 `0` 恶化）与相对 `Natural-Keep-Only`（初核 `inD` 为 `919`，`13` 降 `2` 平）的共同有效分母，与各世界原有效主分母并列。
- **Z3　固定定向共形世界下同长尾库存逐档、逐站违规暴露**：入口 [quota_spectrum.py](../ads/comparison/quota_spectrum.py)。在完整长尾库存（非核心 `5,000` 例子池）上严格界定互斥区间 $B_0=\{R_{\mathrm{SEI}}\le u\}$、$B_1'=(u,z(1\%)]$、$B_2=(z(1\%),z(0.1\%)]$、M1 观测支持内 $B_3=(z(0.1\%),m_{\mathrm{obs}}]$（与包含 $B_3$ 的 M3 扩展最高档 $B_3^+$ 分列），剥离“先验切换”与“交通世界切换”，逐站与合并输出四格计数、相对倍率、百分点差、CMH 与单侧 Fisher 检验。
- **Z4　严格观测支持内搜索覆盖与分层效用**：入口 [discovery_alignment.py](../ads/comparison/discovery_alignment.py)、[trajectory_diversity.py](../ads/failure_search/trajectory_diversity.py)、[submodular_coverage.py](../ads/failure_search/submodular_coverage.py)、[discovery_exid_round_3round_summary.csv](../results/ads/dataset_comparison/closed_loop/discovery_exid_round_3round_summary.csv)。按原发现顺序与去重协议建立 `F`、`Q` 后再限定 $R_{\mathrm{SEI}}\le m_{\mathrm{obs}}$ 重算全局 `C_ε(Q)`（`0.5/1/2/4 m`）与有序效用 `F(σ_Q)`，保留超支持候选消耗的全部物理步。初核 `exiD`（`+4/+17/+9`）与 `rounD`（`+17/+52/+25`）六轮四尺度均保持正值（四尺度同源不视作独立重复），`highD CaRL` 首轮严格支持内 `Q` 领先（`242` vs `221`）、`C_{1m}(Q)`（`56` vs `74`）如实并列。

---

## 4. 第一梯队 `P0`：首投核心创新硬支撑（一致满规模，执行上限 `27.30M` 步 + `rounD` 准入约 `5.67M` 步，约 `28.6–32.1 h`）

### P0-1　M1 固定初态风险可控性与逐站配额向 ADS 暴露传导（0 新增物理步）
- **支撑创新**：证明三阶段条件分解先验在固定初态下具备风险调节自由度，且合规后逐站整数配额真实传导至 ADS 合并违规暴露。
- **入口与资产**：[quota_knots.py](../ads/comparison/quota_knots.py)、`results/ads/dataset_comparison/risk_quota/{domain}_conditional_knots/`、`quota_roster.csv`、`quota_design.json` 与定向共形长尾 `Base` 执行记录。
- **一致规模协议**：
  1. **全量固定初态可达曲线**：在四域各 `64` 个固定初态 × `32` 次条件 `K` 重采样（全部 `8,192` 次封存尝试）上，以初态为单位报告 `4 / 8 / 16 / 32` 次采样到达至少两档与三档的比例（初核两档：`highD 29→39→45→47/64`、`exiD 17→24→30→34/64`、`rounD 11→19→24→35/64`、`inD 13→17→20→22/64`）、首达尝试数（未达初态按右删失处理）、合规率及初态聚类区间。
  2. **逐站配额替换的实际暴露传导**：核验 `3:2:1 → 2:2:2 → 1:2:3` 每次以同站 `1/6` 的 `B3` 替换 `B1` 后五套 ADS 合并违规变化（初核五套全单调上升：`highD CaRL 17→21→28`、`highD Diffusion Planner 22→33→44`、`exiD CaRL 168→177→191`、`rounD Flow-Planner 477→554→647`、`inD VectorPlanner 534→539→566`）。因相邻配额共享 `5/6` 样本，对同站移出与新增子集做比较并附分站表与背景无效计数（不强做跨样本 McNemar 配对）；性质 1 解析下界约束输入风险增量 $[z(0.1\%)-z(1\%)]/6$，合并违规单调上升作为实证传导证据。
- **拟输出目录**：`results/ads/dataset_comparison/risk_quota/mechanism_audit/`。

### P0-2　M2 四域全量 `4 × 1,024` 受控反事实冲突检出面板与空间判据核验（`2,441,216` 步，`3–5 h`）
- **支撑创新**：与表 III(b) 保持 **100% 同池、同规模（四域各 `1,024` 场景）**，彻底补齐 M2 前端机制在真实偏离条件下的事件级冲突检出能力与单跳/两跳闭环因果对比。
- **入口与资产**：[deepening_pillars.py](../hierarchical_world_model/comparison/deepening_pillars.py)、[frenet_conformal.py](../hierarchical_world_model/src/frenet_conformal.py)、[deepening_models.py](../hierarchical_world_model/src/deepening_models.py) 及本地已核验完整的四域 Benchmark B 各 `1,024` 场景机制池（实测封存 [benchmark_b.csv](../results/hierarchical_world_model/dataset_comparison/handover_deepening/integrated/benchmark_b.csv) 单支四域合计 `53.30 min`：`highD 15.35 min`、`exiD 10.62 min`、`rounD 20.96 min`、`inD 6.37 min`，直接乘四为 `3.55 h`；因历史实验开启了多进程与 `highD` 批量 `16` 而原刺激脚本逐例运行，工程窗口按 **`3–5 h`** 预留并用首批正式场景校准吞吐）。
- **一致规模协议**：
  1. **冻结单刺激分配与因果方向入口（四域全量 `4 × 1,024` 四分支）**：`2,441,216` 步上限（`4 × 1,024 × 4 × 149`）对应**每例 `1` 种固定非零刺激**（若同例同时运行制动与切入，即使共享标称分支也需 `7` 分支 `4,272,128` 步）。正式冻结方案：每域按站点与冻结实例哈希分层分配 **`512` 例制动（`-4.5 m/s²`）+ `512` 例横向切入（`1.2 m`）**，沿用 [deepening_pillars.py](../hierarchical_world_model/comparison/deepening_pillars.py) 的第 `40` 帧干预锚点与 `30` 步（`1.2 s`）持续时间；**抵达第 `40` 帧后再依据当前可见邻车与合法道路方向确定刺激方向**（修复原非直道实现进入循环前预读未初始化 `world.trace` 的问题），对无有效刺激机会场景保留原始分母并单列资格不足与实际达到幅度。同时**显式冻结第 `40` 帧前的锚点前处理规则**（注记封存 Benchmark B 完整方法在四域共有 `788` 例首次移交发生在第 `40` 帧之前），避免四分支在干预发生前提前分叉。每例同步运行同一刺激、同一物理约束与同一外生随机源下的四分支：
     - 分支 1：原标称无额外干预；
     - 分支 2：自车施加固定干预、邻车维持标称参考（以前两分支真实物理接触、冲突区占用与相对运动定义离线事件真值，排除原标称固有冲突）；
     - 分支 3：同干预 + **单跳**定向共形反事实移交（$H_{\mathrm{hop}}=1$）；
     - 分支 4：同干预 + **完整两跳**定向共形反事实移交（$H_{\mathrm{hop}}=2$）。
  2. **无偏固定路径离线评分与零缓存重建基线复用**：取消易因早触发误报截断其他方法评价机会的“首次移交前共同无响应历史”，改为**所有离线检测器一律固定在分支 2 无响应轨迹上仅打标不干预**，在统一 `1.6 s` 视界内按“自车—邻车对 + 事件时间”一对一匹配（合并重复报警、标称固有事件单列），统计事件级 `precision`、`recall`、漏检率、检出提前量与每例真冲突对应移交数；由分支 3 与分支 4 直接给出与表 III(b) 同规模的单跳 vs 两跳闭环挽救与二级互撞抑制因果对比。**零缓存重建复用已封存基线**：四域单尺度全局全向 `box_q` 已完整封存在 [highD](../results/hierarchical_world_model/highD/handover_deepening/convergence/calibration.json)（`4.649102` @ `99%`）、[exiD](../results/hierarchical_world_model/exiD/handover_deepening/convergence/calibration.json)（`2.804396` @ `95%`）、[rounD](../results/hierarchical_world_model/rounD/handover_deepening/convergence/calibration.json)（`4.386408` @ `99%`）、[inD](../results/hierarchical_world_model/inD/handover_deepening/convergence/calibration.json)（`4.829464` @ `99%`）且预测器权重 SHA-256 校验一致，直接复用正文表 III(a) 同款单尺度全向包络基线；**同步在同一分支 2 无响应轨迹上以 `0` 新增物理步加评已封存的单尺度定向判据**，与双尺度曲率分层完整门控及类 LitSim 确定性判据并列，清晰拆解“方向选择”与“双尺度曲率分层完整模型”两段贡献。
  3. **空间判据完整逻辑真值表（0 步）**：按 [frenet_conformal.py](../hierarchical_world_model/src/frenet_conformal.py) 实际表达式 $L\le 0 \land \big[D>0.35 \lor (m_1\le 0 \land [D>0.02 \lor (m_0\le 0 \land P>0.02)])\big]$ 构造覆盖 $L=0$、$D=0.35$、$D=0.02$、$P=0.02$ 及双接触位移保守守卫（含 `m0=-0.50, m1=-0.10` 与 `m0=0.005, m1=-0.005` 等边界）的确定性单元测试表，确保代码与正文公式严格一致。
  4. **底座边界**：保持封存 `exiD 95%` 主底座不变（正文明确 `Test` 属冻结回归）；表 III(a) 已封存全向、单尺度定向、双尺度曲率分层三档对照，首投不从原始数据重建已清理的千万级 `*_scores.npz` 缓存（返修按需见 `P2-1`）。
- **拟输出目录**：`results/hierarchical_world_model/dataset_comparison/handover_deepening/conformal_audit/`。

### P0-3　M2 有界两跳因果级联边际效率与社会证据门控结构核验（0 新增物理步）
- **支撑创新**：强化 M2 有界两跳级联（$H_{\mathrm{hop}}=2$）的移交成本—收益优势，以及 $e_{\mathrm{soc}}$ 证据门控的结构可解释性。
- **入口与资产**：[deepening_cascade.py](../hierarchical_world_model/src/deepening_cascade.py)、[cascade_response.py](../hierarchical_world_model/comparison/cascade_response.py)、[cascade_summary.csv](../results/hierarchical_world_model/dataset_comparison/handover_deepening/upgrades/cascade_summary.csv)、`results/hierarchical_world_model/*/handover_deepening/cascade/` 与四域最终 `seam_smooth/style_0.25.pt`。
- **一致规模协议**：
  1. **有界两跳移交边际效率**：在三非直道各 `1,024` 例单因素级联全池分片上固化不同分母下的移交效率（初核：移交总数 `1,246 → 1,369 → 1,381`，邻车互撞 `69 → 37 → 35`，背景失效 `74 → 43 → 41`；单跳→两跳实际二跳触发 `149` 次、净增移交 `123` 次、净减互撞 `32` 例即 **`3.84` 次移交/例**、消除原互撞 `34` 例即 `3.62` 次/例；无界再净减 `2` 例需 `12` 次移交即 **`6.0` 次/例**），同时统计实际触发移交的独立偏离源数（不与完整融合集成世界的 `35/41` 混拼）。
  2. **社会证据门控结构核验**：在四域最终 `style_0.25.pt` 上确认（a）$e_{\mathrm{soc}}=0$ 时社会潜变量后验 $\mu_6,\sigma_6$ 与群体先验的精确零漂移；（b）固定最终编码器、历史与其余两路门控，仅干预社会门控 $e_{\mathrm{soc}}$ 量化后验与解码礼让角的响应幅度（不将同时关闭三路门控的非最终 `convergence/style_encoder_nogate.pt` 混作单社会门控归因）。
- **拟输出目录**：`results/hierarchical_world_model/dataset_comparison/handover_deepening/upgrades/cascade_marginal_audit/` 与 `results/hierarchical_world_model/dataset_comparison/handover_deepening/style_gate_audit/`。

### P0-4　三段闭环接口贯通与等容量下的风险—交互结构覆盖增益（0 新增物理步）
- **支撑创新**：以全量逐例复算的高信噪比三层接口证据破除“三段框架仅为模块拼接”的质疑（替代在 `0.10–2.03 pp` 净差下功效受限的全链末端 `ΔV` 替换，近似设计 MDE 为 `0.68–1.53 pp`）。
- **入口与资产**：[natural_repair_selection.py](../ads/comparison/natural_repair_selection.py)、[submodular_coverage.py](../ads/failure_search/submodular_coverage.py)、`supply/discovery/{0,1,2}/attempts.csv.gz`、`supply/choices.csv.gz`、`natural_repair/selection/roster.csv` 与训练抽取记录。
- **一致规模协议**：
  1. **M1 → ADS 风险传导**：衔接 `P0-1` 逐站配额替换下的五套 ADS 合并暴露单调上升。
  2. **M1 → M3 条件未来 `K` 扰动逐例供材溯源**：逐例关联全量发现→交还→选材→训练（初核：仅单块条件未来 `K` 扰动、排除联合扰动即直供 `1,254 Q → 1,098 H → 560` 条最终入训示范，五套为 `98 / 26 / 127 / 151 / 158`，全部 `1,898` 条均在训练记录核实）。
  3. **M1 + M2 → M3 等容量下的风险—交互结构覆盖增益（主机制证据）**：在全部 `4,424` 例 `H` 上固定种子、几何距离与确定性贪心序，分别屏蔽 M1 风险档与 M2 因果交互标签重放选材，**在各 ADS 等容量前缀（`340 / 303 / 331 / 445 / 415`，合计 `1,834` 条）上剥离样本量差异**（初核保留独立“种子×风险交互格”：完整双标签 **`457`**、仅风险 `451`、仅交互 `444`、均屏蔽 **`438`**），并列保留自然饱和容量（`1,898 / 1,889 / 1,845 / 1,834`）、逐域分解、二跳级联供材（`29 Q → 26 H → 18` 入训）以及未介入选材的教师动作模式与指导长度分布。**归因边界**：因完整标签同时参与选材与覆盖统计（且 `19` 格增量中 `11` 格来自 `inD`），正文严格将其定性为**等容量下的风险—交互结构覆盖增益**，仅作机制耦合与结构覆盖证据，不引申为独立信息论增益或下游安全因果增益。
- **拟输出目录**：`results/ads/dataset_comparison/closed_loop/closed_loop_interface_audit/`。

### P0-5　M3 最短交还指导的实际精炼压缩贡献与互补拆解（0 新增物理步）
- **支撑创新**：放大 M3 中辨识度极高的“强制交还字典序最短充分指导 `[t*, t*+k*)`”机制价值。
- **入口与资产**：[handback.py](../ads/common/handback.py)、[closed_loop_supply.py](../ads/comparison/closed_loop_supply.py)、[handback_supply.py](../ads/comparison/handback_supply.py)、[handback_intersection_summary.csv](../results/ads/dataset_comparison/closed_loop/handback_intersection_summary.csv) 及 `supply/cases/{instance_id}/attempts.csv.gz`。
- **一致规模协议**：
  1. **精炼压缩与局部必要性**：在全部 `4,424` 例有限指导成功案例上对比粗网格 `{1,2,4,8}` 与最终精炼解（初核：精炼进一步缩短 **`1,201 / 4,424 = 27.15%`**，五套为 `132 / 524 / 148 / 264 / 133`，累计节省 **`1,699` 个原生决策指导步**；`2,067` 例 $k^*>1$ 首末步撤除与 `4,248` 例幅度减半均零通过，补明其余 `176` 例幅度未检系原强度已达最小档 `0.25`）。
  2. **在线 `Q` 与全程教师互补全分解**：固化全部 `4,869` 例在线 `Q` 的精确 `2×2` 互补表（双成 `3,916`、仅有限交还成功 `508`、仅全程教师成功 `242` 其中 `rounD` 占 `161`、双败 `203`），明确区分 **`711 = 508 + 203`**（在线 `Q` 中全程教师未通过）与 **`750 = 508 + 242`**（两离线方案双向不一致），并细拆 `inD 505` 例差异（有限指导挽救 `321` 例）。
- **拟输出目录**：`results/ads/dataset_comparison/closed_loop/handback_refinement_audit/`。

### P0-6　M3 式 (13) 复杂路网 `7` 组同步受控搜索消融（`18,900,000` 步，`17.0–17.3 h`）
- **支撑创新**：直接回应核心方法评审追问——复杂路网相对 `CEM` 的持续覆盖优势究竟来自真实成本归一化、复合新颖性信用、可避免性反馈、自适应算子分配，还是优化目标更换本身。
- **入口与资产**：[closed_loop_discovery.py](../ads/comparison/closed_loop_discovery.py)、[terminal_operator_allocation.py](../ads/failure_search/terminal_operator_allocation.py)、[discovery_allocation.py](../ads/comparison/discovery_allocation.py)、[cross_domain_search.py](../ads/common/cross_domain_search.py)、[matching_policy.py](../ads/comparison/matching_policy.py) 与 [discovery_development_totals.csv](../results/ads/dataset_comparison/closed_loop/discovery_development_totals.csv)（封存历史六场累计：`adaptive_default 2.468 h`、`cem 2.370 h`，组均 `2.419 h`，`7` 组理论约 `16.9 h`，计初始化后预留 `17.0–17.3 h`）。
- **一致规模协议**：
  1. **前置共用统一冻结排除身份入口（解决 `rounD` 初始化断点）**：因 `RingSource.__init__()` → `ring.exclusions()` → `fresh_search.exclusions(3)`（见 [curved_intake.py](../ads/comparison/curved_intake.py)、[diagnostic_search.py](../ads/flow_planner/rounD/diagnostic_search.py)、[fresh_search.py](../ads/flow_planner/rounD/fresh_search.py)）强制依赖本地已缺失的 `results/ads/rounD/flow_planner/search/fresh/{0,1,2}/identities.csv` 与 `observed_routes/shared_roots_admission.csv`，启动前须先为 `P0-6` 新搜索与 `P0-7` 新验收建立**共用统一冻结排除入口**，聚合现存完整唯一的 [quota_pool.csv](../results/ads/dataset_comparison/risk_quota/quota_pool.csv)、[natural_pool.csv](../results/ads/dataset_comparison/risk_quota/natural_pool.csv)（每域各 `7,500` 条四字段全齐）与留存开发/供材/训练/机制身份；文中将“零重叠”严格限定在该可核验的冻结身份集合内，不超范围宣称全历史排重。
  2. **`7` 组全量同步满跑（`uniform_op` 必选）**：**仅在 `exiD` 与 `rounD` 执行**（`highD` 不强凑不存在的几何新颖性消融）。在独立目录一次性冻结上述统一排除集与全新公共随机流命名空间，**`7` 组同步满跑 `2 域 × 3 轮 × 450,000` 步 = `42` 场 / `18,900,000` 步**（绝不混拼缺排除集的历史基线，单列为受控机制消融表，不覆盖正文表 V(b) 封存三轮主表）：
     - 参照基线：`adaptive_default`（完整方法）、`cem`（原始交叉熵法）；
     - 核心消融：`no_cost`（分配器替换为固定单次尝试成本 `149(1+n)`，保留真实物理计费）、`plain_Q`（首次行为去重 `Q` 二值奖励 + 实际成本分母）、`plain_F`（首次去重 `F` 二值奖励，照常执行双次复验并扣步，隔离算子分配环节的可避免性信用）、`cem_novelty_matched`（保留原 `CEM` 先验/父代/核/更新频率，仅将精英目标对齐选前档案上的在线 `Q` 几何新颖性）；
     - **必选第七组 `uniform_op`**：仅增约 `+2.42 h`；因 `CEM` 同时改变了父代机制与提议分布，无法替代单块算子均匀分配对照。
  3. **精确语义与归因边界**：`uniform_op` 仅将单块算子 `80%` 份额改为均匀分配，保留 `20%` 联合扰动与原父代调度；`plain_Q` 同时去除几何新颖性与重复降权，归因表述为**复合新颖性信用消融**（不宣称纯几何单因素消融）。统一预冻结 `1 m` 的 `C_ε(Q)` 为主要覆盖终点（同报 `Q`、4 尺度、`F(σ_Q)`、集中度与成本）。
- **拟输出目录**：`results/ads/dataset_comparison/closed_loop/search_controlled_ablation/`。

### P0-7　M3 `rounD Flow-Planner` 匹配保持对照（对齐表 VI `5,000 + 5,000` 规模，执行上限 `5.96M` 步 + 准入约 `5.67M` 步，合计约 `8.6–9.8 h`）
- **支撑创新**：在首投阶段正面闭合 `rounD` 零纠错 `400` 步匹配保持归因缺口，以与正文表 VI 一致的 **`5,000` 长尾 + `5,000` 自然（`10,000` 场景）** 规模和四权重同池配对，分离 `400` 步优化与纠错示范的净安全贡献。
- **入口与资产**：[acceptance_intake.py](../ads/comparison/acceptance_intake.py)（`CORE = 5000`）、[acceptance.py](../ads/comparison/acceptance.py)、[keep_verify/weights.pth](../results/ads/rounD/flow_planner/closed_loop/natural_repair/training/keep_verify/weights.pth)（`243.18 s`，已核验 `249` 有效开发场景零安全结局漂移）、[quota_admission.csv](../results/ads/dataset_comparison/risk_quota/quota_admission.csv)、[natural_admission.csv](../results/ads/dataset_comparison/risk_quota/natural_admission.csv) 及冻结 `rounD` M1 生成器权重。
- **一致规模协议**：
  1. **绕开旧硬编码并计入真实准入成本**：新入口绕开 [acceptance_intake.py](../ads/comparison/acceptance_intake.py) 硬编码的旧输出目录与旧随机流，**复用 `P0-6` 建立的统一冻结排除身份入口**（解决 `RingSource.__init__()` 断点）生成严格零重叠的独立 `5,000 + 5,000` 场景统一池。依据封存核心层准入实测（`rounD` 长尾 `24,245` 提议 / 准入率 `20.62%` / `3,309,141` 步 / `3.91 h` + 自然 `16,860` 提议 / 准入率 `29.66%` / `2,358,670` 步 / `2.17 h`），场景生成准入预计耗费 **`41,105` 次提议、`5,667,811` 步、`6.08 h`**（历史批次累计墙钟口径）。
  2. **四权重同步配对评测（执行上限 `5,960,000` 步，`2.5–3.7 h`）**：在同一独立池上同步评测 **`Base`、原 `Natural-Keep-Only`、`keep_verify`（零纠错 `400` 步匹配对照）与原 `463` 修复权重**四套模型，统一按 Tango `99%` CI、Newcombe–Wilson 方法 10 与双侧精确 McNemar 报告碰撞、越界与共同安全进度。
  3. **表 VI 叙事边界与功效表述**：正文表 VI 保持为唯一核心修复主表与冻结 `20` 项 Holm（`α=0.01`）确认性检验族；本独立验证池单列为**补充材料独立验证表**，主对比固定 **`463 vs keep_verify`**（同池 `Base` 与原保持对照作参照），严禁跨池配对、合并分母或择优替换正文结果。注明相同的 `5,000 + 5,000` 仅保证样本规模一致，配对统计功效取决于不一致事件数（不预称与表 VI 同等功效）。
- **拟输出目录**：`results/ads/dataset_comparison/closed_loop/matched_scale_repair_verification/rounD_keep_verify/`。

---

## 5. 第二梯队 `P1`：高杠杆按需深化（同样严守可比较一致规模）

> **预登记原则**：`P1` 各项在执行前依据算力窗口与正文主张深度预先决定是否启动，严禁根据 `P0` 显著性临时追加；**一旦决定执行，必须按下列完整可比规模跑满，不做抽样缩水。**

### P1-1　M3 `highD CaRL` 支持内 `306` 重训与 `5,000 + 5,000` 四权重同步配对（执行上限 `5.96M` 步 + 准入约 `1.52M` 步，合计约 `2.8–3.8 h`）
- **定位与既有证据**：[observed_support_sensitivity.csv](../results/ads/dataset_comparison/closed_loop/observed_support_sensitivity.csv) 已封存固定权重在支持内评价的长尾综合违规 `74→24`，本项属进一步稳健性加固，优先级置于首投 `P0-6` 与 `P0-7` 之后。
- **一致规模协议**：
  1. **支持内重新饱和与重训**：在 `933` 例支持内 `H` 池重新运行确定性贪心饱和，精确复现原 `348` 剔除 `42` 条超 `m_obs`（含 `36` 条超出拟合自然分布支持）后的 **`306` 条**集合（冻结新归集顺序，记录 `211` 处位置变化；严禁零增益补齐至 `348`）。固定原 `250` 步、纠正批 `8`、保持批 `16`、主种子 `20260926` 微调单模型（末次检查点，训练约 `6 s`，并列报告平均纠正抽取次数 `5.747 → 6.536`）。**归因边界**：因样本容量（`348→306`）、归集顺序与平均重复暴露同时改变，本项检验的是**支持内重选与重训配方整体稳健性**，而非单一移除超支持样本的纯单因素归因。
  2. **独立 `5,000 + 5,000` 池与准入实测**：绕开旧硬编码并复用冻结排除入口，由冻结 `highD` M1 生成器生成零重叠独立统一池。依据 [quota_admission.csv](../results/ads/dataset_comparison/risk_quota/quota_admission.csv) 与 [natural_admission.csv](../results/ads/dataset_comparison/risk_quota/natural_admission.csv) 核心层实测（`highD` 长尾 `6,393` 提议 / `78.21%` / `778,376` 步 / `0.89 h` + 自然 `5,480` 提议 / `91.24%` / `742,169` 步 / `0.17 h`），准入预计耗费 **`11,873` 次提议、`1,520,545` 步、`1.06 h`**；同步评测 **`Base`、`Natural-Keep-Only`、原 `348` 权重与新 `306` 权重**（执行上限 `5,960,000` 步，`1.7–2.7 h`）。结果单列补充材料独立验证表，主对比固定 **`306 vs 348`**，不与正文表 VI 混拼。
- **入口与目录**：[natural_repair_selection.py](../ads/comparison/natural_repair_selection.py)、[natural_repair_training.py](../ads/comparison/natural_repair_training.py)、[handback_training.py](../ads/comparison/highD/handback_training.py)、[roster.csv](../results/ads/highD/carl/closed_loop/natural_repair/selection/roster.csv) → `results/ads/dataset_comparison/closed_loop/matched_scale_repair_verification/highD_support306/`。

### P1-2　搜索覆盖向有效交还指导 `H` 与饱和容量 `K_d*` 的 `100%` 全池同源转化（实测均步约 `~20.13M` 步，`8–10 h` / `14 h` 容错窗口）
- **一致规模设计**：**不做 `384` 例小抽样**——对 `exiD` 与 `rounD` 同源开发搜索（三轮）中 `cem` 与 `adaptive_default` 产出的**全部去重 `Q`（`exiD 1,307` + `rounD 1,761` = `3,068` 例独立 `instance_id`，含 `103` 例跨方法共享实例可复用精炼、统计分别归还各方法）**建立与 `load_item()` 兼容的统一字段入口（由原始尝试表补齐缺失顶层字段并核验），跑满 **100% 全池离线最短交还精炼与确定性嵌套凹覆盖归集**（按 [handback_intersection_summary.csv](../results/ads/dataset_comparison/closed_loop/handback_intersection_summary.csv) 封存实测平均每例精炼步数 `exiD 7,461`、`rounD 5,894` 推算实际约 `~20.13M` 步，理论最坏上限 `51,198,784` 步），直接输出与正文完全同口径的全池 `Q → H → K_d*`、单位步成功指导产出、`12` 格覆盖与指导几何覆盖对比。
- **墙钟说明**：[closed_loop_supply.py](../ads/comparison/closed_loop_supply.py) 未保存独立精炼汇总墙钟字段；按逐例 `choices.csv` 写入时间剔除 `rounD` 第 `838` 例后约 `9.29 h` 跨任务空窗外推，历史 `1,415` 例连续耗时约 `3.48 h`，折算 `3,068` 例约 **`7.4 h`**，故正常排程 **`8–10 h`**（`14 h` 作为容错窗口）。
- **入口与目录**：[closed_loop_supply.py](../ads/comparison/closed_loop_supply.py)、[handback_supply.py](../ads/comparison/handback_supply.py) → `results/ads/dataset_comparison/closed_loop/search_to_handback_conversion/`。

### P1-3　可避免性复验库等配额全策略审计（五套 ADS 各 `100 Q + ≤100` 耗尽，上限 `2,182,999` 步，`1.5–3.0 h`）
- **一致规模设计**：替代五套合抽 `100+100` 的低精度抽样，基于 [search_avoidability.csv](../results/ads/dataset_comparison/closed_loop/search_avoidability.csv) 按**五套 ADS 一致配额**分层抽取每套 `100` 个不同 `Q`（合计 `500` 例）与每套至多 `100` 个不同耗尽实例（不足 `100` 例的全量纳入：`highD CaRL 1`、`highD DP 2`、`exiD 100`、`rounD 100`、`inD 100`，合计 `303` 例，总计 `803` 个不同物理实例），嵌套增配 `8` 种可执行替代动作执行双次复验并同步重验原 `500` 例 `Q` 的原替代动作（上限 `803 × 2,533 + 500 × 298 = 2,182,999` 步，不回写正式 `Q`）。**统计限制**：必须明示（1）`highD` 耗尽样本仅 `1 / 2` 例全取，无法与其他三套取得同等总体推断精度；（2）每套 `100` 例 `Q` 即使零失败，单侧 `95%` 失败率上界仍约 `2.95%`（且种子谱系集中降低有效独立样本量）；（3）“未找到替代动作”仅表示原协议动作库下未检出，不可解释为物理不可避免。
- **拟输出目录**：`results/ads/dataset_comparison/closed_loop/avoidability_library_audit/`。

---

## 6. 第三梯队 `P2`：审稿返修预案（首投不跑，一旦启动均保持一致规模）

- **P2-1　M2 已清理样本全量重建与完整 6 组离线消融**：仅当审稿人要求在表 III(a) 三档之外再细拆曲率分层“有/无收缩”与 `exiD` 留一录像逐折校准时，从原始自然数据完整重建 `conformal_handover/samples/` 与 `dual_scale/samples/`，经完整配置 `E` 回归验收后运行 6 组消融与 25 Hz 真实 40 步稠密覆盖。
- **P2-2　M1 同窗 `R_SEI` 全量 `2×2` 重算与条件 `GMM-8` 同接口对照**：仅当审稿人要求时启动；条件 `GMM-8` 对齐 `P0-1` 相同的 `64 × 32` 固定初态与 `1,200` 场景配额交付规模（注：[evaluation_summary.json](../results/normalizing_flow/highD/reports/evaluation_summary.json) 已显示条件 Flow 在 Sliced Wasserstein `0.0615 vs 0.1046` 与 C2ST AUC 偏离 `0.0699 vs 0.1361` 上优于无条件 `GMM-8`）。
- **P2-3　独立冻结多轮搜索重复实验**：作为全新独立冻结重复预登记全部域、方法与随机流，与既有三轮分列报告（禁止事后追加；`3 方法 × 2 域 × 7 轮 = 42 场 / 18.9M` 步，`highD/inD` 三基线补 2 轮为 `18` 场、四方法为 `24` 场）。
- **P2-4　选材学习曲线、受控指导长度、`DP-B` 受控 32 步损失与跨训练种子**：仅在返修要求时启动，每新增完整验收模型统一按表 VI 一致的 `10,000` 场景（`1.49M` 步）规模评估。
- **P2-5　外部 NPC 统一分叉面板、`batch=1` 部署延迟、非直道第二套 ADS 与全策略新确认池**：外部 NPC 对齐表 III(b) 规模跑满 **四域各 `1,024` 场景 × `5` 配置（`3,051,520` 步）**；`batch=1` 单步前向计时五策略 × 三权重 × `6,000` 步（`90,000` 次前向、`0` 物理步）；非直道第二兼容 ADS 与五策略 `10,000` 场景新确认池（`22.35M` 步）各自单独预登记立项。

---

## 7. 反过度防御红线与明确剔除项

以下 7 类设计已彻底剔除，兼顾“不自伤、不堆冗余”与“不做缩水偷懒对照”：

1. **禁止从零重建已清理的千万级历史样本缓存与验收输入批次**（遵守 `INVARIANTS` §16；需要一致大样本配对时，按 `P0-7` / `P1-1` 从冻结 M1 生成独立零重叠 `5,000 + 5,000` 池同步评测）。
2. **禁止为单域测试集越界追加 `rounD` 专用道路惩罚微调**（构成 Test 反馈驱动的方法篡改；以 `Z1` 完整 `4×4` 转移矩阵透明呈现权衡）。
3. **禁止做 EVT 相对经验分位的下游产量竞赛**（违背 `INVARIANTS` §5；EVT 价值锚定于统一稀有度标尺、支持端点 $e_\xi$ 诊断与性质 1 解析下界）。
4. **禁止以嵌套 CV 重选 `exiD` 主底座至 `99%`**（避免与封存 `95%` 闭环底座版本分裂）。
5. **禁止将 `highD CaRL` 支持内 `306` 条强行补齐至 `348` 条**（引入零边际增益样本，违背 `INVARIANTS` §6）。
6. **禁止以低功效的全链末端 `ΔV` 替换替代 `P0-4` 高信噪比逐例接口证据，亦禁止在决定要做的实验里用 `128` 场景 / 单权重拼旧 CSV / `384` 小抽样偷懒凑数**。
7. **禁止在既有正面结果上事后追加搜索轮次或看显著性临时加跑消融**。

---

## 8. 实测校准预算与共用执行协议

### 8.1 执行顺序与 RTX 4090 D 算力预算（基于 [efficiency_summary.csv](../results/ads/dataset_comparison/closed_loop/efficiency_summary.csv)、[benchmark_b.csv](../results/hierarchical_world_model/dataset_comparison/handover_deepening/integrated/benchmark_b.csv)、[discovery_development_totals.csv](../results/ads/dataset_comparison/closed_loop/discovery_development_totals.csv)、[quota_admission.csv](../results/ads/dataset_comparison/risk_quota/quota_admission.csv) 与 [natural_admission.csv](../results/ads/dataset_comparison/risk_quota/natural_admission.csv)）

| 步骤 | 内容 | 新增物理步上限 | RTX 4090 D 预估 |
| --- | --- | ---: | --- |
| **第 1 步** | 文稿直接纠偏：`DP-B` 锚点来源（`242` / `165`）与式 (S1) 到达半宽 | `0` | 改文完成 |
| **第 2 步** | 全量零仿真只读固化：`Z1–Z4`、`P0-1`、`P0-3`、`P0-4`、`P0-5` | `0` | CPU 分钟级 |
| **第 3 步** | `P0-2` M2 四域全量 `4 × 1,024` 四分支受控反事实面板 | `2,441,216` | `3–5 h` |
| **第 4 步** | `P0-6` `exiD/rounD` 全组同步 `7` 组 × `3 轮 × 450,000` 受控搜索消融（必含 `uniform_op`） | `18,900,000` | `17.0–17.3 h` |
| **第 5 步** | `P0-7` `rounD FP` `keep_verify` `5,000 + 5,000` 四权重同步配对池（另计历史准入估算） | 执行上限 `5,960,000` + 准入约 `5,667,811` | 执行 `2.5–3.7 h` + 准入约 `6.08 h`（合计 `8.6–9.8 h`） |
| **首投 `P0` 合计** | **全量零仿真固化 + 三项核心新仿真（执行上限与历史准入估算分列）** | **执行上限 `27,301,216` + 准入约 `5.67M`（总约 `~32.97M`）** | **串行累计约 `28.6–32.1 h`**（分 `2–3` 个连续窗口完成） |
| **按需 `P1-1`** | `highD CaRL` 支持内 `306` 重训与 `5,000 + 5,000` 四权重同步配对池 | 执行上限 `5,960,000` + 准入约 `1,520,545` | 执行 `1.7–2.7 h` + 准入约 `1.06 h`（合计 `2.8–3.8 h`） |
| **按需 `P1-2`** | `exiD/rounD` `100%` 全池 `3,068` 例 `Q → H → K_d*` 同源转化 | 实测均步 `~20.13M`（上限 `51.20M`） | `8–10 h`（`14 h` 容错窗口） |
| **按需 `P1-3`** | 五套 ADS 等配额复验库嵌套审计（`803` 物理实例） | `2,182,999` | `1.5–3.0 h` |

### 8.2 共用协议、统计口径与无损校验

1. **运行环境、统一排除入口与隔离**：从仓库根目录激活 `conda activate tread`，ADS 主种子固定 `20260926`，关闭外部安全护盾（`shield=False`），`25 Hz` 物理仿真，单方法单轮在线搜索上限 `450,000` 步。**启动 `P0-6` 或 `P0-7` 前，须先落地统一的冻结可追溯排除身份入口**（绕开 `acceptance_intake.py` 旧硬编码与 `RingSource.__init__()` 对缺失 `fresh/{0,1,2}/identities.csv`、`observed_routes/shared_roots_admission.csv` 的依赖），“零重叠”严格限定在该可核验冻结集合内。新产物写入各自独立子目录，严禁覆盖封存分片、权重或白名单表；开跑前冻结代码版本、工作区差异、权重摘要、随机流、排除集与总预算。
2. **物理计费与搜索汇报**：准入、背景、ADS 执行与替代动作双次复验均据实核销物理步；搜索联报 `F`、`Q`、`Q/F`、独立种子覆盖数、最大单种子占比（区分 `F` 与 `Q` 口径）、支持内/外分列、全局 `C_ε(Q)` 与分层效用 `F(σ_Q)`，多轮逐轮公开，四几何尺度不视作独立重复。
3. **双口径统计、验证表隔离与检验族冻结**：风险富集报计数、相对倍率、百分点差、逐站与合并检验；策略修复配对报有效对数、消除/新增、`pp` 绝对差、相对变化 `%`、Tango (1998) `95%/99%` 区间、Newcombe–Wilson 方法 10 配对区间与双侧精确 McNemar `p` 值（未做等效检验不声称统计等价）。既有 `20` 项综合违规 Holm（`α=0.01`）确认性检验族与正文表 VI 保持冻结；`P0-7`、`P1-1` 等新独立验证池一律单列**补充材料独立验证表**，严禁与正文表 VI 跨池混拼、合并分母或择优替换。执行前风险档用于主归因，四类因果交互结构标签属处理后变量，仅作对称描述与示范归集。
4. **无损复核与停止规则**：每完成一波次固化或实验，均运行 `python -m ads.comparison.submission_audit --verify` 核验原有九张正式白名单表零变动。实验按预登记预算与数据资格停止，全部正负结果如实留档。
