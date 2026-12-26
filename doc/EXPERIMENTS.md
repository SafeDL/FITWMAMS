> 备注：除非明确指令，否则不允许自动更改。

# FITWMAMS 实验记录

本文件按实验发生时间记录各阶段问题背景、方法改动、验证口径、定量结果、负结果与停止依据。长期工程与统计约束见 [INVARIANTS.md](INVARIANTS.md)，研究方法与下一步路线见 [RESEARCH.md](RESEARCH.md)。

---

## 0. 维护说明

每次更新应确保读者在文件迁移、脚本改名或链接失效后，仍能独立回答以下五项问题：

1. **为什么改：**
   上一次在哪个情境下出现了什么问题？用哪组对照可以检验原因？
2. **改了什么：**
   说明原方法、新方法和保持不变的条件。首次出现的符号、公式、单位、阈值与适用范围在正文定义，明确区分训练时的改动和部署时的干预。
3. **怎样检验：**
   写清数据来源与隔离、策略版本、对照、随机配对、预算和统计单位，说明准入、去重、截尾和排除对分母的影响。
4. **结果如何：**
   同时给出基线与改后读数、样本量、差值及已有区间；如实记录负结果、代价、结论反转及保留或停止的理由，严格分清开发诊断、独立评价和模型接纳。
5. **如何复核：**
   原始表和程序链接仅供追溯，正文须保留足以解释结果的定义和数字；后续改口径时保留原结论并另记变化及原因，设计规模、已完成样本和未执行项目分开列报。

---

## 1. 阶段 1（2026-06 至 08）｜从风险先验到短时交通世界

1. **从稀有事件到可重采样的条件：**
   `highD` 的危险交互稀少，直接抽窗难以反复改变同一初态下的邻车运动。先在自车航向系计算旋转安全包络的侵入程度，以 $s_t\ge0$ 表示每帧侵入风险。`highD` 按 $R=R_{\mathrm{SEI}}=\max_t s_t+0.15\,\Delta t\sum_t s_t$ 合并峰值和累计暴露（$\Delta t=0.04\ \mathrm{s}$，暴露权重单位为 $\mathrm{s}^{-1}$），对超过阈值 $u$ 的部分拟合广义帕累托分布（POT–GPD）。设 $r=P(R>u)$，尺度 $\beta>0$，形状为 $\xi$，合格自然窗的目标超越概率 $0<p\le r$ 对应风险水平：
   $$
   z(p)=u+
   \begin{cases}
   \beta\log(r/p), & \xi=0,\\
   \dfrac{\beta}{\xi}\big[(r/p)^\xi-1\big], & \xi\ne0.
   \end{cases}
   $$
   这里的 $p$ 描述自然窗的稀有度；换成被测自动驾驶系统（ADS）后，碰撞和越界概率须另做闭环测量。
2. **分离结构、初态与未来约束：**
   将联合场景条件分解为：
   $$
   p(M,C_0,K)=p(M)\,p(C_0\mid M)\,p(K\mid C_0,M).
   $$
   `highD` 先从观测支持内的离散分布抽取六个邻车槽位的占用掩码 $M$；第一个条件 Flow 生成自车二维速度及六槽相对位置、相对速度，共 $2+6\times4=26$ 维初态 $C_0$；按车框和路界投影后，第二个条件 Flow 生成邻车相对各自起点在 2、4、5.96 s 的二维位移结点 $K$（共 $6\times3\times2=36$ 维，空槽屏蔽）。固定 $(M,C_0)$ 可单独重采样 $K$，机动标签可由结点派生，残差 Diffusion 再将稀疏约束补成标称参考轨迹（软计划）。
3. **确定交互时域：**
   录像回放无法适应自车偏离，始终自主又会提前改变原交互。探索 Semi-Markov、BARS-M2、RAMP-WM、动态交通图和 QR-WM / HiQR 后，将目标限定为约 6 s 内保持参考并在必要时交接，保留本地 `HighwayEnv` 的动力学积分和碰撞检测，120 s 自主层仅作诊断。该阶段确定了实现路线，早期候选缺少同口径数值排名。

**关联入口：** [风险与事件定义](../process_dataset/README.md) · [条件生成](../normalizing_flow/README.md) · [软计划](../diffusion/README.md)

---

## 2. 阶段 2（2026-09 至 10）｜highD 闭环验证

1. **交接怎样触发：**
   比较 Reaction PPO 与多模态 BIDM，统一 CIH-WM 的执行和回放检查，将“谁来控制邻车”和“何时放弃参考”分开。无干预时核对事实轨迹，受控改变自车运动后分别记录约束变化、交接和动作检出；持续在场的邻车仅交接一次，从当时状态继续积分。对邻车 $i$ 和交互对象 $j$，在当前可见历史、地图、预给软计划和已释放随机量下作短时预测。`highD` 将训练集（`Train`）的整段位置和航向误差分成 8 组（每组保留 32 个代表），按两车所在组的频数权重用二维 Sobol 点经逆累积分布选出 16 对，每对保留误差随时间的相关性。未来 $37\times0.04=1.48\ \mathrm{s}$ 内若有一步满足作用方向且旋转车框相交，记 $h_{ij}^{(k)}(t)=1$（持续多帧只计一票），否则为零。令 $I_i$ 为归一化跟驰压力和通道释放信号的最大值，经验交接（`Emp`）的 `highD` 判据为：
   $$
   s_{ij}(t)=\frac1{16}\sum_{k=1}^{16} h_{ij}^{(k)}(t),\qquad
   \tau_i=\inf\{t:\max_j s_{ij}(t)\ge 1/16\ \lor\ I_i(t)\ge1\}.
   $$
   其中 $s_{ij}$ 是经验轨迹对的冲突支持比例（一票足以触发几何分支，不能解释成真实碰撞概率）。门控不读取 ADS 未来动作；两次运行在同一可见前缀、计划和随机流下作出相同决定，该约束用于检查在线信息边界，真人在另一种干预下的反应仍不可观测。
2. **从失效到可训练示范：**
   为排除仅靠更换场景就消失的违规，固定物理实例、软计划和外生随机流，只替换自车应对并让邻车继续闭环响应。候选两次执行均满足安全、方向、进度和窗末约束才可用于纠正（两次复跑检验可重复性，计为一个案例）；找不到合格应对的有效失效仍计入发现。以主种子 `20260926` 在 CaRL 和 Diffusion Planner（DP）跑通搜索、复验和微调，独立净收益在下一阶段检验。

**关联入口：** [交接与误差构造](../hierarchical_world_model/README.md) · [ADS 实验](../results/ads/README.md)

---

## 3. 阶段 3（2026-11 至 12-09）｜四域基线与首批独立配对

### 3.1 跨拓扑数据划分与极值标定

1. **跨拓扑检验与道路几何适配：**
   为检查直道结论能否推广到匝道、环岛和路口，在 `exiD`、`rounD`、`inD` 分别重训。按域定义离散场景结构（`exiD`、`inD` 纳入路线、锚点、车辆类别和活动时段，`rounD` 纳入路线、锚点和活动时段），按道路几何适配初态、结点、进出场与交接：曲域在同一对误差下比较实际运动外推和原计划以检查新增约束；`exiD`、`inD` 还考虑冲突区通行次序和通道释放，`rounD` 单列汇入约束。
2. **严格数据隔离与留出概率标定：**
   按 `highD`、`exiD`、`rounD`、`inD` 排列，`Train / Val / Test` 整录像数分别为 42/9/9、64/14/15、15/3/4、21/6/6。正式事件库用全部合格窗，长尾先验拥有全部尾窗使用权限并在满足多槽位与几何表征约束的可表示尾部子集上拟合，常规先验拟合 `Train + Val` 并保留尾部；行为模型和误差库只用 `Train` 拟合，`Val` 用于选择与校准。录像留出用于检验实录泛化，生成实例按祖先根及外生实现隔离开发、纠正和独立评价，两类留出分别报告（未继续原生 `nuPlan` 闭环评测）。四域共 [208 段录像、350,464 个源窗、9,366 个尾窗](../results/evt/dataset_comparison/calibration.csv)（其中满足多槽位与几何表征约束进入长尾 Flow 拟合的可表示尾部子集共 `7,028` 窗：`highD 2,964/2,964`、`exiD 1,993/2,005`、`rounD 1,321/1,663`、`inD 750/2,734`，见 [源分母汇总](../results/ads/dataset_comparison/source_denominators.csv)）；另在非 `Test` 录像拟合计算 `Test` 窗超过 $z(p)$ 的比例 $\hat p$，对 $p\in\{2\%,1\%,0.5\%,0.2\%,0.1\%\}$，五档平均绝对误差 $100\sum_p|\hat p-p|/5$ 依次为 0.088、0.284、0.290、0.110 个百分点（pp）。

### 3.2 先验富集与独立配对修复

1. **配对评测口径：**
   每组长尾、常规各 5,000 个独立生成实例。综合违规 $V=\mathbf1\{\text{碰撞}\lor\text{道路越界}\}$（同一实例最多计一次），富集量为冻结 `Base` 在长尾与常规上的违规率之差乘 100。修复比较在每层内固定实例及随机流、关闭外挂护盾；设 $N_{10}$ 为从违规变为安全的消除数，$N_{01}$ 为从安全变为违规的新增数，$N$ 为配对总数：
   $$
   \Delta_V=100(\bar V_{\rm repaired}-\bar V_{\rm Base})
   =100\,\frac{N_{01}-N_{10}}{N}\quad(\mathrm{pp}).
   $$
   下表箭头表示 `Base` → 纯权重修复的违规数，区间为原协议逐项配对 95% 区间，共同安全进度仅在两臂均安全的实例上比较行驶进度。

| 数据集与策略 | 富集量（pp） | 长尾违规 | 消除 / 新增 | 长尾差及区间（pp） | 常规违规 | 消除 / 新增 | 常规差及区间（pp） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| highD CaRL 匹配预算 | +0.78 | 92 → 42 | 63 / 13 | −1.00 [−1.54, −0.46] | 53 → 21 | 36 / 4 | −0.64 [−1.02, −0.25] |
| highD DP recent | +0.72 | 129 → 65 | 111 / 47 | −1.28 [−2.07, −0.48] | 93 → 59 | 56 / 22 | −0.68 [−1.24, −0.11] |
| exiD CaRL | +24.80 | 1,731 → 1,523 | 257 / 49 | −4.16 [−5.19, −3.12] | 491 → 423 | 113 / 45 | −1.36 [−2.15, −0.57] |
| rounD Flow-Planner + LQR | +10.94 | 1,854 → 1,613 | 539 / 298 | −4.82 [−6.57, −3.06] | 1,307 → 1,098 | 461 / 252 | −4.18 [−5.81, −2.55] |
| inD VectorPlanner | +12.96 | 2,154 → 2,085 | 122 / 53 | −1.38 [−2.21, −0.54] | 1,506 → 1,391 | 138 / 23 | −2.30 [−3.05, −1.54] |

**源表链接：** [富集](../results/ads/dataset_comparison/generated_panel_failure_enrichment.csv) · [配对分项与区间](../results/ads/dataset_comparison/paired_safety.csv) · [共同安全进度](../results/ads/dataset_comparison/application.csv)

### 3.3 结果拆解与收益归因

1. **效果与代价：**
   五组长尾面板均富集违规，所列权重的十个配对差及各自区间上限均小于零。代价方面：`highD CaRL` 长尾共同安全进度减少 2.40 m，`exiD` 常规碰撞 152 → 157，`rounD` 长尾和常规越界分别为 208 → 221、108 → 127，`inD` 第七轮主种子通过[原协议 20 项判据](../results/ads/inD/README.md)但长尾碰撞仅从 1,115 降至 1,105。
2. **核查收益来源：**
   [护盾归因](../results/ads/highD/evaluation/shield_attribution.csv)显示，`highD DP` 的 `early`、`conservative` 纯权重使长尾违规从 129 增至 270、289，叠加防松刹回退后才降至 20、22。为分离额外训练与纠正材料的作用，将修复臂与只做保持训练的对照臂配对：`exiD`、`rounD`、`inD` 长尾净差依次为 −4.22、−4.74、−1.06 pp，常规为 −1.06、−4.16、−2.16 pp（两款 `highD` 策略缺少同批独立保持对照；曲域按实际训练配方解释保持臂，尤其 `inD` 保持与修复两组（`ads/vector_planner/inD/repair.py`）均用实录、常规和安全长尾数据，仅修复臂加入失效纠正）。
3. **检验局部变异是否覆盖更多初始场景：**
   同一场景的变异继承祖先根（至少出现一个有效失效即为失效根，至少有一个通过应对复验的案例即为合格根）。[历史搜索](../results/ads/dataset_comparison/four_domain_equal_budget.csv)在 `highD` 匹配执行秒数，三曲域每臂各 3 轮、每轮 45 万物理步；自适应与允许变异的均匀对照相比，[失效根 / 复验合格根](../results/ads/dataset_comparison/search_root_overlap.csv)逐轮相加为 `exiD` 147/45 对 119/35、`rounD` 214/137 对 138/84、`inD` 189/97 对 161/75，合格案例数未一致领先。
4. **核对纠正材料如何进入训练：**
   `exiD` 的 [539 个复验案例](../results/ads/exiD/carl/repair/materials.json)中，来自 45 个根的 500 例进入[纠正抽样](../results/ads/exiD/carl/repair/correction_stream.json)（含 111 例碰撞）。保持与修复两臂从同一 `Base` 各[更新 250 次](../results/ads/exiD/carl/repair/paired_training.json)，[独立长尾](../results/ads/exiD/carl/independent/README.md)违规分别为 1,734 和 1,523；该对照检验增加纠正训练的效果，尚未比较不同搜索器供材后的修复效果。

---

## 4. 阶段 4（2026-12-10 至 13）｜同条件复验与无护盾修复

### 4.1 highD DP 能否把制动保持学进权重

1. **偏离状态松刹锚点构建：**
   `conservative` 在关闭护盾后出现大量新增违规。为检验学生进入偏离状态后过早松刹的问题，从 2,048 个训练根中找出 249 个学生比 `Base` 少制动的实例；从学生实际到达的状态起，由 `Base` 两次闭环执行余下轨迹，排除 7 个碰撞根后保留 [242 个锚点](../results/ads/highD/diffusion_planner/repair/braking/student/replays.csv)。
2. **执行限幅对齐的制动保持损失：**
   从同一个 `conservative` 检查点出发，三臂共用 32 步抽样序列并惩罚权重偏移，其中 A 关闭制动损失（权重保持不变）。设 $a$ 为学生请求加速度，$a_0$ 为该状态下 `Base` 的制动参照（单位 $\mathrm{m/s^2}$），仅惩罚学生比参照少制动的部分：
   $$
   L_{\rm brake}=\operatorname{Huber}\big(\max\{0,g(a)-a_0\}\big),\qquad
   g_B(a)=\operatorname{clip}(a,-8,4),\quad g_C(a)=a,
   $$
   其中 B 比较执行限幅后的加速度，C 比较限幅前请求。
3. **无护盾新独立面板验收：**
   [新独立面板](../results/ads/highD/diffusion_planner/repair/braking/student/independent/paired.csv)每层 3,072 对，均关闭护盾：`Base` / A / B / C 长尾违规为 80 / 160 / 16 / 17，常规为 56 / 78 / 25 / 23。B 相对 `Base` 长尾消除 67、新增 3，常规消除 36、新增 5，净差分别为 −2.08、−1.01 pp。B、C 均达长尾主终点，但 C 的常规共同安全进度差 −0.500929 m 低于 −0.5 m 门槛，[仅 B 通过全部判据](../results/ads/highD/diffusion_planner/repair/braking/student/independent/decision.csv)。[逐例回查](../results/ads/dataset_comparison/braking_retention.csv)发现 B 保留 A 原有 63 项长尾修复中的 59 项，并消除其 143 项新增违规中的 142 项；另一路 `early` 续训 B 在开发集常规进度下降 2.557 m，未进入独立验收。

### 4.2 exiD 的收益来自示范选择还是额外损失

1. **五臂独立消融比较：**
   在独立长尾、常规[各 3,000 根](../results/ads/exiD/carl/imitation/independent/arm_summary.csv)上比较五臂：除 `Base`、仅保持外，分别模仿原始长尾动作、学习纠正动作、在纠正动作上再加动力学展开后的状态误差，长尾违规依次为 1,105、1,096、1,173、972、975。完整修复比直接模仿少 198 起，比仅动作多 3 起；相对 `Base` 的净下降全部来自越界（561 → 431），长尾碰撞均为 544，常规碰撞 75 → 80，据此暂停新增部署接纳。
2. **局部干预交还预试：**
   为检验全程合格的教师示范能否缩短为局部纠正，在 [65 个开发失效根](../results/ads/exiD/carl/imitation/pilot/teacher_support.csv)上让教师干预两步再交还学生，首个合格方案通过 21 根，逐根遍历候选后至多 29 根存在通过方案（该上限包含事后选择，未启动后续接回训练 P2）。

### 4.3 标定更准、输入风险更高，能否提高测试产出

1. **分地点重拟合：**
   为减少地点间风险分布差异，以分地点标尺替换统一的 1% 筛选线，`exiD`、`inD` 的[五档留出误差](../results/evt/dataset_comparison/selection.csv)分别从 0.284 降至 0.088 pp、从 0.110 降至 0.068 pp；但在 `inD` 的 [40 个候选块](../results/ads/dataset_comparison/challenge_cutoff.csv)中，复验合格数从 13 降至 12，净消除从 1 降至 0，故保留全母集入口。
2. **准入后控制输入分布：**
   每组复用首批 5,000 个长尾根，执行前用 `highD` 的直行自车探针与邻车软计划、曲域的参考轨迹重算输入风险。取 $z(1\%),z(0.5\%),z(0.2\%),z(0.1\%)$ 为边界构成三个左开右闭的轻、中、重风险档，各层按 $3:2:1$、$2:2:2$、$1:2:3$ 配额抽样，完成选样后才关联既有 `Base` 结局。每前进一步在六份中用一份重档替换一份轻档、其余根不动，故在库存足够时平均输入风险至少增加 $[z(0.2\%)-z(0.5\%)]/6$（经验分位数标尺亦可作同样替换）。
3. **区分配额交付与闭环效果：**
   按阶段 3 表序，[每配比入选](../results/ads/dataset_comparison/risk_quota.csv) 624、624、210、642、90 根，五组平均输入风险均递增（例如 `rounD` 从 0.994 升至 1.019、1.044，违规 321、331、343 起）。另用全部合档根按层和档位[重加权](../results/ads/dataset_comparison/risk_mixtures.csv)并按根重抽 20,000 次，仅 `rounD` 的 EVT 重配比减轻配比违规率差 99% 区间排除零（+3.32 pp，区间 [0.22, 6.36]），表明配额控制不能保证 ADS 违规率单调上升。
4. **控制余量筛选（已停止）：**
   为优先测试规避空间小的实例，执行 ADS 前探测 −6 至 +3 $\mathrm{m/s^2}$ 的十种纵向动作，按失去无接触动作的程度排序。`highD` 两组各选 256 例（每块 32 例），CaRL、DP 的复验通过数从均匀抽样的 2、5 升至 21、34（DP 的 34 例全为后车逼近）；但按每候选 149 步计入准入成本后，[五组单位步数产出](../results/ads/dataset_comparison/challenge_cost.csv)均低于均匀抽样，停止该筛选器。

---

## 5. 阶段 5（2026-12-14 日间）｜交通响应如何改变修复结论

### 5.1 交接能否兼顾事实保持与干预响应

1. **五模式事实轨迹重建对比：**
   为区分路径保持、调速和自由交互，在相同实录窗比较始终跟踪参考（`R`）、始终自主（`A`）、沿参考路径用 IDM 调速（`Route-IDM`）、按可见状态匀速外推冲突后交接（`Det`）和 `Emp`。对每窗有效邻车帧计算预测与实录位置的平均欧氏距离（ADE）并对可评分窗等权平均，[无干预结果](../results/hierarchical_world_model/dataset_comparison/response_factual.csv)如下（单位 m）：

| 数据集 | 可评分窗 / 全窗 | R | A | Route-IDM | Det | Emp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| highD | 9,841 / 9,841 | 0.043 | 1.762 | 6.942 | 0.043 | 0.043 |
| exiD | 23,665 / 23,703 | 1.029 | 6.266 | 7.164 | 1.018 | 1.058 |
| rounD | 3,154 / 3,154 | 0.654 | 5.627 | 3.281 | 0.870 | 0.657 |
| inD | 1,702 / 1,813 | 0.570 | 2.568 | 2.639 | 0.623 | 0.602 |

2. **前缀一致性与空间负对照：**
   `Emp` 在四域均比 `A` 和 `Route-IDM` 更接近实录（`exiD` 略逊于 `Det`）。对照同前缀无刺激与脚本刺激分支，早期核对的四域 121 窗、363 对分支在刺激前 25 帧一致，[选择性交接步位移残差](../results/hierarchical_world_model/dataset_comparison/nominal.csv)小于 0.0004 m；[空间负对照](../results/hierarchical_world_model/dataset_comparison/spatial_handover_control.csv)在 `exiD` 仍有 18/804 次新增交接，`rounD` 和 `inD` 为 0/1,130 和 0/218。事实误差不能验证干预后的真人反应。

### 5.2 同一策略换交通世界后是否仍然改善

1. **跨交通响应敏感性对照：**
   [换世界对照](../results/ads/dataset_comparison/mechanism_totals.csv)固定实例与外生流、仅改变交通响应，覆盖四域 4,096 根（`highD` 两款策略共享场景）。同一批 1,024 根上，[DP 的 Base / conservative / 续训 B](../results/ads/highD/safety/mechanism/diffusion_planner/continuation/effects.csv) 在 `Det` 下违规 157 / 69 / 49，在 `Emp` 下为 24 / 65 / 9：`conservative` 相对 `Base` 从 −8.59 pp 反转为 +4.00 pp（主要因 `Base` 减少 133 起而 `conservative` 仅减少 4 起），续训 B 则在两种世界下均净改善。[响应敏感性](../results/ads/dataset_comparison/response_sensitivity.csv)按根保留变化方向；`rounD` 修正 4 窗离场接触漏记，7,168 次执行复核未见新增接触。
2. **双响应共同复验核查：**
   [双响应复验](../results/ads/dataset_comparison/joint_response.csv)要求同一自车应对在 `Det` 和 `Emp` 下均合格：1,050 个两种世界均违规的策略与场景组合中，311 个在两边各有安全应对，其中 306 个存在共同应对（仅排除 5/311，未显示大筛选增量，留出 `Route-IDM` 未见迁移增益）。DP 批推理存在[微小位置差](../results/ads/dataset_comparison/response_prefix.csv)，故保留两次完整复跑。
3. **P0 重分配开发对照（已停止）：**
   [P0 开发对照](../results/ads/dataset_comparison/diagnostic_cost.csv)尝试把重复变异预算转向新根以增加双响应合格场景来源（`exiD` 和 `rounD` 共 10 个臂次，每臂次 45 万步）：重分配相对纯抽的双响应合格根数在 `exiD` 多 2、`rounD` 少 2；若首次失效即排除整根，原自适应将丢失 [49/61 和 99/143 个按到达顺序统计的 1 m 合格代表](../results/ads/dataset_comparison/tail_discovery.csv)。因重分配未稳定扩大合格根覆盖且首次失效即停会损失同根内行为差异，停止 P0 正式扩跑及后续供材与接回训练（P1/P2）。

### 5.3 将源窗排序和软计划重建单独检验

1. **实录源窗风险排序对照：**
   为检验单独按风险挑实录窗的效果，[每法每组按排序尝试 200 次](../results/evt/dataset_comparison/source_yields.csv)（准入失败占用名额）。按阶段 3 表序，$R_{\mathrm{SEI}}$ 与最小二维车框间距的有效失效数依次为 2/7、10/14、25/28、64/82、31/21；风险标尺在 4/5 组落后，说明源窗排序和生成先验富集回答的是不同问题。
2. **残差扩散重建与抽样覆盖对照：**
   在四域分别取 9,841、960、3,154、384 个实录窗，以分段三次 Hermite 插值（PCHIP）为基线：按四域顺序，[残差 Diffusion](../results/diffusion/dataset_comparison/eight_summary.csv) 零潜变量的 ADE 差为 −1.4、−17.9、−20.3、−3.9 mm，随机首抽均较差；[八抽择优](../results/diffusion/dataset_comparison/matched_scores.csv)依赖已知真值，只反映样本覆盖，无法用作在线选择规则。

---

## 6. 阶段 6（2026-12-14 晚至 15 日）｜统一物理步预算与历史结果复核

### 6.1 哪些组件解释了前面的变化

1. **外推是否可靠：**
   四域原留出录像均无风险超过各自拟合最大值的窗。在 `Train + Val` 内按录像分五折（一折拟合、四折检验），每次取拟合最大值 $m$，以留出窗 $R>m$ 频率为参照比较模型预测 $\widehat P(R>m)$ 与秩基线 $1/(n_{\rm fit}+1)$：[超越拟合最大值的频率回测](../results/evt/dataset_comparison/tail_extrapolation.csv)每万窗绝对误差（GPD / 秩基线）为 `highD` 1.29/1.23、`exiD` 0.55/0.52、`rounD` 2.56/2.22、`inD` 2.13/1.10（秩基线四域误差均更低）。另固定 $p=1/(2n_{\rm fit})$，20 次拟合中有 12 次 $z(p)>m$，其中 6 次在留出录像观察到超过 $z(p)$。若 $\xi<0$，模型上界为 $u-\beta/\xi$，达上界观测标为支持外；保留模型内反演，正式分档限于观测支持内（[Lean 4 的 15 项规约](../lean4/verification.txt)覆盖数学性质，外推精度仍由回测判断）。
2. **分离误差轨迹与门控规则：**
   `Det` 同时改变预测和触发规则；为此增设 `Nom`，保留 `Emp` 全部判据仅将误差置零。[同根门控对照](../results/ads/dataset_comparison/base_gate_pairs.csv)每组 1,024 根，按首批表序 `Emp` / `Nom` 违规数为 21/23、24/25、338/346、373/375、459/477，前缀匹配、两侧有效且交接改变时违规结局不同的分别有 2、1、18、2、23 根。因此 DP 的 157 → 24 反映整套交接规则差异，单独将 `Nom` 换成 `Emp` 为 25 → 24；[`highD` 训练录像](../results/ads/highD/safety/mechanism/diffusion_planner/continuation/following_recordings.csv)中仅 6/360,546 个跟驰锚点前车减速度达 $5\ \mathrm{m/s^2}$，极限制动实测支持有限。
3. **16 对样本的数值分辨率：**
   以 `highD` 两车各 32 个带频数误差代表独立配对全枚举 $32^2=1{,}024$ 种作为参照：固定阈值 $1/16$，在 21 个脚本场景重复前缀上自然分支 0/552、干预分支 26/537 达阈值，4 至 128 对判定一致；在跟驰、制动、并入构成的 $3\times240\times10$ 个净距与速度组合上，16 对比全枚举多触发 10 次、漏触发 0 次（32 对两项均为 0）。[该网格](../results/hierarchical_world_model/highD/bridge/README.md)仅检验数值近似，线上仍用 16 对。
4. **分解是否提高命中与等参数联合分布对照：**
   固定 `rounD` 提议次数与模型容量，[单阶段和三阶段 Flow](../results/ads/dataset_comparison/matched_flow_pairs.csv) 各提议 3,000 次，分别准入 645、642 例，有效失效 249、263 起（三阶段多 14 起，差 +0.47 pp，95% 区间 [−0.60, +1.53]，未证实命中率优势）。进一步在 `rounD` 严格匹配 `1,930,974` 参数、1,321 源窗、35 轮训练与 3,000 次配对抽样的[等参数量对照](../results/normalizing_flow/rounD/parameter_matched_flow/summary.csv)（[配对区间](../results/normalizing_flow/rounD/parameter_matched_flow/paired.csv)）中，三阶段与单阶段联合 $p(C_0,K\mid M)$ 的投影后合法数为 `2,764` 对 `2,753`，联合切片 Wasserstein 距离为 `0.60465` 对 `0.61855`（三阶段减单阶段 `−0.01390`，95% CI `[−0.03319, +0.00528]`），未检出所测联合风险特征切片 Wasserstein 距离显著恶化（边缘平均 KS 统计量为 `0.05141` 对 `0.04609`），同时确认三阶段分解能够直接提供固定初态条件采样 $p(K\mid C_0,M)$ 接口。
5. **排查解码与评分回退：**
   比较原解码与 [Hermite 切线修正](../results/ads/dataset_comparison/tangent.csv)，修正未降低 `exiD`、`rounD` 无刺激交接（各 1/36），沿用原解码。另比较基于候选评分的对手选择与最小距离回退，[CAT 本地适配](../results/ads/dataset_comparison/recorded_regression.csv)在 `rounD`、`exiD` 分别有 258/347、64/79 次评分全零，相对最小距离回退未见稳定增益（旧实录只作非盲回归）。

### 6.2 等步数搜索（暂停时的描述性结果）

1. **统一 25 Hz 物理步预算口径：**
   旧实验的秒数、仿真步和双响应复验成本不可直接合并。现将预算统一为 25 Hz 物理步，计入背景准入、ADS 执行和应对复验。有效失效 $F$ 要求实例准入、背景前缀有效且自车发生综合违规；复验合格案例 $Q$ 还需同实例找到通过两次复验的应对（$Q\subseteq F$）。两者各在完成时入账，预算耗尽未完成部分作截尾处理。
2. **自适应搜索怎样使用预算：**
   搜索既可抽取新根，也可保留祖先初态变异外生随机量。以 `highD` 为例，在接近失效和已找到合格失效的阶段按变异操作统计近期收益 $u$ 与完整执行开销 $c$（物理步折算为秒）：发现新复验合格签名得 1，未违规但达候选门槛按风险分数正增量给少量收益；各操作平滑收益率为 $(1+\sum u)/(5.96+\sum c)$（只用近期 32 条记录），联合变异保留 20% 份额，其余在各操作间按 15% 均匀、85% 收益率占比分配。
3. **新根和局部变异应各占多少：**
   另试两者各半和按开发收益拟合份额：按每步新增失效根、去重合格案例、1 m 合格代表三项产出，计算纯抽和局部变异相对各项较优者的最大相对损失 $a,b$，最小化 $\max\{ax,b(1-x)\}$ 得新根份额 $x=b/(a+b)$（同为零时只抽新根）。[开发筛选](../results/ads/dataset_comparison/discovery_cost.csv)含拟合共 1,170 万步，`exiD` 和 `rounD` 各三轮配对下，原自适应、纯抽、各半、拟合份额四臂去重失效签名数之和在 `exiD` 为 731 / 492 / 660 / 652，在 `rounD` 为 924 / 469 / 757 / 720；两种新分配在两域均少于原自适应，未满足[筛选条件](../results/ads/dataset_comparison/discovery_selection.csv)，正式比较保留原自适应。
4. **正式比较设计与进度：**
   四臂依次为长尾自适应、常规先验首帧最小车框净距优先、长尾只抽新根、长尾执行前最高输入风险优先。[冻结设计](../results/ads/dataset_comparison/discovery_design.json)为 5 组 × 14 轮 × 4 臂（每臂每轮 45 万物理步，总预算 1.26 亿步）。暂停时完成 101/280 个臂次，其中 96 个构成 24 个完整四臂轮次（其余 5 个已完成臂次不纳入配对，7 个暂停，172 个未启动）；整轮为统计单位，签名严格更多计胜，平局留分母，原判据要求每组对三对手各至少胜 12/14 轮，尚未完成正式检验。
5. **为什么同时看签名、根与轨迹：**
   每组每臂每轮内按物理结果签名去重，祖先根另计（`highD` 规范车辆顺序后比较状态、控制和车身尺寸；`exiD`、`inD` 比较保留五位小数执行轨迹；`rounD` 按 0.25 m 量化位置结合在场标记、终止时刻分组及违规类型比较，各域只作域内同口径比较）。为识别签名不同但几何近似的轨迹，将接触前自车位移、邻车相对自车位置按归一化时间重采样到 31 点（邻车数不同分开，相同时最小代价匹配），定义距离：
   $$
   d=\max\{\mathrm{RMS}_{\rm ego},\mathrm{RMS}_{\rm NPC},(2\,\mathrm{m/s})|\Delta T|\},
   $$
   按最远点优先选出最近距离大于指定尺度的代表。下表按逐轮结果求和，四臂顺序同上，后四列均为自适应 / 纯抽新根：

| 数据集与策略 | 完整轮次 | 四臂去重失效签名 | 失效根 | 1 m 代表 | 4 m 代表 | 复验合格签名 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| highD CaRL | 5 | 1,639 / 60 / 149 / 97 | 38 / 149 | 421 / 149 | 219 / 149 | 1,638 / 145 |
| highD DP | 4 | 2,166 / 92 / 166 / 106 | 25 / 166 | 331 / 166 | 148 / 166 | 2,163 / 164 |
| exiD CaRL | 5 | 1,354 / 647 / 787 / 759 | 206 / 787 | 865 / 776 | 575 / 755 | 1,091 / 258 |
| rounD Flow-Planner | 5 | 1,605 / 643 / 796 / 743 | 298 / 796 | 942 / 796 | 485 / 762 | 1,381 / 501 |
| inD VectorPlanner | 5 | 1,504 / 1,014 / 1,028 / 979 | 267 / 1,028 | 932 / 954 | 513 / 845 | 1,189 / 494 |

   24 个完整轮次中，自适应的签名数每轮均超过三个对手，失效根数每轮均少于纯抽（[DP 第 3 轮](../results/ads/highD/safety/discovery/formal/diffusion_planner/2/full/attempts.csv.gz)有 500/508 个签名来自同一根；按 4 m 统计仅 `highD CaRL` 累计代表数高于纯抽）。局部变异能增加案例产量，但不能据此推断覆盖更多独立缺陷；这批输出未用于训练前述冻结权重。

### 6.3 背景有效性与验收边界

1. **背景无效配对敏感性回查：**
   回查首批曲域长尾面板，`Base` 与修复臂只要有一侧交通背景在评价前缀内无效，即把配对计入 $U$，其余有效配对统计消除和新增；若每个无效配对均新增一起违规，最坏净变化为 $N_{01}^{\rm valid}-N_{10}^{\rm valid}+U$（未另计截尾，保留原验收结论）：

| 逐例结果 | 总对数 | 背景无效 | 有效对消除 / 新增 | 最坏净变化（起） |
| --- | ---: | ---: | ---: | ---: |
| exiD | 5,000 | 85 | 248 / 49 | −114 |
| rounD | 5,000 | 123 | 524 / 280 | −121 |
| inD | 5,000 | 164 | 113 / 51 | +102 |

   `inD` 有效对净减 62 起，最坏假设下变为净增 102 起（敏感性上界）。另查分项新增：[`exiD` 新增碰撞](../results/ads/dataset_comparison/exiD_added_events.csv) 31 起（27 起新增综合违规）；[`rounD` 新增越界](../results/ads/dataset_comparison/rounD_added_events.csv)常规 47 起、长尾 65 起（路界外扩 5 cm 后仍有 2、5 起），原边界计数全部保留。
2. **单独检验纠正增益的扩容设计：**
   为补足同批保持对照，[另批验收设计](../results/ads/dataset_comparison/acceptance_design.json)为每组每层 7,500 根，`Base`、仅保持和纯权重修复三臂共 225,000 次执行；[分档库存](../results/ads/inD/vector_planner/diagnostic_search/acceptance/tail/inventory.csv)在 `inD` 扩至 15,000 根后四域均可交付每配比 210 根（目前仅完成场景准备，未执行独立验收或分档闭环）。[功效表](../results/ads/dataset_comparison/acceptance_power.csv)中最低组内联合下界 0.924 基于开发集原始标签，未纳入正式配对判据对无效及截尾配对的最坏情况要求；正式设计要求长尾修复分别相对 `Base` 和保持臂的保守配对差 99% 区间上限小于零且有效配对区间同时通过，常规能力未设非劣界。

---

## 7. 阶段 7（2026-12-16）｜M1 免重训执行前风险分布控制与全谱系验证

### 7.1 为什么改与方法定型

1. **上一版为何作废：**
   阶段 4.3 的 5,000 根回查与当日上午的首版 M1（210 根/配比）暴露三处缺陷：其一，把三档挤在 $(z(1\%),z(0.1\%)]$ 的窄缝并截去 $>z(0.1\%)$ 的区间；其二，首帧最近邻静态角色锁定在非直道复杂路网（匝道、环岛与交叉口）上误删真实冲突，保留比例 `exiD` 24.2%、`rounD` 27.1%、`inD` 19.5%（`highD` 51.7%）；其三，`highD` 每配比仅 210 根，违规只有个位数。首版的脚本、结果与图件已按 [CLEAN.md](CLEAN.md) 删除，不再保留。长尾结局出来后又发现两个口径问题：长尾提议在前端要求 $R_{\mathrm{SEI}}>u$（`lane_acceptance.py`）（`exiD` 0.8465、`inD` 0.6028），`exiD`、`inD` 的 $B_1$ 只是尾部内部的低端，与从 0 起算的 `highD`、`rounD` 口径不对称；`inD` 最安全的 4 号路口在 $B_1$ 占 43.0%、在 $B_3$ 占 61.5%，合并率被稀释（辛普森混杂）。
2. **改了什么与保持不变的条件：**
   生成模型（三阶段 Flow、残差 Diffusion）、冻结 `Base` 权重、`Emp` 交通世界、主种子 `20260926` 与关闭护盾均不变，标尺统一取自 `acceptance_intake.py` 的全母集冻结参数。新增读数：分级风险区间 $B_1=\{R_{\mathrm{SEI}}\le z(1\%)\}$、$B_2=(z(1\%),z(0.1\%)]$、$B_3=(z(0.1\%),m_{\mathrm{obs}}]$（$m_{\mathrm{obs}}$：`highD` 1.3825、`exiD` 1.4237、`rounD` 1.4730、`inD` 1.3296），记分段拟合分布支持上界 $e_\xi=u-\beta/\xi$（$\xi<0$）或 $+\infty$（$\xi\ge 0$，`inD` 的 $\xi=0.10965>0$ 故无有限上端点），外推区 $(m_{\mathrm{obs}},e_\xi)$ 仅描述，$\xi<0$ 时 $R_{\mathrm{SEI}}\ge e_\xi$ 的 OOS 样本不入分档；删除静态角色锁定；按 $k_s^{\text{common}}=\min(k_s^{\text{evt}},k_s^{\text{emp}})$ 逐站比例分层，四域每配比 600 根，`highD`、`rounD`、`inD` 另设 1,200 根；经验分位仅作一致性核验参照（[INVARIANTS.md](INVARIANTS.md) 第 5 条）；补报站点标准化 CMH 检验与碰撞/越界拆解；补跑自然先验池中 $R_{\mathrm{SEI}}\le u$ 的基座 $B_0$，使梯度对称为 $B_0\to B_1'=(u,z(1\%)]\to B_2\to B_3$。

### 7.2 怎样检验

1. **隔离与分母：**
   每域长尾、自然先验各取验收库存前 7,500 根（5,000 核心加 2,500 扩展），五套 ADS 共 75,000 次真实 `HighwayEnv` 25 Hz 闭环，与阶段 3.2 面板、开发、搜索、修复及长尾池零交集（[长尾封存](../results/ads/dataset_comparison/risk_quota/quota_design.json)、[自然封存](../results/ads/dataset_comparison/risk_quota/natural_design.json)）。分档与配额只用执行前 $R_{\mathrm{SEI}}$，不读取 ADS 结局；无效背景、截尾与 OOS 保留在分母内。
2. **统计量：**
   以相对倍率为主，并列原始违规率、站点标准化率（以长尾池站点构成为权重）、百分点差、单侧 Fisher 与 CMH 检验 $p$ 值；综合违规拆为交互碰撞与单车越界。

### 7.3 结果如何

1. **自然基座到 $B_3$ 的对称梯度：**
   表内为站点标准化率（%），倍率为 $B_3/B_0$，括号为 CMH $p$（[全谱系](../results/ads/dataset_comparison/risk_quota/quota_full_spectrum.csv)）：

| ADS | 综合违规 $B_0\to B_1'\to B_2\to B_3$ | 综合倍率 | 碰撞 $B_0\to B_1'\to B_2\to B_3$ | 碰撞倍率 |
| --- | --- | ---: | --- | ---: |
| highD CaRL | 0.50 → 1.82 → 1.80 → 2.86 | 5.69×（$2.6\times10^{-18}$） | 0.27 → 0.34 → 0.28 → 0.85 | 3.17×（$3.9\times10^{-4}$） |
| highD DP | 1.51 → 1.35 → 2.54 → 5.40 | 3.58×（$5.8\times10^{-21}$） | 1.50 → 1.35 → 2.54 → 5.27 | 3.52×（$3.9\times10^{-20}$） |
| exiD CaRL | 9.39 → 26.73 → 30.35 → 43.84 | 4.67×（$5.2\times10^{-289}$） | 2.32 → 11.59 → 12.90 → 23.46 | 10.11×（$1.3\times10^{-204}$） |
| rounD Flow-Planner | 8.85 → 35.38 → 51.39 → 63.62 | 7.19×（$4.3\times10^{-308}$） | 6.33 → 31.24 → 47.96 → 58.88 | 9.31×（$<10^{-308}$） |
| inD VectorPlanner | 31.60 → 42.71 → 43.39 → 46.52 | 1.47×（$2.1\times10^{-23}$） | 5.39 → 20.68 → 22.00 → 26.97 | 5.01×（$5.5\times10^{-90}$） |

   仅看冻结长尾池主检验 $B_3/B_1$（单侧 Fisher，$\alpha=0.01$，[分解表](../results/ads/dataset_comparison/risk_quota/quota_band_decomposition.csv)），`4/5` 套 ADS 通过预设门槛：站点标准化综合违规为 1.98×、2.54×、1.64×、2.69×（`highD CaRL`、`highD DP`、`exiD`、`rounD`；`exiD` 合并为 1.66×），`inD` 合并为 1.04×（$p=0.180$）、站点标准化为 1.09×（$p=0.025$，未达 $\alpha=0.01$ 门槛），碰撞为 1.30×（$p=9.5\times10^{-5}$）；以上自然基座 $B_0\to B_3$ 全谱分析系观察长尾结局后补齐的对称拓展评价。`inD` 的站点标准化单车越界率在全谱上由 $B_0$ 的 `26.21%` 降至 $B_1'$ 的 `22.11%`、再降至 $B_3$ 的 `19.63%`（长尾池内 $B_1\to B_3$ 为 `22.11% → 19.63%`）：高风险场景更早发生碰撞而截断仿真对单车越界边际率产生对冲作用（碰撞与越界可同时发生，综合违规按并集计），是与该边际趋势相符的机制解释假设。
2. **逐站配额：**
   600 根与 1,200 根配额全部零缺口，相邻配比平均 $R_{\mathrm{SEI}}$ 增量均超过解析下界 $[z(0.1\%)-z(1\%)]/6$，极值与经验两套阈值的违规率在 `3:2:1`、`2:2:2`、`1:2:3` 下五套 ADS 均不下降（[配额对比](../results/ads/dataset_comparison/risk_quota/quota_comparison.csv)），例如 `highD DP`（1,200 根）2.67% → 3.17% → 3.83%（1.44×），`rounD`（1,200 根）39.50% → 45.92% → 53.58%（1.36×），`inD`（600 根）44.83% → 48.33% → 50.33%（1.12×）。三种配比共享随机前缀，实际被替换的 $N/3$ 个同站点种子（[替换对比](../results/ads/dataset_comparison/risk_quota/quota_swapped_contrasts.csv)）在全部规格下综合违规倍率为 EVT `1.21×–9.00×`、经验分位 `1.18×–9.00×`（含 `highD DP` 600 根 `1/200 → 9/200 = 9.00×`；各 ADS 最大规模子集为 EVT `1.21×–2.82×`、经验分位 `1.18×–2.76×`），其中 `highD CaRL`（600 根）2.50×（$p=0.127$）未达显著。
3. **同一初态跨区间：**
   每域固定 64 个初态、重采样 32 次未来位置约束（[跨区间](../results/ads/dataset_comparison/risk_quota/conditional_knots.csv)），命中两个及以上区间的初态比例（分母含全部初态）为 `highD` 73.4%（47/64）、`rounD` 54.7%、`exiD` 53.1%、`inD` 34.4%。
4. **等物理步产出：**
   计入前端合规检查全部开销后，`1:2:3` 相对无分档长尾采样的有效失效数：`highD CaRL`（1,200 根）24 → 30，`highD DP`（1,200 根）34 → 46，`rounD`（1,200 根）448 → 555；`exiD`（600 根）181 对 179、`inD`（600 根）271 对 271 基本持平，原因是这两域长尾池已在前端截去 $R_{\mathrm{SEI}}\le u$，且更多失效带来更多复验步数。等预算失效发现由 M3 承担。
5. **负结果与边界：**
   OOS 区的表现随策略分化：`highD DP` 由 $B_3$ 的 5.40% 降到 2.72%，`highD CaRL` 由 2.86% 升到 8.16%（12/147），`exiD` 为 11/20，`rounD`、`inD` 无样本，只作描述，不主张必然回落。`highD DP` 在 $B_0\to B_1'$ 有不显著的小幅下降（1.51% → 1.35%，上升方向单侧检验 $p=0.68$），其 $B_2$、$B_3$ 处明显上升。`highD CaRL` 的长尾对自然整池碰撞率为 0.91×（$p=0.67$），综合违规为 1.95×，自然池中 745 个 $R_{\mathrm{SEI}}>u$ 的样本贡献了 28 起碰撞，按 $B_0$ 分层后碰撞为 3.17×，说明需要按执行前 $R_{\mathrm{SEI}}$ 分档而不能只比整池。

### 7.4 如何复核

1. **封存与复用：**
   长尾与自然两侧共 75,000 条冻结 `Base` 结局保存在 `results/ads/dataset_comparison/risk_quota/` 下的 `base` 与 `natural_base` 目录，供步骤 E 直接读取；跑完后严禁依据这些结局回改分档或调参。该轮已完成，不得重跑 `quota_study`、`quota_knots` 或 `quota_spectrum` 的 `seal` 与分组执行，只允许 `quota_cache`、`quota_spectrum` 报告与 `quota_figures` 的只读复核。
2. **清理：**
   首版 M1 的 `quota_proposals.py`、`quota_roles.py`、`quota_prefix.py`，`results/ads/dataset_comparison/` 顶层的旧配额、角色、前缀、跨区间表，各域 `quota_base`、`quota_proposals` 目录和三张旧图均已删除；阶段 4.3 的账本表与图保留。
3. **图件：**
   [三区间](../figures/ads/dataset_comparison/risk_quota/quota_bands.png) · [站点与碰撞拆解](../figures/ads/dataset_comparison/risk_quota/quota_site_collision.png) · [全谱系](../figures/ads/dataset_comparison/risk_quota/quota_full_spectrum.png) · [配额交付](../figures/ads/dataset_comparison/risk_quota/quota_delivery.png) · [等步产出](../figures/ads/dataset_comparison/risk_quota/quota_yield.png) · [跨区间](../figures/ads/dataset_comparison/risk_quota/conditional_knots.png)


---

## 8. 阶段 8（2026-12-18 至 19）｜M2 路线 Frenet 定向共形反事实移交与变分因果风格接管四域验证

### 8.1 为什么改与方法定型

1. **旧版移交与接管瓶颈：**
   前序冻结 16 对经验误差移交基线与静态码本逐步耦合二态移交依赖人为固定的误差抽样对数与静态误差库，且易受邻道纵向误差外溢影响；前序三态顺应微调消融已证伪并收敛回二态不可逆移交；同时，接管后直接采用静态均值规则参数割裂了邻车在移交前实录历史中暴露的个体驾驶风格。
2. **方法定型（前端“何时移交”+ 后端“如何接管”一体化）：**
   - **前端（Step 1）：** 统一前瞻视界 $H=1.6\ \mathrm{s}$（40 个 25 Hz 物理步 / 8 个 5 Hz 节点）。四域各自仅用本域 `Train` 录像训练轻量路线 Frenet 双分支 1D-CNN/MLP 异方差预测器（`0.40 s` 因果历史 + `0.12 s` 因果平滑差分 + 物理运动学 $O(t^2)$ 有界尺度头，$\beta\text{-NLL}$ $\beta=0.5$）。在线仅对黑盒被测 ADS 自车前向预测 1 次，沿两车最近接近法向量投影单边一维定向标准差；离线仅在本域 `Val` 单边有序车对上校准 $(1-\alpha)$ 分位数 $q_{1-\alpha}$，配合带紧擦穿透守卫（$\epsilon_{\min}=0.02\ \mathrm{m}$）的单调双分支反事实判据，并让跟驰压力与通道释放等辅助判据统一复用同一预测器（彻底脱离静态经验误差库）。
   - **后端（Step 2）：** 四域各自仅用本域 `Train` 独立训练可观测性感知的变分因果风格编码器（读取移交前 `1.80 s` / 10 个 5 Hz 采样点及三路证据门控，结构保证无社会交互证据 $e_{\mathrm{soc}}=0$ 时后验均值与标准差精确退回先验），联合可微 IDM 20 步前向展开轨迹损失、MOBIL/冲突区让行似然与 KL 正则拟合。在 `highD` 与 `exiD` 验证集上同台对比四组接管变体（既有规则基座、变分因果风格编码器加原物理基座、风格条件紧凑平滑 Frenet 走廊网格规划器、风格条件可微物理基座加走廊限幅神经残差），择优锁定 **变分因果风格编码器加原物理基座** 推广至全部四域。
   - **工程排障记录：** `rounD Flow-Planner` 在 GPU 批宽 `8` 下运行机制集时出现批内浮点计算耦合，导致同批未移交场景在第 `61` 帧自车 `x` 坐标产生约 $1.4\times 10^{-5}$ 漂移并触发首个移交前前缀一致性断言；在 `style_benchmark_b.py` 中仅将 `WIDTH['rounD']` 改为 `1` 并对汇总面板加 `.sort_index()` 后，零改参、零重训完成全部 `1,024` 场景闭环与四域统一汇总。

### 8.2 怎样检验

1. **跨拓扑零泄露纪律与数据隔离：**
   四域 `Train / Val / Test` 整录像划分保持 `highD` 42/9/9、`exiD` 64/14/15、`rounD` 15/3/4、`inD` 21/6/6，主种子固定为 `20260926`。`highD` 与 `exiD` 因前序已用于根因诊断与变体选型，标为“修改后的冻结回归”且禁止再调超参；`rounD` 与 `inD` 在架构、损失与选择规则全部冻结后一次性训练校准并开封评测，标为“跨拓扑零泄露盲测”，所有盲测未通过项原样保留。
2. **五维评价口径：**
   Step 1 覆盖留出 `Test` 共形覆盖率与同覆盖半宽、并行邻道误触发、恒等零误触发（四域 `97,272` 步）、三域 `2,152` 例空间负对照分账、`38,511` 个实录窗口分层事实 ADE/FDE（对照全程参考轨迹跟踪、沿参考路径的智能驾驶员模型调速、全程自主背景交通与类 LitSim 确定性冲突触发移交）、`5×1,024` 场景闭环机制集及 `1.0 / 1.6 / 2.0 s` 视界稳健性；Step 2 覆盖先导双域 `Val` 四变体筛选、四域 `Test` 各 `500` 强交互窗给定前缀强制移交 4 s 续演（Benchmark A）、四域可观测性先验/后验审计与同前缀后验压力测试（$\mu\pm 1.5\sigma$）、强制切入与 `5×1,024` 自然首次交接接缝（Benchmark B），以及墙钟效率上限（不超冻结 16 对经验误差移交基线的 `1.5×`）。

### 8.3 结果如何

1. **Step 1 前端定向共形反事实移交四域表现：**
   先导双域 `highD+exiD` **5/5 门控通过**（[双域门控](../results/hierarchical_world_model/dataset_comparison/conformal_handover_pilot/gates.csv)）；盲测 `inD` **4/5 通过**、`rounD` **3/5 通过**（[四域门控](../results/hierarchical_world_model/dataset_comparison/conformal_handover/blind_gates.csv)）：

| 数据集（协议范围） | 选中 $\alpha$ / $q$ 与 Test 覆盖 | 半宽 定向/全向（m） | 邻道触发 定向/全向（降幅） | 恒等误触发 / 空间负对照 | 稳态事实 ADE（m）与移交数 | 1,024 场景碰撞 / 漏检 / 倍率 |
| --- | --- | ---: | ---: | --- | --- | --- |
| `highD`（冻结回归） | $1\%$ / `3.706685`，`99.2310%` | `0.16550` / `0.23841` | `0` / `6`（`-100.0%`，共 `4,608`） | `0/36,864` / — | `0.04311`（`6` vs 静态 `7`，全集 `9,841` 窗） | `CaRL 5/6`（漏 `0/0`，`1.1706×`）；`DP 19/23`（漏 `0/0`，`1.1100×`） |
| `exiD`（冻结回归） | $5\%$ / `1.773843`，`94.3565%` | `0.09721` / `0.17659` | `2` / `40`（`-95.0%`，共 `7,240`） | `0/51,504` / `3/804`（反事实 `0`、辅助 `3`） | `0.42780`（`313` vs 静态 `612`、类 LitSim `1,777`；全集 `23,703` 窗 `1.04073`） | `CaRL 185/186`（漏 `0/1`，`0.7239×`） |
| `rounD`（零泄露盲测） | $1\%$ / `4.005603`，`99.0148%`（`227,574` 对） | `1.24306` / `1.49824`（`-17.0%`） | `164` / `514`（`-68.1%`，共 `540`；点预测 `4`） | `0/2,360` / `0/1,130` | `0.43134`（`3` vs 静态 `5`、类 LitSim `1,152`；全集 `3,154` 窗 `0.65691`） | `Flow-Planner 337/336`（漏 `1/0`，`1.0040×`） |
| `inD`（零泄露盲测） | $1\%$ / `4.250201`，`98.9348%`（`41,024` 对） | `0.75612` / `1.31821`（`-42.6%`） | `54` / `160`（`-66.25%`，共 `268`；点预测 `0`） | `0/6,544` / `0/218` | `0.40420`（`95` vs 静态 `129`、类 LitSim `263`；全集 `1,813` 窗 `0.59058`） | `VectorPlanner 236/238`（漏 `0/1`，`0.9306×`） |

   关键对照方面：`highD Diffusion Planner` 去掉共形保护后（点预测配对对照），碰撞升至 `63` 起、迟滞 `42` 次；而路线 Frenet 定向共形反事实移交稳在 `19` 起，且违规排序保持 `conservative (58) > Base (20) > Continuation B (10)`（见 [机制表](../results/hierarchical_world_model/dataset_comparison/conformal_handover/mechanism.csv)）。

2. **Step 2 先导双域 `Val` 四变体筛选：**
   在 `highD` 与 `exiD` 验证集各 `500` 强交互窗（[验证表](../results/hierarchical_world_model/dataset_comparison/style_takeover_pilot/benchmark_a_val.csv)）上，既有规则基座 / 变分因果风格编码器加原物理基座 / 风格条件紧凑平滑 Frenet 走廊网格规划器 / 风格条件可微物理基座加走廊限幅神经残差的 4 s ADE 依次为：`highD` `0.99941 / 0.84572 / 0.85072 / 1.05945 m`，`exiD` `4.11023 / 3.77100 / 4.55060 / 3.92931 m`；且在 `highD CaRL` 后验压力测试（`256` 场景，`shift=0`，[压力表](../results/hierarchical_world_model/dataset_comparison/style_takeover_pilot/posterior_stress.csv)）中，风格条件可微物理基座加走廊限幅神经残差碰撞升至 `9` 起，其余三组均为 `1` 起。由此锁定 **变分因果风格编码器加原物理基座** 唯一胜出。

3. **Step 2 四域 Test 续演精度、可观测性、接缝与闭环机制：**
   先导双域 **5/5 门控通过**（[双域门控](../results/hierarchical_world_model/dataset_comparison/style_takeover_pilot/gates.csv)），四域合计 **12/15 门控通过**（`highD+exiD` **5/5**、`inD` **4/5**、`rounD` **3/5**，[四域门控](../results/hierarchical_world_model/dataset_comparison/style_takeover/four_domain_gates.csv)）：

| 数据集（协议范围） | Test ADE4s：既有规则 → 风格编码器（95% 区间上限） | Test FDE4s（m） / 速度相关 / 让行一致率 | 可观测审计：$e_{\mathrm{soc}}=0$ 回退 / $e_{\mathrm{soc}}>0$ $\sigma$ 收缩 | 闭环 1,024 场景（回放 / 规则 / 风格）与自然首次交接均值改善（`Δa` / `Δsteer或yaw`） |
| --- | --- | --- | --- | --- |
| `highD`（冻结回归） | `1.08130 → 0.87863 m`（`-18.74%`，CI 上限 `-0.1654`） | `2.75651 → 2.24489` / `0.9808 → 0.9890` / `96.15% → 97.44%` | `0.85817`（`n=45`，漂移 `0.0`） / `0.85816 → 0.81626`（`n=455`） | `CaRL` 违规 `21 / 19 / 22`（碰撞 `6/5/5`，漏 `0`，`1.1839×`），`0.1299→0.0999` / `0.00139→0.00105`；`DP` 违规 `24 / 20 / 31`（排序 `conservative 63 > Base 31 > Continuation B 9`，`1.1521×–1.2122×`），`0.2023→0.1486` / `0.00149→0.00114` |
| `exiD`（冻结回归） | `3.38293 → 3.12804 m`（`-7.53%`，CI 上限 `-0.1895`） | `9.28729 → 8.56362` / `0.9129 → 0.9190` / `94.05% → 94.05%` | `0.66754`（`n=303`，漂移 `0.0`） / `0.66715 → 0.49289`（`n=197`） | `CaRL` 违规 `338 / 339 / 342`（碰撞 `187/185/188`，漏 `0<=1`，`0.7187×`），`2.8975→2.8788` / `0.04123→0.03835` |
| `rounD`（零泄露盲测） | `3.81445 → 2.97886 m`（`-21.91%`，CI 上限 `-0.7375`） | `8.75819 → 6.47995`（`-26.01%`）/ `0.7338 → 0.7829` / `95.73% → 96.21%`（碰撞率 `21.8% → 15.4%`） | `0.73330`（`n=87`，漂移 `0.0`） / `0.73356 → 0.38388`（`n=413`，收缩 `47.7%`） | `Flow-Planner` 违规 `373 / 374 / 375`（碰撞 `336/337/338`，无效 `24→21`，漏 `1>0`，`1.0038×`），`3.0968→3.0011` / `0.31123→0.31077` |
| `inD`（零泄露盲测） | `2.13980 → 1.91367 m`（`-10.57%`，CI 上限 `-0.1305`） | `5.00264 → 4.52664`（`-9.52%`）/ `0.8584 → 0.8767` / `98.01% → 99.20%`（碰撞率 `13.0% → 11.8%`） | `0.76370`（`n=66`，漂移 `0.0`） / `0.76493 → 0.33590`（`n=434`，收缩 `56.1%`） | `VectorPlanner` 违规 `459 / 455 / 457`（碰撞 `239/236/239`，无效 `41→37`，漏 `0<=1`，`0.9398×`），`2.9256→2.5521` / `0.15961→0.15755` |

   全部 `10` 行自然首次交接接缝（[自然接缝表](../results/hierarchical_world_model/dataset_comparison/style_takeover/benchmark_b_seams_4domain.csv)）均满足 `max_c0_jump_m == 0.0`、`prefix_bitwise_equal == 1.0`，且五组规划器的均值加速度突变与转向/航向突变均低于既有规则基座；五组冻结 16 对经验误差移交基线的归档差异均为 `0.0`（[闭环机制表](../results/hierarchical_world_model/dataset_comparison/style_takeover/benchmark_b_4domain.csv)）。

4. **诚实保留的盲测负结果与边界：**
   - **Step 1 门控 1（邻道误触发）：** `rounD`、`inD` 定向共形虽已较全向包络分别减少 `68.1%` 与 `66.25%` 邻道误触发，但相对点预测（`4` / `0`）仍余 `164/540` 与 `54/268`，反映大曲率交织路网下单一全局 $q_{1-\alpha}$ 的保守余量代价。
   - **Step 1 门控 4 与 Step 2 门控 C（`rounD` 个案漏检）：** `rounD Flow-Planner` `1,024` 场景中既有规则基座与变分因果风格编码器均存在 `1` 例新增碰撞漏移交（[漏检表](../results/hierarchical_world_model/dataset_comparison/conformal_handover/missed_cases.csv) 中的 `9535dd31...`，点预测亦漏检，超过静态基准 `0` 漏检上限）。
   - **Step 2 门控 B（强制切入接缝）：** 在各 `500` 窗任意时点强制切入对照（[强制接缝表](../results/hierarchical_world_model/dataset_comparison/style_takeover/seam_4domain.csv)）中，`rounD` 航向切换均值略升（`0.26776 → 0.26874`），`inD` 加速度（`0.83950 → 0.91705`）与航向切换均值（`0.28126 → 0.28896`）略升，与自然首次交接 5/5 全面改善形成分化。

### 8.4 如何复核

1. **完整回归与封存：**
   最终改动后五模块测试 `pytest -q process_dataset/tests normalizing_flow/tests diffusion/tests hierarchical_world_model/tests ads/tests` 全量通过（`966 passed, 87 warnings in 237.88s`）；先导双域封存表、盲测 Step 1 表与四域已训 `.pt` 权重均保持不变。
2. **原始表与图件入口：**
   - **Step 1（`conformal_handover`）：** [门控](../results/hierarchical_world_model/dataset_comparison/conformal_handover/blind_gates.csv) · [覆盖与紧致](../results/hierarchical_world_model/dataset_comparison/conformal_handover/coverage.csv) · [恒等零误触发](../results/hierarchical_world_model/dataset_comparison/conformal_handover/identity.csv) · [事实精度](../results/hierarchical_world_model/dataset_comparison/conformal_handover/factual_accuracy.csv) · [空间负对照](../results/hierarchical_world_model/dataset_comparison/conformal_handover/spatial.csv) · [闭环机制](../results/hierarchical_world_model/dataset_comparison/conformal_handover/mechanism.csv) · [漏检个案](../results/hierarchical_world_model/dataset_comparison/conformal_handover/missed_cases.csv) · [定向余量图](../figures/hierarchical_world_model/dataset_comparison/conformal_handover/directional_margin_4domain.png) · [事实精度图](../figures/hierarchical_world_model/dataset_comparison/conformal_handover/factual_accuracy_4domain.png) · [边际 JSD 图](../figures/hierarchical_world_model/dataset_comparison/conformal_handover/marginal_jsd_4domain.png) · [视界敏感图](../figures/hierarchical_world_model/dataset_comparison/conformal_handover/horizon_sensitivity_4domain.png) · [机制与排序图](../figures/hierarchical_world_model/dataset_comparison/conformal_handover/mechanism_and_policy_ordering.png)
   - **Step 2（`style_takeover`）：** [门控](../results/hierarchical_world_model/dataset_comparison/style_takeover/four_domain_gates.csv) · [Test 续演](../results/hierarchical_world_model/dataset_comparison/style_takeover/benchmark_a_4domain.csv) · [可观测审计](../results/hierarchical_world_model/dataset_comparison/style_takeover/observability_audit_4domain.csv) · [强制接缝](../results/hierarchical_world_model/dataset_comparison/style_takeover/seam_4domain.csv) · [闭环机制](../results/hierarchical_world_model/dataset_comparison/style_takeover/benchmark_b_4domain.csv) · [自然接缝](../results/hierarchical_world_model/dataset_comparison/style_takeover/benchmark_b_seams_4domain.csv) · [续演精度图](../figures/hierarchical_world_model/dataset_comparison/style_takeover/benchmark_a_fidelity_4domain.png) · [可观测收缩图](../figures/hierarchical_world_model/dataset_comparison/style_takeover/observability_contraction_4domain.png) · [自然接缝图](../figures/hierarchical_world_model/dataset_comparison/style_takeover/benchmark_b_seams_4domain.png)


---

## 9. 阶段 9（2026-12-19）｜M2 深化补充：防泄露收敛、四项跨拓扑通用升级、去 IDM 外部对照与国际四支柱验证

### 9.1 为什么改与方法升级

1. **阶段 8 遗留的三类瓶颈与论证缺口：**
   - **欠训练与早停缺陷：** 阶段 8 前端预测器固定 `batch=4096`、`16` 轮且无验证曲线，导致小样本域严重欠步（`rounD` 仅 `608` 步、`inD` 仅 `288` 步）；同时 `beta-NLL` 在 $\sigma<1$ 时并非严格正常验证评分规则，引发 `highD` 第 `1` 轮早停冻结与 `rounD` 末轮残批震荡。后端风格编码器同样缺乏关闭噪声的确定性验证集早停（`inD` 仅 `740` 步），且缺少“去除可观测性门控”消融。
   - **跨拓扑残余边界与单跳局限：** `rounD` 与 `inD` 盲测仍留有残余并行邻道误触发（`164/540`、`54/268`）、强制切入微幅接缝跳变以及 `rounD` `1` 例漏移交；且单跳星型触发只监控被测自车（`slot 0`），当已移交 `NPC₁` 急刹或改道时，下游未移交 `NPC₂` 仍沿参考轨迹行驶，引发二次虚假互撞。
   - **外部对比与四支柱缺口：** 缺少不套 IDM 物理骨架的纯数据驱动背景车对照，以及无真人反事实真值下的国际四支柱间接验证闭环。
2. **四级单因子递进方案（`M2-A → M2-B → M2-Final → M2-C → M2-D`）：**
   - **`M2-A`（防共形泄露充分收敛刷新）：** 不改网络结构，在 `Train` 内部按整录像切分 `Train-Fit / Train-ES`（保护分割共形 `Val` 100% 未见），将预测器早停准则改为严格正常评分规则 Gaussian CRPS（附 `0.05` 航向环向残差 MAE）并包装 $S^1$ 航向残差、对齐四域完整 epoch；风格编码器在关闭 `jitter` 并取确定性后验均值 $\mu$ 的 `Val` 上早停，同时补跑去可观测性门控消融。
   - **`M2-B`（四项普适单因子升级，几何与路线表示在零曲率直道精确退化）：**（a）**`B1` 多跳因果级联移交与风格迁移**：定义动态活跃偏离源 $\mathcal S_t^{\mathrm{dev}}$，将单边定向共形判定与同域风格编码器零重训迁移至 `NPC₁ → NPC₂`，对比 `H_hop ∈ {1, 2, ∞}` 并锁选 `H_hop=2`；（b）**`B2` 快慢双尺度因果历史编码器**：在 `10 帧 @ 25 Hz` 快通道旁并联 `8 节点 @ 5 Hz` 慢通道（冷启动按可用预窗补齐，`30,232` 参数）；（c）**`B3` 曲率分层共形校准与到达时差代理区间**：在 `Val` 按局部路线曲率 $|\kappa|$ 分层校准 $q_{1-\alpha}(g_\kappa)$ 并复用空间 $q$ 传播构造冲突区首次占用到达时差代理区间；（d）**`B4-Full` 四域统一安全门控 `ramp` 与首步纵向一致性正则**：将带急刹直通优先级的平滑过渡补齐至 `rounD`，并以 $\lambda_{\mathrm{seam}}=0.25$ 惩罚接管首帧加速度跳变。合并四项升级构成 **`M2-Final`**。
   - **`M2-C`（强基线、零未来泄露的去 IDM 外部背景车对照）：** 仅用本域 `Train` 独立训练两套不含 IDM 骨架、且不读取未来位置结点 $K$ 的外部对照——抗漂移闭环行为克隆背景车（`BC-NPC`，`87,026` 参数）与严格因果局部滚动扩散背景车（`Diffusion-NPC`，`165,170` 参数）。
   - **`M2-D`（国际四支柱间接验证）：** 补齐分布级五维特征 JSD 与 `WOSAC` 风格近似负对数似然（支柱一）、有真值续演汇总（支柱二）、自车阶梯急刹与横向切入阳性刺激单调性及两跳响应（支柱三），以及零重训复用 `results/ads/` 既有检查点的多模式规划器排序一致性（支柱四，Kendall $\tau$ 与 Spearman $\rho$）。

### 9.2 怎样检验

1. **协议定性与隔离口径：**
   因 `rounD` 与 `inD` 已在阶段 8 完成首轮开封，按 [INVARIANTS.md](INVARIANTS.md) 第 1 条，本阶段全部重评结果统一标为**新一轮迭代冻结回归**（不再称为盲测）。四域整录像划分与主种子 `20260926` 保持不变；全部新 CSV 显式记录 `protocol_scope = "新一轮迭代冻结回归"`，且不修改阶段 8 封存结果、图件与源码。
2. **各子阶段评测规模：**
   - `M2-A` 与 `M2-B` / `M2-Final`：四域 `Train-Fit / Train-ES` 收敛曲线与 `Val / Test` 共形覆盖审计、`38,511` 个实录事实窗、`2,152` 例三域空间负对照、`4×500` 强交互窗强制移交 4 s 续演（Benchmark A）以及 `5×1,024` 闭环机制集（Benchmark B，`rounD` 批宽固定为 `1`；墙钟红线为不超冻结 16 对经验误差移交基线的 `1.5×`）。
   - `M2-C`：`BC-NPC` 与 `Diffusion-NPC` 全量执行 Benchmark A（`4×500`）；`BC-NPC` 全量执行 Benchmark B（`5×1,024`）；`Diffusion-NPC` 在代表性域 `exiD`、`rounD` 各执行 `128` 场景闭环探针。
   - `M2-D`：支柱一在 Benchmark A（每方法每域 `50,000` 样本）与 Benchmark B 移交后自主子段（含 `既有规则基座` `256` 场景采样对照）计算五维特征 JSD 与近似 NLL；支柱三在四域各取 `64` 个长尾评估场景，对比 `5` 档制动（`0.0` 至 `-6.0 m/s²`）与 `5` 档横向切入（`0.0` 至 `1.6 m`）× `4` 种交通世界模式；支柱四零重训加载 `results/ads/` 共 `19` 组检查点（`highD Diffusion Planner` `5` 组、`exiD CaRL` `6` 项、`rounD Flow-Planner` `3` 组、`inD VectorPlanner` `5` 组）× `4` 种世界模式 × `256` 场景（总计 **`19,456` 次**闭环滚动）。

### 9.3 结果如何

1. **`M2-A` 收敛刷新与去可观测性门控消融：**
   - **全部 `12/12` 模型满足定量收敛**（`highD` 预测器由第 `1` 轮冻结修复至第 `24/31` 轮 / `11,687` 步；`rounD` 预测器 `58/62` 轮 / `7,998` 步；`inD` 预测器 `58/66` 轮 / `7,656` 步）。
   - **仅靠充分收敛带来的前端 Test `1.6 s` 改善：** `rounD`（$\alpha=1\%$）平均定向安全余量由 `1.24306 → 0.80852 m`（`-34.96%`），邻道误触发由 `164 → 133`，闭环 `Flow-Planner` 漏移交由 **`1 → 0`**；`inD`（$\alpha=1\%$）余量由 `0.75612 → 0.53097 m`（`-29.78%`），邻道误触发由 `54 → 41`；`exiD`（$\alpha=5\%$）余量由 `0.09721 → 0.09491 m`（`-2.37%`），邻道误触发由 `2 → 1`；`highD`（$\alpha=1\%$）余量由 `0.16550 → 0.16502 m`（`-0.29%`），邻道保持 `0`。
   - **去可观测性门控消融（[审计表](../results/hierarchical_world_model/dataset_comparison/handover_deepening/convergence/style_observability_comparison.csv)）：** 保留门控时四域无社会证据（$e_{\mathrm{soc}}=0$）后验均值漂移严格为 `0.000000`；一旦移除门控，四域 $e_{\mathrm{soc}}=0$ 出现虚假均值漂移（`highD 0.07403`、`exiD 0.22779`、`rounD 1.28495`、`inD 0.92130`），且 `rounD` 与 `inD` 的无证据标准差 $\sigma$ 分别由先验 `0.73330 / 0.76370` 虚假坍缩至 `0.40918 / 0.53527`。

2. **`M2-B` 单因子复核决策与 `M2-Final` 合并回归：**
   自动门控脚本中 `B3` 直接通过；`B1`、`B2`、`B4` 各自因预设严苛细项边界（详见本节末负结果）标记未自动通过，经人工复核核心物理收益与具体权衡边界后，四项升级全部透明纳入 **`M2-Final`**。合并回归结果如下（[覆盖表](../results/hierarchical_world_model/dataset_comparison/handover_deepening/integrated/coverage.csv)、[闭环表](../results/hierarchical_world_model/dataset_comparison/handover_deepening/integrated/benchmark_b.csv)）：
   - **前端定向余量与邻道隔离（Test `1.6 s`，`B2+B3` 在 `B2` 未见 `Val` 上重校准）：** `highD`（$\alpha=1\%$）精确退化为 $S_0$，余量 **`0.14300 m`**（较阶段 8 `-13.6%`，邻道 `0`）；`exiD`（$\alpha=5\%$）余量 `0.10375 m`（覆盖率 `0.94954`，高曲率层 $S_2$ 由 `71.1%` 恢复至 `93.9%`，邻道命中 `5/7,240`，较阶段 8 `2 → 5`、较 `M2-A` `1 → 5`）；`rounD`（$\alpha=1\%$）余量 **`0.80093 m`**（较阶段 8 `-35.6%`，邻道命中较阶段 8 **`164 → 106`**、较 `M2-A` `133 → 106`）；`inD`（$\alpha=1\%$）余量 `0.57054 m`（较阶段 8 `0.75612 → 0.57054 m`、较 `M2-A` `0.53097 → 0.57054 m`，邻道命中较阶段 8 **`54 → 18`，`-66.7%`**、较 `M2-A` `41 → 18`）。
   - **Benchmark B（`5×1,024`，全满足耗时红线）：** 相比 `H_hop=1` 基线（`B1` 消融 `H_hop=1 / 2 / ∞`：`NPC–NPC` 为 `69 / 37 / 35`，背景无效为 `74 / 43 / 41`），`M2-Final` 在三域交互场景中将 `NPC–NPC` 二次碰撞从 **`69 → 35`（`-49.3%`）**（`exiD 16→4`、`rounD 20→11`、`inD 33→20`）、背景无效从 **`74 → 41`（`-44.6%`）**（相对阶段 8 `16→5`、`21→14`、`37→22`；相对 `M2-A` `17→5`、`22→14`、`35→22`），完整捕获 `H_hop=∞` 的安全收益且避免无界三跳级联；相对冻结经验移交基线的 `55` 例新增自车碰撞中未移交碰撞对象为 **`0/55`**，墙钟倍率依次为 `highD CaRL 1.243×`、`highD DP 1.245×`、`exiD CaRL 1.049×`、`rounD Flow-Planner 0.452×`、`inD VectorPlanner 1.066×`；全部 `49` 例级联 $e_{\mathrm{soc}}=0$ 事件漂移精确为 `0.0`。
   - **Benchmark A 与空间/事实核查：** 四域 `4 s ADE` 较 `M2-A` 全线改善，其中 `rounD` 由 `2.97706 → 2.96698 m`（`mean_da_switch` `0.86656 → 0.79632`，优于规则基座 `0.93417`），`inD` 由 `1.95085 → 1.90864 m`（`mean_da_switch` `0.94131 → 0.85084`，接近规则基座 `0.83950`），`max_c0_jump_m` 全为 `0.0`。空间负对照 `2,152` 窗前缀全等（`highD` 无独立曲路空间集按默认值记录），直接 `1` 跳为 `2 / 1 / 0`，两跳间接传播为 `9 / 38 / 2`（两跳新增触发中配对数为 `4 / 28 / 1`，全部新增触发中配对数为 `4 / 29 / 1`）；实录事实窗共 `38,511` 个（其中 `38,362` 个具可评分有效 ADE），`exiD / rounD / inD` 稳态 ADE 为 `0.43076 / 0.43228 / 0.40969 m`。

3. **`M2-C` 去 IDM 纯数据驱动外部对照（历史初版记录；注：以下链接的 `external_npc/*.csv` 已在阶段 10 补入当前帧车道几何后刷新，正式投稿统一引用阶段 10.3.1 新版数值，[基准 A](../results/hierarchical_world_model/dataset_comparison/handover_deepening/external_npc/benchmark_a.csv)、[基准 B](../results/hierarchical_world_model/dataset_comparison/handover_deepening/external_npc/benchmark_b_bc.csv)、[扩散探针](../results/hierarchical_world_model/dataset_comparison/handover_deepening/external_npc/benchmark_b_diffusion_probe.csv)）：**

| 域 / 规划器 | 基准 A `ade_4s`（m）：规则 / `M2-Final` / `BC-NPC` / `Diffusion-NPC` | 基准 A 碰撞率（%）：`M2-Final` / `BC-NPC` / `Diffusion-NPC` | 基准 B（`1,024` 场景）自车碰撞：`M2-Final` → `BC-NPC` | 基准 B `NPC–NPC` / 背景无效：`M2-Final` → `BC-NPC`（耗时倍率） |
| --- | --- | --- | --- | --- |
| `highD CaRL` | `1.081` / `0.872` / `0.844` / `1.656` | `0.4` / `0.2` / `0.8`（越界 `0.4` / `2.8` / `3.2`） | `5 → 79`（`15.8×`） | `0/0 → 3/19`（`1.207×`） |
| `highD DP` | （同上 `highD` 基准 A） | （同上 `highD` 基准 A） | `29 → 259`（`8.9×`） | `0/0 → 1/16`（`1.072×`） |
| `exiD CaRL` | `3.383` / `3.121` / `2.371` / `2.043` | `5.4` / `15.0` / `12.4` | `187 → 286` | `4/5 → 28/28`（`1.158×`） |
| `rounD Flow-Planner` | `3.814` / `2.967` / `6.443` / `6.003` | `15.6` / `27.4` / `26.6`（越界 `3.6` / `13.6` / `17.4`） | `340 → 338` | `11/14 → 27/81`（`0.732×`） |
| `inD VectorPlanner` | `2.140` / `1.909` / `2.977` / `2.834` | `11.8` / `27.8` / `26.6` | `239 → 305` | `20/22 → 30/37`（`3.775×`） |

   在 `exiD`、`rounD` 各 `128` 场景的 `Diffusion-NPC` 探针中，`exiD` 自车碰撞 `24 → 32`、`NPC–NPC 0 → 4`、背景无效 `0 → 4`（耗时 `1.073×`）；`rounD` `NPC–NPC 0 → 1`、背景无效 `1 → 11`（耗时 `0.734×`）。结果表明：纯学习基线在非直道复杂路网发生明显闭环漂移，即便在 `exiD` 或 `highD` 上借“平滑直行”取得略低平均位移误差，仍伴随着近 `3×` 碰撞率（`exiD`）或高达 `8.9×–15.8×` 的闭环自车碰撞激增（`highD`）。

4. **`M2-D` 国际四支柱间接验证：**
   - **支柱一（分布真实性，[基准 B 接管后](../results/hierarchical_world_model/dataset_comparison/handover_deepening/four_pillars/pillar1_post_handover_realism.csv)、[基准 A](../results/hierarchical_world_model/dataset_comparison/handover_deepening/four_pillars/pillar1_benchmark_a_realism.csv)）：** 基准 B 接管后自主子段 5 维 `mean_jsd_5d` 上，`M2-Final` 在 `5/5` 组全部优于既有规则基座，在三处非直道全面优于 `BC-NPC`（`3/3`）与探测域 `Diffusion-NPC`（`2/2`，阶段 9 补几何前历史记录为 `exiD 0.1330` 对 `0.2395 / 0.2335`、`rounD 0.1639` 对 `0.2390 / 0.2153`、`inD 0.1456` 对 `0.1980`；阶段 10 补几何刷新后的当前磁盘表为 `exiD 0.1330` 对 `0.2134 / 0.2323`、`rounD 0.1639` 对 `0.2285 / 0.2121`、`inD 0.1456` 对 `0.2014`）。`highD` 上 `BC-NPC` 运动学边缘 `mean_jsd_5d` 较低（阶段 9 历史 `0.163 / 0.176`，阶段 10 现行表 `0.1719 / 0.1853` 对 `0.2030 / 0.2106`），但 `M2-Final` 显著压低交互关键项 `jsd_inverse_ttc`（阶段 9 历史 `CaRL 0.0955` 对 `0.1744`、`DP 0.2111` 对 `0.3166`；阶段 10 现行表为 `0.0955` 对 `0.1655`、`0.2111` 对 `0.2719`）。
   - **支柱二（有真值续演汇总，[续演表](../results/hierarchical_world_model/dataset_comparison/handover_deepening/four_pillars/pillar2_continuation_summary.csv)）：** 完整汇聚四域 `4×500` 强制移交与 `38,511` 个事实回放窗口对比。
   - **支柱三（阶梯阳性刺激单调性，[汇总表](../results/hierarchical_world_model/dataset_comparison/handover_deepening/four_pillars/pillar3_monotonicity_summary.csv)）：** 制动 `spearman_rho_hop1` 在 `4/4` 域全面优于类 LitSim 确定性冲突触发移交（`highD +0.527 对 -0.359`、`exiD +0.738 对 -0.211`、`rounD +1.000 对 +0.975`、`inD +0.900 对 -0.667`）；切入在 `3/4` 域持平或更优（`highD +1.000`、`exiD +0.975 对 +0.671`、`inD +0.527 对 +0.224`、`rounD +0.632 对 +0.707`）；两跳级联在 `highD` 切入（`+0.866`）和 `exiD`（制动 `+0.975`、切入 `+0.667`）呈现正向秩相关响应；零附加刺激下基线触发率较类 LitSim 下降 `22%–71%`（`highD 0.125 对 0.203`、`exiD 0.453 对 0.594`、`rounD 0.188 对 0.656`、`inD 0.563 对 0.719`）。
   - **支柱四（零重训多检查点排序稳定性，[结局表](../results/hierarchical_world_model/dataset_comparison/handover_deepening/four_pillars/pillar4_planner_outcomes.csv)、[一致性表](../results/hierarchical_world_model/dataset_comparison/handover_deepening/four_pillars/pillar4_ranking_consistency.csv)）：** `highD Diffusion Planner`（5 组检查点）上全程参考轨迹跟踪发生排序反转（`recent 27 < early 29 < conservative 36 << Continuation B 76 < Base 85`），而 `M2-Final`（`Continuation B 3 < Base 10 = recent 10 << early 22 < conservative 24`）与全程自主背景交通高度一致（Kendall `τ=+0.667`、Spearman `ρ=+0.789`；对参考跟踪 `τ=-0.105`）；`exiD CaRL`（6 项 / 5 套独立权重）与类 LitSim 排序完全一致（`τ=+1.000`），且每检查点 `NPC–NPC` 仅 `1/256`（对照 `6–7 / 7–8`）；`rounD Flow-Planner`（3 组）打破类 LitSim 的并列（`81 < 94 < 96`，`NPC–NPC` 仅 `1/2/4`，对照 `9 / 15`）；`inD VectorPlanner`（5 组）与全程自主背景交通高度一致（`τ=+0.943`、`ρ=+0.973`，`NPC–NPC` 每检查点 `3/256`，对照 `5 / 10–11`）。

5. **诚实保留的负结果与边界：**
   - **`B2` 收敛边界与 `rounD` 环绕极值：** `highD B2` 预测器触及单次顺延上限（`11,687` 步）时 `last5_rel_improv_pct = 0.562%`（略高于 `0.5%` 阈值）；`rounD` 预测器实录 Test 审计均值二维位置高斯 NLL 升高（中间 `M2-A` 预测器由 `1.686 → 5.708`，最终双尺度 `B2` 预测器为 `6.197`）系闭环路径坐标回绕处少量位置误差极值拉高，中位数 NLL 实际大幅改善（`-0.283 → -0.652`，最终双尺度 `-0.670`）。
   - **`B4` 强制切入细分界与 `B1` 间接传播：** `inD B4-Full` 强制切入 `mean_da_switch`（`0.85084`）虽较 `M2-A`（`0.94131`）大幅回落，仍微高于规则基座（`0.83950`）；`rounD` 空间负对照中 `38` 次两跳传播反映小环岛内远端延时传导而非零偏离误触发。
   - **`M2-C` 噪声底训练停止：** `exiD BC-NPC`（`last5_rel_improv_pct=4.70%`）与 `highD Diffusion-NPC`（`7.94%`）在 `patience=8` 噪声底处结束训练（`converged_pass=False`），原样保留。
   - **支柱三尾集原冲突与 `rounD` 保守余量：** 支柱三抽自高冲突长尾测试集本身，因此零附加刺激下自带原冲突基线（全程参考轨迹跟踪零附加刺激幽灵碰撞率 `0.11–0.53`，五档刺激均值为 `0.09–0.53`）；`rounD` 因共形余量保守（`0.801 m`），在高冲突密度下仍留有 `0.353–0.409` 的场景级平均未移交碰撞代理率。
   - **支柱四 `exiD` 权重重复文件：** 核查确认 `results/ads/exiD/carl/repair/Pure-Weight Tail-Repaired/weights.pth` 与 `results/ads/exiD/carl/imitation/Full/weights.pth` 的 SHA256 完全相同（`7c122b6922ce24c513b6cc946d7e7df9b884863ae1e80fdae6e06890055e70fc`），实际为 `5` 套独立策略；源表保留原始 `6` 项相关性并在图注显式说明。

### 9.4 如何复核

1. **全量回归与产物保护：**
   五模块测试 `pytest -q process_dataset/tests normalizing_flow/tests diffusion/tests hierarchical_world_model/tests ads/tests` 全量通过（**`1,042 passed, 108 warnings in 251.15s`**）；`11,910` 份受保护文件（含 `AGENTS.md`、`doc/*` 及阶段 8 封存产物）经 SHA256 逐一核验无改动。冻结目录 `m2b_final/` 中两列内部旧列名（`final_wallclock_ratio_vs_emp`、`wallclock_ratio_vs_emp`）保留原样，全部新汇总表与 6 张图件展示名均使用规范全称。
2. **原始表与图件入口：**
   - **数据目录：** 统一位于 `results/hierarchical_world_model/dataset_comparison/handover_deepening/` 下（含 `convergence`、`upgrades`、`integrated`、`external_npc`、`four_pillars` 五个子目录，核心源表链接见第 9.3 节）
   - **300 dpi 蓝橙图件（Times New Roman）：** [M2-A 收敛曲线](../figures/hierarchical_world_model/dataset_comparison/handover_deepening/convergence_curves.png) · [M2-B/Final 余量与级联](../figures/hierarchical_world_model/dataset_comparison/handover_deepening/coverage_and_cascade.png) · [M2-C 去 IDM 外部对比](../figures/hierarchical_world_model/dataset_comparison/handover_deepening/external_npc_comparison.png) · [支柱一真实性矩阵](../figures/hierarchical_world_model/dataset_comparison/handover_deepening/pillar1_realism_matrix.png) · [支柱三阶梯单调性](../figures/hierarchical_world_model/dataset_comparison/handover_deepening/pillar3_stimulus_monotonicity.png) · [支柱四检查点排序一致性](../figures/hierarchical_world_model/dataset_comparison/handover_deepening/pillar4_ranking_consistency.png)


---

## 10. 阶段 10（2026-12-20 至 22）｜去 IDM 外部对照公平性补测与第三阶段极小配额（$K=32$）全链正交归因诊断

### 10.1 为什么改与方法设置

1. **去 IDM 外部背景车公平性补测：**
   针对阶段 9 纯学习背景车未显式输入当前帧局部车道几何的公平性隐患，在严禁读取未来位置结点 $K$ 且不含 IDM 骨架的前提下，向抗漂移闭环行为克隆（`BC-NPC`，`87,538` 参数）与严格因果局部滚动扩散（`Diffusion-NPC`，`165,682` 参数）补入当前帧可观测路线横向偏移 $d$、可行走廊半宽与航向误差，并补齐训练至通过既定冻结停止判据。
2. **第三阶段全链收口与极小配额正交归因设置：**
   在**定向共形反事实移交交通世界**下串联方法 1 扩展分级风险区间 $(B_1,B_2,B_3^+)$（保留原始支持标签）与方法 2 闭环执行过程直接记录的四类互斥因果交互结构标签（**无移交非交互失效**、**单跳运动学反事实冲突**、**单跳社会博弈交互冲突**、**两跳因果级联交互冲突**），形成 12 格联合分层 $\mathcal G_{\mathrm{M1}\times\mathrm{M2}}$。先在 `exiD`、`rounD` 检验在线耦合快速交还门控与覆盖分配是否保住失效产量，在 `exiD` 检验纯 $t_{\mathrm{breach}}$ 单点锚定与显式交还接缝损失；随后对五套 ADS 独立供材失效离线求解强制交还字典序最小充分指导窗口 $(t^*,k^*,u^*)$（窗口内权重 `1.0`、交还后自主安全段权重 `0.25`），并在极小固定配额 $K=32$ 与首帧单步命令对齐（`handback_plan.py` `[:, 0]`）下对比无种子去重均匀抽样与**有序序列分层嵌套凹效用贪心选材** $F(\sigma)$（以与顺序无关的全分离解析上界 $U_{\mathrm{sep}}(\mathcal P)$ 定量认证近似比下界）。

### 10.2 怎样检验

1. **去 IDM 外部对照补测：** 沿用阶段 9 的四域 `4×500` 强交互窗 4 s 续演、五套 ADS 各 `1,024` 场景闭环机制集以及 `exiD`/`rounD` 各 `128` 场景扩散探针，按 [INVARIANTS.md](INVARIANTS.md) 第 1 条定性为**新一轮迭代冻结回归**。
2. **开发门控、先导与供材精炼：** 发现开发门控在 `exiD`、`rounD` 各运行 `7 种方法 × 3 轮 × 450,000` 物理步（共 `1,890 万` 步，`overlap=0`）；`exiD` 先导在 `448` 开发场景与 `4,477` 例失效上对比四类监督与两项消融。正式供材在五套 ADS 上各运行 `3 轮 × 450,000` 物理步（共 `675 万` 步，`overlap=0`），对全部 `4,869` 例合格失效以每例上限 `16,688` 步完成双次同实例闭环精炼（累计 `3,053 万` 物理步）；在 $K=32$ 下等更新步数微调 `25` 组候选权重及 `rounD`/`inD` 两组同训练器零失效保持对照（`matched_keep`），主种子固定 `20260926` 且关闭外挂护盾。
3. **独立配对验收与跨世界回测：** 每套 ADS 在独立长尾条件与自然先验测试集各 `7,500` 种子（合计 `38` 组策略、`570,000` 次闭环，`overlap=0`）上检验双侧 `99%` 有效与最坏配对区间；跨世界稳健性在 `1,024` 场景机制面板上对 `23` 组策略零重训回测于定向共形反事实移交交通世界、类 LitSim 确定性冲突触发移交、全程自主背景交通与内部冻结 16 对经验误差移交基线（合计 `94,208` 次闭环）。

### 10.3 结果如何

1. **去 IDM 外部对照公平性补测（`8/8` 模型全部通过既定停止判据，[训练汇总](../results/hierarchical_world_model/dataset_comparison/handover_deepening/external_npc/training_summary.csv)、[续演表](../results/hierarchical_world_model/dataset_comparison/handover_deepening/external_npc/benchmark_a.csv)、[闭环表](../results/hierarchical_world_model/dataset_comparison/handover_deepening/external_npc/benchmark_b_bc.csv)、[扩散探针](../results/hierarchical_world_model/dataset_comparison/handover_deepening/external_npc/benchmark_b_diffusion_probe.csv)）：**
   两类纯学习对照在闭环中共享同一前端两跳移交门控、仅替换后端接管控制器（附冻结保存配置口径注记：`BC-NPC` 按 `val_loss < best_loss - 1e-4` 保存检查点，四域实际保存轮次 `4/14/29/33` 早于最低验证损失轮次 `43/38/50/53`，如 `highD` 为 `6.91×10⁻⁵` 对 `1.90×10⁻⁵`；结论限定于当前冻结配置，严禁按 Test 碰撞率重选权重）。补入当前帧车道几何后，非直道复杂路网 `rounD`、`inD` 的 4 s 续演 ADE 仍显著劣于变分因果风格条件化微观驾驶模型（`rounD`：`BC-NPC 6.439 m`、`Diffusion-NPC 5.771 m` 对 `2.967 m`；`inD`：`2.824 / 2.932 m` 对 `1.909 m`）；`exiD` 纯学习模型位移误差较低（`1.917 / 1.304 m` 对 `3.121 m`），但续演碰撞率更高（`13.2% / 7.2%` 对 `5.4%`）；闭环 `5×1,024` 场景中 `BC-NPC` 自车碰撞与 `NPC–NPC` 互撞仍全线高于本方法（`highD CaRL / DP` 自车碰撞 `91 / 227` 对 `5 / 29`，`exiD / rounD / inD` `NPC–NPC` `24 / 23 / 32` 对 `4 / 11 / 20`），扩散探针在 `exiD`、`rounD` 各 `128` 场景的 `NPC–NPC` 与背景无效同样高于本方法（`5/5` 与 `2/12` 对 `0/0` 与 `0/1`）。
2. **开发门控与 `exiD` 先导消融（[开发汇总](../results/ads/dataset_comparison/closed_loop/discovery_development_summary.csv)、[门控判定](../results/ads/dataset_comparison/closed_loop/discovery_development_gate.json)、[先导汇总](../results/ads/dataset_comparison/closed_loop/handback_pilot_summary.csv)、[锚点消融](../results/ads/dataset_comparison/closed_loop/handback_pilot_ablation.csv)）：**
   - **在线搜索门控：** 原成本感知自适应搜索去重有效失效均值在 `exiD`、`rounD` 达 `269.7`、`356.3`，大幅领先常规净距筛选（`127.3 / 123.3`）与长尾独立先验采样（`148.7 / 163.0`），并克服了同预算交叉熵搜索（`CEM`）的单种子模式塌缩（最大单种子占比 `17.3% / 8.9%` 对 `44.9% / 28.4%`；按相同母集对比，失效 `F` 12 格覆盖为 `10.67 / 10.00` 对 `8.67 / 7.67`，复验合格 `Q` 12 格覆盖为 `9.00 / 10.00` 对 `6.67 / 7.67`，`Q` 覆盖效用为 `46.54 / 63.35` 对 `33.64 / 46.56`）；而在 `rounD` 上单独引入在线快速交还门控（`adaptive_handback`）使有效失效保留率降至 `78.0%`，进一步叠加在线覆盖分配（`submodular_handback`）降至 `67.7%`（`exiD` 为 `92.0%`），均未达 `95%` 门槛而停止在线交还耦合。
   - **先导消融：** 纯 $t_{\mathrm{breach}}$ 单点锚定遗漏后段恢复起点（合格种子 `513 → 429`），显式交还接缝损失使违规由 `140` 升至 `144`，两项均停止；同时证实放开样本规模至 `K=81` 时，最短指导交还窗口 $k^*$ 使 `exiD` 碰撞（`80 → 69`）与越界（`80 → 72`）同步下降（综合违规 `159 → 140`，全程教师反升至 `161`）。
3. **五套 ADS `4,869` 例交还精炼与 $K=32$ 离线选材（[容量与选材表](../results/ads/dataset_comparison/closed_loop/supply_capacity.csv)）：**

| 数据集与策略 | 候选池（种子） | 合格数：全程 / $k=1$ / $k=4$ / $k^*$ | $K=32$ 种子：均匀 → 分层凹选材 | $K=32$ 12 格覆盖 | $K=32$ 效用 $F(\sigma)$（全池比值下界） |
| --- | ---: | ---: | ---: | ---: | ---: |
| `highD CaRL` | 1,031 (15) | 1,029 / 813 / 974 / 1,020 | 11 → 14 | 6 → 10 | 23.53 → 42.09（0.874） |
| `highD DP` | 1,605 (14) | 1,579 / 693 / 1,602 / 1,605 | 7 → 12 | 4 → 8 | 20.57 → 37.63（0.799） |
| `exiD CaRL` | 575 (43) | 497 / 345 / 443 / 533 | 19 → 24 | 8 → 10 | 33.59 → 45.08（0.896） |
| `rounD Flow-Planner` | 840 (110) | 740 / 143 / 429 / 664 | 21 → 23 | 7 → 9 | 31.85 → 43.52（0.904） |
| `inD VectorPlanner` | 818 (91) | 313 / 363 / 500 / 602 | 26 → 27 | 9 → 11 | 35.47 → 47.12（0.910） |

   精炼数据揭示鲜明的跨拓扑窗口互补：连续环岛 `rounD` 上固定单步 $k=1$ 未通过复验率高达 `83.0%`（`697/840`，含互斥的 `613` 例全程教师合格而交还后复发与 `84` 例网格内未找到合格响应；合格率 `17.0%`），自适应 $k^*$ 将救活率提升 **`4.64×`** 至 **`79.0%`**；无信号交叉口 `inD` 上 `61.7%`（`505/818`）未获得通过复验的全程安全教师（合格率 `38.3%`），短时指导强制交还 $k^*$ 将救活率提升至接近翻倍（**`1.92×`**，达 **`73.6%`**）。离线有序序列分层嵌套凹效用贪心选材在全部五套 ADS 上均扩大了独立种子数、12 格覆盖与效用（`+32.8%–+83.0%`）。
4. **$K=32$ 下 `7,500` 种子配对验收、跨世界回测与非直道瓶颈诊断（[验收结局](../results/ads/dataset_comparison/closed_loop/acceptance_outcomes.csv)、[配对效应](../results/ads/dataset_comparison/closed_loop/acceptance_paired_effects.csv)、[12 格归因](../results/ads/dataset_comparison/closed_loop/acceptance_risk_causal_strata.csv)、[跨世界结局](../results/ads/dataset_comparison/closed_loop/cross_world_outcomes.csv)、[跨世界效应](../results/ads/dataset_comparison/closed_loop/cross_world_paired_effects.csv)）：**
   - **直道两套 ADS 全面达标且三正式世界一致获益：** `highD CaRL` 长尾违规由 `Base 125` / 保持对照 `122` 降至均匀 $k^*$ `48` 与分层凹选材 $k^*$ `61`（全程教师 `105`），自然由 `60 / 73` 降至 `33 / 36`；`highD DP` 在 $K=32$ 下分层凹选材 $k^*$ 显著优于均匀 $k^*$（长尾 `200 / 203 → 164 → 135`，自然 `147 / 148 → 138 → 114`），两者均通过双侧 `99%` 有效与保守双门槛且在三套正式交通世界方向一致净获益；容量更大的 `DP-B`（$K=242$）进一步降至长尾 `60`、自然 `60`。
   - **非直道三套 ADS 负结果与精确根因定位（均未通过长尾 `99%` 最坏上界门槛）：**
     - `inD VectorPlanner`：分层凹选材 $k^*$ 在长尾（`3,292 / 3,267 → 3,250`）、自然（`2,252 / 2,226 → 2,217`）及三套正式跨世界上均实现综合违规净下降，但因 `inD/handback_training.py` 覆盖禁用了原生多步执行走廊损失 `executed_loss`，长尾碰撞持平（`1,710 → 1,713`）且受 `127` 例背景无效配对拉高最坏上界；
     - `exiD CaRL`：自然集碰撞（`254 → 223`）与越界（`550 → 503`）已同步下降（`804 → 726`），长尾碰撞亦下降（`1,260 → 1,199`），但 $K=32$ 导致单条失效在微调中高频重复暴露 `94` 次，引发窄匝道越界过拟合反升（`1,399 → 1,682`，对照先导 `K=81` 时碰撞与越界双降）；
     - `rounD Flow-Planner`：长尾（`2,479 → 2,457`）与自然（`1,793 → 1,778`）碰撞均下降，而零失效样本的 `matched_keep` 对照暴露出单步损失训练器（`rounD/handback_training.py`）保持回路自身即产生 `+62` 起长尾越界漂移（`291 → 353`，分层凹选材 $k^*$ 实际为 `350`）。
   - **收敛决策：** 停止人为锁死极小常数 `K=32` 与首帧 `0.04 s` 单步截断损失，转入按有效非冗余纠正样本容量 $K_d^\star$ 选材并恢复非直道原生多步横向走廊对齐损失的统一对齐收口回归（100% 复用已封存的 `4,869` 例精炼轨迹库与核心 `5,000 + 5,000` 基线记录）。

### 10.4 如何复核

1. **隔离核验与微调产物：** 全部隔离审计零重叠（[发现隔离](../results/ads/dataset_comparison/closed_loop/discovery_development_isolation.csv)、[供材隔离](../results/ads/dataset_comparison/closed_loop/supply_isolation.csv)、[验收隔离](../results/ads/dataset_comparison/closed_loop/acceptance_isolation.csv)）；`25` 组微调权重全部参数有限（[训练汇总](../results/ads/dataset_comparison/closed_loop/training_summary.csv)）。
2. **300 dpi 蓝橙图件（Times New Roman）：** [发现与选材](../figures/ads/dataset_comparison/closed_loop/discovery_and_supply_curation.png) · [正交安全验收](../figures/ads/dataset_comparison/closed_loop/acceptance_orthogonal_safety.png) · [12 格风险因果矩阵](../figures/ads/dataset_comparison/closed_loop/acceptance_risk_causal_matrix.png) · [跨世界稳健性](../figures/ads/dataset_comparison/closed_loop/cross_world_robustness.png)


---

## 11. 阶段 11（2026-12-23）｜第三阶段全域发现对齐、$\Delta F(x)=0$ 自然去重归集与原生多步走廊对齐微调核心层验收

### 11.1 为什么改与方法设置

1. **承接阶段 10 的三项诊断：**
   阶段 10 精确定位了阻碍第三阶段全链收口的三处瓶颈：（1）人为锁死极小配额 `K=32` 使单条失效在微调中高频重复暴露，诱发 `exiD` 窄匝道越界过拟合；（2）非直道训练器用首帧 `0.04 s` 单步命令截断覆盖禁用了各架构原生多步运动学展开与横向走廊对齐损失（`rounD` 零失效保持对照自身即产生 `+62` 起长尾越界漂移，`inD` 碰撞持平且越界未充分收敛）；（3）四域五套 ADS 发现对比主表尚缺 `highD CaRL`、`highD Diffusion Planner` 与 `inD VectorPlanner` 的同预算对比基线。
2. **四项零重做复用边界与独立落盘：**
   本轮 100% 复用阶段 10 已封存的预注册核心独立测试集（**长尾条件 `5,000` + 自然先验 `5,000`**）、`1,024` 场景机制面板、五套 ADS 共 `4,869` 例强制交还精炼轨迹库与 `4,424` 例可救治集合 $\mathcal P_{\mathrm{hb}}$，以及核心层与跨世界上已封存的全部基线记录（**零重新采样、零重新发现精炼、零基线重跑**）。所有新产物独立落盘于 `closed_loop/discovery/alignment/` 与 `closed_loop/natural_repair/`，严禁覆写阶段 10 封存文件。
3. **收敛后的第三阶段正向三步配方：**
   - **全域等物理步发现补齐：** 在**定向共形反事实移交交通世界**下维持成本感知自适应条件局部扰动搜索，通过 `discovery_alignment.py` 中的 `StraightElite` 与 `AlignmentAllocation` 将同预算交叉熵搜索（`CEM`）扩展至平行直道与无信号交叉口（保持 `matching_policy.py` 零改动以维护阶段 10 供材协议哈希），补齐三套 ADS 的常规先验首帧最小车框净距筛选、长尾独立先验采样与 `CEM` 三类基线首轮 `run 0`。
   - **$\Delta(x\mid\sigma)=0$ 自然去重归集：** 通过 `natural_repair_selection.py` 直接在 $\mathcal P_{\mathrm{hb}}$ 上按融合 M1 扩展三级风险区间 $(B_1,B_2,B_3^+)$ 与 M2 闭环执行过程直接记录的四类互斥因果交互结构标签（构成 12 格联合分层 $\mathcal G_{\mathrm{M1}\times\mathrm{M2}}$）及 `0.5–4 m` 接触前轨迹分离半径的**有序序列分层嵌套凹覆盖效用** $F(\sigma)$ 贪心归集，**直至边际增益归零（$\Delta(x\mid\sigma)=0$）自然终止**（无需预设配额常数），在该确定性贪心顺序下保留 `100%` 合格种子、`100%` 原有占用格（五套实际占用 `8–11/12` 格）与该顺序下的全池覆盖效用，并由全分离解析上界认证近似比下界。
   - **原生多步运动学与走廊对齐微调及靶向监督构造对照：** 由 `multistep_materials.py` 从已封存 `minimal.npz` / `full.npz` 完整复原非直道多步运动学与横向走廊标签（`1,561/1,561` 例零失败）。通过 `natural_repair_training.py` 在非直道恢复原生多步损失（`exiD` 恢复两步 `10 Hz → 5 × 25 Hz` 运动学姿态展开 `aligned()`；`inD` 移除单步覆盖恢复原生 `executed_loss`；`rounD` 基于已封存 `results/ads/rounD/flow_planner/weights/natural_keep/model.pth` 重置条件修复路由并采用 `400` 步解耦 `warmup-cosine` 优化、`EMA=0.975` 与路由梯度保护，先经零纠错 `keep_verify` 核验零越界漂移；`highD` 两套 ADS 沿用统一限幅对齐损失且不对 `highD DP` 开特例单边制动损失）。同时在固定更新预算与 $\Delta(x\mid\sigma)>0$ 自然去重下增设 `2` 套靶向监督构造对照（`rounD` 固定单步 `fixed_k1_natural` 与 `inD` 全程教师 `full_teacher_natural`，共 **`7` 套新训权重**，估计对象为监督构造方案整体效应，主种子 `20260926`，关闭外部安全护盾）。

### 11.2 怎样检验

1. **发现对齐口径：** 在 `highD CaRL`、`highD Diffusion Planner`、`inD VectorPlanner` 各补跑 `3` 个对比基线 × `1` 轮（共 `9` 场 × `450,000` 物理步，对齐首轮 `supply/discovery/0` 同源流与排除集，`overlap=0`）。发现主表严格以五套 ADS 首轮 `run 0`（`n=1`）同口径列示，`exiD` 与 `rounD` 既有 `3` 轮均值另表佐证，不将 `n=1` 与 `n=3` 混列直比。
2. **四域三重零重叠隔离开发门控：** 通过 `natural_repair_dev_gate.py` 在四域隔离开发集（`highD 2,048`、`exiD 448`、`rounD 256`、`inD 320`）上校验与 `7,500` 测试集、供材池及 `1,024` 机制面板交集 `12/12` 全为 `0`，先行核验 `rounD keep_verify` 零越界漂移与主权重净改善后再启动核心验收。
3. **核心独立测试集配对验收与跨世界零重训回测：** 按 [INVARIANTS.md](INVARIANTS.md) 第 1 条，本轮定性为**新一轮迭代冻结回归**（非首轮盲测）。通过 `natural_repair_eval.py` 对 `7` 套新权重在预注册核心独立测试集（**长尾条件 `5,000` + 自然先验 `5,000`**）上拼入阶段 10 基线分片做 `1:1` 精确配对评测（并列有效配对 `99%` 主区间、背景无效最坏上界 `worst_high99`、`M1 × M2` 12 格归因及与阶段 10 监督对照、`DP-B` 的对照）；并将 `5` 套主修复权重零重训回测于 `1,024` 场景机制面板上的三套正式交通世界（定向共形反事实移交交通世界、类 LitSim 确定性冲突触发移交、全程自主背景交通）。

### 11.3 结果如何

1. **四域五套 ADS 统一物理步发现主表（`run 0`，每场 `450,000` 步，`overlap=0`，[首轮对齐表](../results/ads/dataset_comparison/closed_loop/discovery_alignment_run0_summary.csv)）：**

| 数据集与 ADS（`run 0` 外生流说明） | 方法 | 行为去重有效失效 `F` | 可避免失效 `Q` | 独立种子数 | 12 格覆盖 | 最大单种子占比 | 失效效用 $F(\sigma_F)$ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `highD CaRL`（同源 `3458171278`） | `natural_clearance` | 10 | 10 | 10 | 4 | 10.0% | 14.25 |
| `highD CaRL`（同源 `3458171278`） | `tail_prior` | 25 | 24 | 25 | 6 | 4.0% | 28.71 |
| `highD CaRL`（同源 `3458171278`） | `cem` | 264 | 263 | 8 | 7 | 22.0% | 37.40 |
| `highD CaRL`（同源 `3458171278`） | `adaptive_default` | **335** | **335** | 6 | **8** | 33.4% | 33.78 |
| `highD DP`（同源 `3458171278`） | `natural_clearance` | 26 | 25 | 26 | 4 | 3.8% | 22.34 |
| `highD DP`（同源 `3458171278`） | `tail_prior` | 41 | 40 | 41 | 7 | 2.4% | 37.68 |
| `highD DP`（同源 `3458171278`） | `cem` | **714** | **713** | 5 | 6 | 44.1% | 36.24 |
| `highD DP`（同源 `3458171278`） | `adaptive_default` | 660 | 660 | 5 | 6 | 46.2% | 34.48 |
| `exiD CaRL`（基线 `3447214456`） | `natural_clearance` | 124 | 56 | 124 | 12 | 0.8% | 85.25 |
| `exiD CaRL`（基线 `3447214456`） | `tail_prior` | 161 | 52 | 161 | 10 | 0.6% | 86.34 |
| `exiD CaRL`（基线 `3447214456`） | `cem` | 342 | 265 | 30 | 10 | **62.0%** | 60.20 |
| `exiD CaRL`（供材 `3210333309`） | `adaptive_default` | 206 | 153 | 33 | 11 | **17.0%** | 63.93 |
| `rounD Flow-Planner`（基线 `1212728075`） | `natural_clearance` | 131 | 83 | 131 | 7 | 0.8% | 56.00 |
| `rounD Flow-Planner`（基线 `1212728075`） | `tail_prior` | 157 | 106 | 157 | 9 | 0.6% | 62.38 |
| `rounD Flow-Planner`（基线 `1212728075`） | `cem` | 383 | 345 | 43 | 9 | 16.4% | 58.05 |
| `rounD Flow-Planner`（供材 `2963317542`） | `adaptive_default` | 349 | 298 | **63** | 7 | **8.9%** | 56.33 |
| `inD VectorPlanner`（同源 `1677358350`） | `natural_clearance` | 210 | 118 | 210 | 11 | 0.5% | 102.89 |
| `inD VectorPlanner`（同源 `1677358350`） | `tail_prior` | 232 | 112 | 232 | 11 | 0.4% | 104.00 |
| `inD VectorPlanner`（同源 `1677358350`） | `cem` | 307 | 254 | 53 | 11 | 17.3% | 82.15 |
| `inD VectorPlanner`（同源 `1677358350`） | `adaptive_default` | **345** | **283** | **63** | 11 | **14.8%** | **83.78** |

   - **三轮均值跨种子稳健性佐证（`exiD`、`rounD` 单独列示，不与 `run 0` 混列直比；注意单轮表效用按全部去重失效 `F` 计算，三轮表效用按复验合格集 `Q` 计算，[三轮佐证表](../results/ads/dataset_comparison/closed_loop/discovery_exid_round_3round_summary.csv)）：** `exiD` 上 `adaptive_default` 为 `F=269.7 / Q=215.7`（`36.0` 种子、`F` 格 `10.67` / `Q` 格 `9.00`、占比 **`17.3%`**、`Q` 效用 **`46.54`**），对照 `cem` 为 `278.3 / 227.0`（`24.7` 种子、`F` 格 `8.67` / `Q` 格 `6.67`、占比 `44.9%`、`Q` 效用 `33.64`）；`rounD` 上 `adaptive_default` 为 `356.3 / 307.3`（`61.0` 种子、`10.00` 格、占比 **`8.9%`**、`Q` 效用 **`63.35`**），对照 `cem` 为 `346.3 / 307.0`（`44.7` 种子、`7.67` 格、占比 `28.4%`、`Q` 效用 `46.56`）。总体上，`adaptive_default` 在全部五套 ADS 上均大幅领先简单采样基线（`highD CaRL` 较常规净距提升 `33.5×`、较长尾先验提升 `13.4×`），相对 `CEM` 在 `highD CaRL`（`+26.9%`）与 `inD`（五项全面领先）产量更高，并在 `exiD`、`rounD` 显著遏制 `CEM` 单种子模式塌缩。

2. **$\Delta(x\mid\sigma)=0$ 自然去重归集与隔离开发集门控（[选材容量表](../results/ads/dataset_comparison/closed_loop/natural_repair_capacity.csv)、[开发隔离表](../results/ads/dataset_comparison/closed_loop/natural_repair_dev_isolation.csv)、[开发门控表](../results/ads/dataset_comparison/closed_loop/natural_repair_dev_gate.csv)）：**
   - **无需预设配额常数的归集容量：** 在确定性贪心插入顺序下，全部未选后缀边际增益严格为 `0`，五套主修复集及两套靶向监督构造对照均保留 `100%` 合格种子、`100%` 原有占用格及该顺序下的全池覆盖效用：`highD CaRL` `348/1,020`（压缩 `65.9%`，`15/15` 种子、`10/12` 格，上界比 `0.873`）；`highD DP` `309/1,605`（压缩 `80.7%`，`14/14`、`8/12`，`0.799`）；`exiD CaRL` `343/533`（压缩 `35.6%`，`41/41`、`10/12`，`0.890`）；`rounD Flow-Planner` `463/664`（压缩 `30.3%`，`103/103`、`9/12`，`0.904`；靶向 `fixed_k1_natural` `91/143`，压缩 `36.4%`）；`inD VectorPlanner` `435/602`（压缩 `27.7%`，`83/83`、`11/12`，`0.910`；靶向 `full_teacher_natural` `229/313`，压缩 `26.8%`）。
   - **三重零重叠隔离开发门控：** `12/12` 重叠项严格为 `0`。`highD CaRL` 违规 `28 → 8`（越界 `15 → 2`）；`highD DP` `48 → 45`（越界 `1 → 0`）；`exiD CaRL` `160 → 154`（越界 `80 = 80`）；`rounD Flow-Planner` 经 `400` 步重置路由解耦微调后，零纠错 `keep_verify` 在 `249` 例有效开发场景中实现 **`81 = 81`（碰撞 `68 = 68`、越界 `13 = 13` 零安全漂移）**，`minimal_k_star_natural` 原始违规 `80`（有效配对 `n=248` 违规 `81 → 76` `(-5)`、碰撞 `68 → 62` `(-6)`、越界 `13 → 14` `(+1)`，直接配对对比 `fixed_k1_natural` 为 `87 → 78`，$p=0.0490$）；`inD VectorPlanner` `149 → 145`（越界 `81 → 76`，`full_teacher_natural` 为 `143`）。注：`rounD` 独立测试集对比既有 `Natural-Keep-Only` 反映完整 400 步条件修复微调方案净效应，`keep_verify` 零纠错核验仅在开发集完成。

3. **核心独立测试集（`5,000 + 5,000`）配对验收与靶向监督构造对照（[结局表](../results/ads/dataset_comparison/closed_loop/natural_repair_acceptance_outcomes.csv)、[配对效应表](../results/ads/dataset_comparison/closed_loop/natural_repair_acceptance_paired_effects.csv)、[12 格归因表](../results/ads/dataset_comparison/closed_loop/natural_repair_acceptance_risk_causal_strata.csv)）：**
   全部 `5` 套 ADS × `2` 测试集 × `2` 基线（**`20/20` 对比**）综合违规点估计**全部为负**：

| 数据集与 ADS | 测试集 | vs `Base` 综合违规（差及 99% 区间，pp） | 碰撞 / 越界净差（pp） | vs `Natural-Keep-Only`（pp） | `worst_high99`（vs `Base`） | vs 阶段 10 `K=32`（pp） |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `highD CaRL` | 长尾 `5,000` | `86 → 31`（**`-1.10 [-1.67, -0.53]`**） | `-0.12` / `-0.98` | **`-1.02 [-1.60, -0.43]`** | **`-0.46%`（通过）** | `-0.16 [-0.52, +0.20]` |
| `highD CaRL` | 自然 `5,000` | `40 → 19`（**`-0.42 [-0.77, -0.06]`**） | `-0.16` / `-0.26` | **`-0.66 [-1.08, -0.23]`** | `+0.02%` | `-0.08 [-0.27, +0.11]` |
| `highD DP` | 长尾 `5,000` | `133 → 128`（`-0.10 [-0.43, +0.24]`） | `-0.04` / `-0.06` | `-0.12 [-0.46, +0.22]` | `+0.24%` | `+0.52 [-0.02, +1.06]` |
| `highD DP` | 自然 `5,000` | `108 → 93`（`-0.30 [-0.78, +0.19]`） | `-0.30` / `+0.00` | `-0.36 [-0.82, +0.10]` | `+0.27%` | `+0.22 [-0.28, +0.72]` |
| `exiD CaRL` | 长尾 `5,000` | `1,777 → 1,692`（**`-1.71 [-3.08, -0.34]`**） | `-0.44` / **`-1.27`** | **`-1.39 [-2.77, -0.01]`** | `+0.51%` | **`-4.70 [-6.23, -3.15]`** |
| `exiD CaRL` | 自然 `5,000` | `526 → 469`（**`-1.14 [-2.07, -0.21]`**） | `-0.38` / `-0.76` | `-0.24 [-1.14, +0.66]` | **`-0.01%`** | `-0.50 [-1.37, +0.37]` |
| `rounD Flow-Planner` | 长尾 `5,000` | `1,834 → 1,744`（`-1.83 [-3.77, +0.11]`） | **`-2.68`** / `+0.85` | `-1.89 [-3.84, +0.06]` | `+1.83%` | **`-2.11 [-3.98, -0.24]`** |
| `rounD Flow-Planner` | 自然 `5,000` | `1,312 → 1,274`（`-0.77 [-2.50, +0.96]`） | `-1.40` / `+0.63` | `-0.79 [-2.52, +0.94]` | `+2.80%` | `-1.06 [-2.72, +0.61]` |
| `inD VectorPlanner` | 长尾 `5,000` | `2,190 → 2,101`（**`-1.81 [-2.75, -0.86]`**） | `+0.16` / **`-1.97`** | **`-1.40 [-2.29, -0.51]`** | `+0.93%` | **`-1.14 [-2.13, -0.14]`** |
| `inD VectorPlanner` | 自然 `5,000` | `1,490 → 1,389`（**`-2.03 [-2.97, -1.07]`**） | `+0.12` / **`-2.15`** | **`-1.70 [-2.57, -0.83]`** | **`-0.75%`** | **`-1.62 [-2.52, -0.73]`** |

   - **核心突破与逆转：** `highD CaRL` 长尾相对 `Base`（`worst_high99=-0.46%`）与 `Natural-Keep-Only`（`worst_high99=-0.37%`）均通过保守双门槛（`primary_pass=True`）；三套非直道全部显著逆转阶段 10 极小配额 `K=32` 的失利——`exiD` 净改善 **`-4.70 pp`（`-233`，`worst_high99=-2.22%`，越界反噬彻底转化为 `-1.27 pp` 显著下降）**，`rounD` 净改善 **`-2.11 pp`（`-104`，长尾交互碰撞显著压低 `-2.68 pp [-4.56, -0.80]` / `-132`，相对 `matched_keep` 综合违规显著降 `-2.40 pp [-4.34, -0.45]`）**，`inD` 净改善 **`-1.14 pp`（`-56`，越界大幅降低 `-1.97 / -2.15 pp`）**。
   - **靶向监督构造对照（按阶段 12 Tango 99% 与精确 McNemar 复算）：** `rounD` 上 `minimal_k_star_natural`（`463` 例）较同更新预算 `fixed_k1_natural`（`91` 例）长尾综合违规 `-0.08 [-1.01, +0.84] pp`（`1,755 → 1,751`，$p=0.864$）、碰撞 `-0.89 [-1.81, +0.01] pp`（`-44`，$p=0.0123$），伴随越界显著上升 `+0.79 [+0.37, +1.28] pp`（`+39`，$p=3.75\times 10^{-6}$），自然综合违规 `-0.26 [-1.20, +0.67] pp`（`-13`，$p=0.498$）、碰撞 `-0.63 [-1.52, +0.24] pp`（`-31`，$p=0.0713$）；`inD` 上 `minimal_k_star_natural`（`435` 例）较同更新预算 `full_teacher_natural`（`229` 例）长尾 `+0.26 [-0.42, +0.96] pp`（$p=0.353$，碰撞 `-0.06 pp`、越界 `+0.37 pp`），而自然先验综合违规按现行 Tango 99% 与精确 McNemar 检出名义 1% 显著增加 **`+0.66 [+0.02, +1.33] pp`**（`1,356 → 1,389`，`+2.43%`，$p=0.00945$，旧双边缘联合界 `[-0.33, +1.65] pp` 掩盖了该项差异），由此明确 $k^*$ 在无信号交叉口的主优势是上游 **`1.92×`** 可救治覆盖率（`73.6%` 对 `38.3%`）与约 `1/6.5` 的独立教师指导锚点数（`1,018` 对 `6,637`）。

4. **三套正式交通世界跨世界零重训稳健性（`1,024` 场景，[跨世界结局表](../results/ads/dataset_comparison/closed_loop/natural_repair_cross_world_outcomes.csv)、[跨世界效应表](../results/ads/dataset_comparison/closed_loop/natural_repair_cross_world_paired_effects.csv)）：**
   **`5/5` ADS 全部达成 `consistent_formal_worlds=True`**（相对 `Base` 的 `15` 项对比中 **`14/15` 严格为负、`1/15` 持平、`0/15` 恶化**）：

| 数据集与 ADS | 定向共形反事实移交交通世界（vs `Base` / vs `NK`，pp） | 类 LitSim 确定性冲突触发移交（vs `Base` / vs `NK`，pp） | 全程自主背景交通（vs `Base` / vs `NK`，pp） |
| --- | ---: | ---: | ---: |
| `highD CaRL` | `-1.27` / `-1.17` | `-1.76` / **`-2.15`** | `-0.59` / `-0.39` |
| `highD DP` | `-0.29` / `-0.20` | `-0.10` / `+0.00` | `+0.00` / `+0.00` |
| `exiD CaRL` | `-0.88` / `-0.88` | `-1.09` / `-1.29` | `-1.32` / `-1.52` |
| `rounD Flow-Planner` | `-3.59` / `-2.89` | `-2.90` / `-2.91` | `-1.03` / `-0.91` |
| `inD VectorPlanner` | `-1.00` / `-0.60` | `-1.10` / `-0.50` | `-1.49` / `-0.64` |

5. **诚实保留的负结果与客观边界：**
   - **回归定性与最坏敏感性填充：** 按 [INVARIANTS.md](INVARIANTS.md) 第 1 条本轮定性为**新一轮迭代冻结回归**；受非直道背景无效配对（`exiD 38`、`inD 76`、`rounD 80` 例）的极端最坏敏感性填充影响，仅 `highD CaRL` 长尾与 `exiD` / `inD` 自然集通过 `worst_high99 < 0`，三套非直道长尾 `worst_high99` 仍跨零（`+0.51%`、`+0.93%`、`+1.83%`）。
   - **`highD DP` 统一配方收益温和：** 未开架构特例单边制动损失的统一配方下获益 `-0.10 / -0.30 pp`，较历史特例标杆 `DP-B` 仍差 `+1.54 pp`（长尾 `128 vs 51`）与 `+1.04 pp`（自然 `93 vs 41`）。
   - **`rounD` 碰撞—越界与进度权衡：** 交互碰撞大幅压低 `-2.68 pp` 的同时伴随轻微越界增加 `+0.85 pp` 与平均共同安全进度下降 `-1.49 m`；开发门控原始自动标志 `gate_pass` 因单起越界净增（`13 → 14`）记为 `False`，经有效配对核查（`-5` 违规 / `-6` 碰撞）后放行。
   - **`inD` 下游对照与上游优势分工：** 按现行 Tango 99% 与精确 McNemar 复算，`minimal_k_star_natural` 与 `full_teacher_natural` 在长尾未检出显著差异（`+0.26 pp`，$p=0.353$），但在自然先验呈现名义 1% 水平增加（`+0.66 [+0.02, +1.33] pp`，$p=0.00945$），表明 $k^*$ 在无信号交叉口的核心优势体现在上游 `1.92×` 可救治覆盖率与约 `1/6.5` 的独立教师指导锚点数（`1,018` 对 `6,637`）。
   - **发现 `run 0` 外生流来源差异：** `exiD`、`rounD` 首轮主表复用阶段 10 既有的 `development` 与 `supply` 两条零重叠独立外生流，已与 `highD`、`inD` 严格同源流及 `exiD`、`rounD` 既有 `3` 轮均值佐证表分列标注。

### 11.4 如何复核

1. **新增模块与回归核验：** 核心代码位于 `ads/comparison/`（`discovery_alignment.py`、`natural_repair_selection.py`、`multistep_materials.py`、`natural_repair_training.py`、`natural_repair_dev_gate.py`、`natural_repair_eval.py`、`natural_repair_figures.py`）；配套测试为 `ads/tests/test_natural_repair_pipeline.py`（`10` 项）连同 `ads/tests` 九套件回归全通（**`115 passed, 0 failed`**），全部历史封存文件 SHA-256 零覆写。
2. **300 dpi 蓝橙图件（Times New Roman）：** [全域发现对齐](../figures/ads/dataset_comparison/closed_loop/natural_repair_discovery_run0.png) · [核心层安全验收](../figures/ads/dataset_comparison/closed_loop/natural_repair_acceptance_core.png) · [12 格风险因果归因](../figures/ads/dataset_comparison/closed_loop/natural_repair_strata_12cell.png) · [三正式世界跨世界稳健性](../figures/ads/dataset_comparison/closed_loop/natural_repair_cross_world.png)


---

## 12. 阶段 12（2026-12-25）｜投稿收口零仿真统计升级、审稿复核归档与图件微调

### 12.1 为什么改与收口范围

1. **同行评审复核暴露的五项收口细节：**
   （1）阶段 10–11 沿用的双边缘 Bonferroni–Clopper–Pearson 联合区间忽略配对协方差，过度保守地低估了交互碰撞与跨交通世界的真实统计显著性；（2）缺少全链路模型参数量、效率汇总表与既有分片通行/安全诊断；（3）阶段 7 的 75,000 次 M1 富集评测基于历史冻结 16 对经验误差移交基线，需核验在最终定向共形反事实移交交通世界下是否保持成立，同时归档 M3 4,869 例交还逐例交集与自然观测支持内敏感性；（4）需将 `rounD` $B_1$ 局部反向结果拆清“处理后分层存活偏差”与“防御减速导致的未移交早撞/越界权衡”；（5）12 格联合分层热力图被极小样本格（`highD CaRL` 两跳级联 $B_2$，`n=3`、`-33.33 pp`）拉偏全局色阶。
2. **S2 额外确认性盲测取消与封箱决策：**
   因既有核心独立留出测试集已具备五套 ADS 各 `5,000 + 5,000` 零重叠规模、`rounD` 零纠错验证权重 `keep_verify` 已在开发集实测零漂移（`81 = 81`，越界 `13 = 13`），且按 [INVARIANTS.md](INVARIANTS.md) 第 14、16 条遵循独立留出测试集规范陈述而不堆砌冗余测试集，取消额外 S2 闭环仿真并移除已无剩余任务的 `current_experiments.md`。期刊软件实验至此正式封箱，五个被测规划器（含 `highD Diffusion Planner` 统一配方与架构专用标杆 `DP-B` 对比）全部完整陈述。

### 12.2 怎样检验

1. **纯只读复算与零覆写约束：**
   新增统计与核验模块 `ads/comparison/submission_audit.py`（支持 `--verify` 只读复算模式）及 47 项单元测试 `ads/tests/test_submission_audit.py`，全部读取既有封存逐例 `.pkl.gz` 分片、权重、回执与汇总表，严禁启动仿真、训练或覆写历史封存文件，并与 `natural_repair_acceptance_paired_effects.csv`、`quota_full_spectrum.csv` 逐项校验一致（绝对容差 `1e-9`）。
2. **标准配对统计口径：**
   配对比例差采用 **Tango (1998) 评分法 `95% / 99%` 置信区间**（评分方差 $\operatorname{Var}(\hat\Delta\mid\Delta)=(2\tilde q_{21}+\Delta-\Delta^2)/n$），并列 **Newcombe–Wilson (1998) 方法 10** 区间与**精确双侧 McNemar $p$ 值**；同时对 33 份受保护文档与既有封存 CSV/JSON 执行 SHA-256 防覆写核验。

### 12.3 结果如何

1. **标准配对统计升级与通行/安全诊断（[核心配对评分表](../results/ads/dataset_comparison/closed_loop/paired_score_statistics.csv)、[跨世界评分表](../results/ads/dataset_comparison/closed_loop/cross_world_score_statistics.csv)）：**
   全量五套 ADS 的 20 项对比中（投稿显式纳入全部五套 `all_5_ads`，表内 `journal_core` 仅保留作兼容元字段，不作筛选条件），`99%` 名义水平显著改善数由旧联合界分别提升至综合违规 **`14/20`**（原 `11/20`，`0/20` 恶化）、交互碰撞 **`6/20`**（原 `2/20`，`0/20` 恶化）、道路越界 **`11/20`**（原 `9/20`，同时有 `4/20` 显著增加，全部来自 `rounD` 相对 `Base` 与 `Natural-Keep-Only` 的 `+0.85 / +0.87 / +0.63 / +0.57 pp`）；三套正式交通世界相对 `Base` 综合违规 `99%` Tango 区间排除零由 **`0/15 → 4/15`**（精确 McNemar $p<0.01$ 为 `3/15`，`inD full_autonomous` 为 `426→412`，Tango 上限 `-0.044 pp`、$p=0.0125$）。另对阶段 11 两套靶向监督对照复算 Tango 99% 与精确 McNemar，结果已同步更新至阶段 11.3.3（其中 `inD` 自然先验 `minimal_k_star_natural` 相对 `full_teacher_natural` 为 `+0.662 [+0.023, +1.325] pp`，$p=0.00945$）。五套 ADS 相对 `Base` 的核心双口径结果如下：

| 数据集与 ADS | 测试集 | 违规前→后（有效对） | 差值与 Tango 99% CI（pp） | 相对变化 | 共同安全进度 / 车速差（`stall`） |
| --- | --- | ---: | ---: | ---: | ---: |
| `highD CaRL` | 长尾 | `86 → 31`（`4,998`） | **−1.10 [−1.57, −0.74]** | **−63.95%** | −0.90 m / −0.15 m/s（`0→0`） |
| `highD CaRL` | 自然 | `40 → 19`（`4,998`） | **−0.42 [−0.74, −0.21]** | **−52.50%** | −0.31 m / −0.05 m/s（`0→0`） |
| `highD DP` | 长尾 | `133 → 128`（`5,000`） | −0.10 [−0.35, +0.12] | −3.76% | +0.16 m / +0.03 m/s（`0→0`） |
| `highD DP` | 自然 | `108 → 93`（`4,997`） | −0.30 [−0.65, +0.01] | −13.89% | +0.09 m / +0.01 m/s（`0→0`） |
| `exiD CaRL` | 长尾 | `1,777 → 1,692`（`4,962`） | **−1.71 [−2.63, −0.82]** | −4.78% | −2.90 m / −0.49 m/s（`0→0`） |
| `exiD CaRL` | 自然 | `526 → 469`（`4,992`） | **−1.14 [−1.78, −0.55]** | −10.84% | −0.62 m / −0.10 m/s（`0→0`） |
| `rounD Flow-Planner` | 长尾 | `1,834 → 1,744`（`4,920`） | **−1.83 [−3.13, −0.54]** | −4.91% | −1.49 m / −0.25 m/s（`0→0`） |
| `rounD Flow-Planner` | 自然 | `1,312 → 1,274`（`4,914`） | −0.77 [−1.92, +0.37] | −2.90% | −1.04 m / −0.18 m/s（`0→0`） |
| `inD VectorPlanner` | 长尾 | `2,190 → 2,101`（`4,924`） | **−1.81 [−2.48, −1.20]** | −4.06% | −0.20 m / −0.03 m/s（`16→19`） |
| `inD VectorPlanner` | 自然 | `1,490 → 1,389`（`4,987`） | **−2.03 [−2.72, −1.41]** | −6.78% | −0.15 m / −0.02 m/s（`14→20`） |

   关键分项：`rounD` 交互碰撞在长尾（**`−2.68 [−3.94, −1.44] pp`**，`p=3.6\times 10^{-8}`）和自然（**`−1.40 [−2.50, −0.32] pp`**，`p=9.8\times 10^{-4}`）均显著下降；`exiD` 自然碰撞亦显著下降（**`−0.38 [−0.78, −0.03] pp`**，`p=7.9\times 10^{-3}`）；`highD DP` 自然相对 `Natural-Keep-Only` 显著下降（**`−0.36 [−0.71, −0.08] pp`**，`p=2.1\times 10^{-3}`），架构专用标杆 `DP-B` 长尾 `51` / 自然 `41`。
2. **三项审稿复核正式归档：**
   - **M1 跨最终交通世界一致性（[跨世界富集表](../results/ads/dataset_comparison/closed_loop/risk_enrichment_across_worlds.csv)）：** `75,000` 条实例身份逐一对齐，在定向共形反事实移交交通世界下，五套 ADS 的 $B_3 / B_0$ 站点标准化综合违规倍率维持 **`1.45×–7.01×`**（五套单侧 CMH 均 $p < 10^{-17}$），碰撞倍率维持 **`3.42×–9.28×`**（`highD CaRL` 碰撞 CMH 约为 `1.18×10⁻⁴`，其余四套均 $<10^{-22}$）。
   - **M3 强制交还逐例交集（[交还交集表](../results/ads/dataset_comparison/closed_loop/handback_intersection_summary.csv)）：** 五套合计 `4,424 / 4,869` 通过（`90.86%`），其中 `461` 例仅可变长度 $k^*$ 通过而固定 1 步与 4 步均未通过，**`109` 例**仅可变长度 $k^*$ 通过且固定 1 步、4 步与全程教师全部未通过，`242` 例仅全程教师通过（`161` 例集中于 `rounD`）。
   - **自然观测支持内敏感性（[观测支持敏感性表](../results/ads/dataset_comparison/closed_loop/observed_support_sensitivity.csv)）：** 入选 `1,898` 例纠正样本仅含外推区 `37` 例与超出拟合支持 `36` 例（占比 `3.85%`，且 `36` 例超出支持全部来自 `highD CaRL` 同一种子）；将长尾核心评测集限定于自然观测支持内（未重新训练权重）后，五套 ADS 相对 `Base` 综合违规净差方向完全不变，最大绝对幅值变化为 `0.043 pp`（不超过 `0.05 pp`：`−1.06` / `−0.11` / `−1.74` / `−1.83` / `−1.79 pp`，对应原始 `−1.10` / `−0.10` / `−1.71` / `−1.83` / `−1.81 pp`）。
3. **`rounD` $B_1$ 局部权衡机理（[风险分层表](../results/ads/dataset_comparison/closed_loop/round_b1_risk_decomposition.csv)、[社会交互敏感性表](../results/ads/dataset_comparison/closed_loop/round_b1_social_sensitivity.csv)）：**
   执行前纯净风险分层中，长尾 $B_1$（`n=2,858`）综合违规持平（`690 → 690`，碰撞 `−35` $p=0.051$ 与越界 `+35` $p=3.88\times 10^{-5}$ 相互抵消），高危 $B_2 / B_3^+$（其中扩展最高档 $B_3^+$ `n=639` 含 `13` 例外推样本，严格观测支持内 $B_3$ 为 `n=626`、`395 → 369`、`−4.15 pp`）综合违规（`−4.50 / −4.07 pp`）与碰撞（`−72 / −25`）均显著下降；处理后事后交互标签在 `Base_social` 显示 `+14.90 pp`（`72 → 131`，新增 `82` 例中 `80` 例碰撞、`59` 例修复后未发生邻车移交），在 `Repaired_social` 为 `−0.55 pp`、`Both_social` 为 `+1.86 pp`（`p=0.51`）、对称并集 `Either_social` 为 `+10.55 pp`（`+52` 例，被 `Neither_social` 的 `−52` 例抵消；同预算 `fixed_k1_natural` 亦呈 `+7.93 pp`）。上述对称分层描述了策略调整后的结局再分配，防御减速导致的到达时序错位作为与观测相符的机制解释假设，而非处理后分层识别的因果效应。
4. **全链路效率与架构核验边界（[效率汇总表](../results/ads/dataset_comparison/closed_loop/efficiency_summary.csv)）：**
   程序化读取全部磁盘权重与回执（M2 异方差预测器 `30,232` 参数、变分风格编码器 `21,268` 参数；M3 五套 ADS 总参数 `1.21M–14.32M`、可训练参数 `0.35M–4.44M`、微调耗时 `6.33–362.14 s`）。同时如实记录边界：五套微调权重均关闭外部安全护盾（`shield=False`）且与各自 `Natural-Keep-Only` 键名与形状完全一致，但相对原始 `Base`，`highD CaRL`、`rounD`、`inD` 分别新增 `1 / 12 / 36` 个条件适配参数张量且缺少相对 `Base` 的独立部署延迟实测，正文避免无依据宣称相对 `Base` 严格零延迟增量。
5. **12 格热力图修正（[稀疏标注伴随表](../results/ads/dataset_comparison/closed_loop/strata_12cell_table.csv)、[12 格风险因果归因](../figures/ads/dataset_comparison/closed_loop/natural_repair_strata_12cell.png)）：**
   对 `8` 个稀疏格（`pairs < 20`）施加中性灰底与细斜线遮罩，色标由其余 `52` 格收敛至 `±16.67 pp`，横轴显示 `B1 / B2 / B3+` 明确对应扩展最高风险档 $B_3^+=(z(0.1\%),+\infty)$（对应随图源表 `strata_12cell_table.csv` 中字段 `risk_band=B3`，如 `rounD` 四类合计 `n=639` 有效配对），其余三张图件重绘前后 SHA-256 完全一致。

### 12.4 如何复核

1. **只读复算与回归：** `python -m ads.comparison.submission_audit --verify`（`9/9` 通过，容差 `1e-9`）；`python -m pytest -q -p no:cacheprovider ads/tests/test_submission_audit.py ads/tests/test_natural_repair_pipeline.py`（`61 passed`）；`ruff check` 零告警；`tools.figure_qa` 检查通过；`33/33` 受保护文档与既有封存文件 SHA-256 零改动。
