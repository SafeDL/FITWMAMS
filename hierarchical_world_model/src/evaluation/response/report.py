"""Assemble the traffic-response report from the saved metrics tables."""

import json

import numpy as np
import pandas as pd

from .data import CLASSES, OUT, ROOT, save_json
from .metrics import clustered_summary


def number(value):
    return "—" if pd.isna(value) else f"{value:.5g}"


def markdown(frame):
    header = "| " + " | ".join(map(str, frame.columns)) + " |\n"
    rule = "| " + " | ".join(["---"] * len(frame.columns)) + " |\n"
    return (
        header
        + rule
        + "\n".join(
            "| " + " | ".join("—" if pd.isna(v) else str(v) for v in row) + " |"
            for row in frame.itertuples(index=False, name=None)
        )
    )


def summarize():
    summary = pd.read_csv(OUT / "summary.csv")
    metrics = pd.read_csv(OUT / "event_metrics.csv")
    context = pd.read_csv(OUT / "source_context.csv")
    expanded = metrics.merge(
        context[["event_id", "topology"]], on="event_id", validate="many_to_one"
    )
    for strata in ("urgency", "topology"):
        clustered_summary(
            expanded,
            [strata, "class", "protocol", "variable", "horizon_s", "mode"],
            ["mse", "crps", "coverage90", "width90"],
        ).to_csv(OUT / (strata + "_summary.csv"), index=False)
    selected = summary[
        (summary["class"] == "all") & summary.metric.isin(("crps", "rmse"))
    ].copy()
    unit = {"acceleration": "m/s²", "heading_rate": "rad/s", "speed": "m/s", "gap": "m"}
    selected["unit"] = selected.variable.map(unit)
    selected["block"] = "real_condition_behavior"
    table = selected[
        [
            "block",
            "protocol",
            "variable",
            "horizon_s",
            "mode",
            "metric",
            "mean",
            "ci_low",
            "ci_high",
            "unit",
            "events",
            "recordings",
        ]
    ]
    handover = pd.read_csv(OUT.parent / "handover_process/summary.csv")
    handover["block"] = "saved_intervention_process"
    handover["unit"] = [
        "s" if x.endswith("_s") else "m/s²" if x.endswith("mps2") else "m"
        for x in handover.metric
    ]
    table = pd.concat([table, handover], ignore_index=True)
    evidence = OUT.parents[1]
    for folder, block in (
        ("interaction/highd_reanalysis", "saved_highd_intervention"),
        ("interaction/controlled", "controlled_topology"),
    ):
        existing = pd.read_csv(evidence / folder / "comparison_summary.csv")
        existing = existing[
            existing.metric.isin(
                (
                    "directional_response",
                    "action_response",
                    "collision",
                    "related_fraction_precontact",
                    "progress_m",
                    "paired_delta_progress_m",
                )
            )
        ].copy()
        existing["block"] = block
        existing["unit"] = np.where(existing.metric.str.endswith("_m"), "m", "fraction")
        table = pd.concat([table, existing], ignore_index=True)
    factual = pd.read_csv(evidence / "regression/factual_table_plot_data.csv")
    factual = factual[
        factual["mode"].isin(("tracker", "history_full", "history_autonomous"))
    ]
    facts = []
    for r in factual.itertuples():
        ci = json.loads(r.ade_cluster_ci95)
        facts.append(
            {
                "block": "factual_reference_preservation",
                "scope": r.scope,
                "reference": r.reference,
                "mode": r.mode,
                "metric": "ade",
                "mean": r.ade_m,
                "ci_low": ci[0],
                "ci_high": ci[1],
                "unit": "m",
                "events": r.events,
                "recordings": r.recordings,
                "runs": r.runs,
            }
        )
    audit = json.loads((OUT / "execution_audit.json").read_text())
    for name in (
        "precontact_max_position_integration_residual_m",
        "precontact_max_velocity_integration_residual_mps",
    ):
        facts.append(
            {
                "block": "execution_integrity",
                "metric": name,
                "mean": audit[name],
                "unit": "m/s" if name.endswith("mps") else "m",
                "events": 282,
            }
        )
    table = pd.concat([table, pd.DataFrame(facts)], ignore_index=True)
    table.to_csv(OUT / "evidence_summary.csv", index=False)
    old = (
        ROOT
        / "results/hierarchical_world_model/highD/evidence/regression/response/release_baselines/event_runs.csv"
    )
    diag = (
        ROOT
        / "results/hierarchical_world_model/highD/evidence/regression/response/release_diagnostic/event_runs.csv"
    )
    val = pd.concat([pd.read_csv(old), pd.read_csv(diag)], ignore_index=True)
    val = val[
        val["mode"].isin(
            (
                "tracker",
                "history_full",
                "history_autonomous",
                "stimulus_target_autonomous",
            )
        )
    ]
    val.groupby(["group", "mode"]).agg(
        runs=("event_id", "size"),
        directional_responses=("expected_response", "sum"),
        collisions=("collision", "sum"),
    ).reset_index().to_csv(
        OUT.parent / "handover_process/val_directional_summary.csv", index=False
    )
    display = selected.pivot(
        index=["protocol", "variable", "horizon_s", "metric", "events"],
        columns="mode",
        values="mean",
    ).reset_index()
    for column in ("frozen", "idm_mobil"):
        display[column] = display[column].map(number)
    display.columns = [
        "协议",
        "变量",
        "时域/s",
        "指标",
        "有效事件",
        "冻结策略",
        "IDM/MOBIL",
    ]
    candidates = pd.read_csv(OUT / "candidate_events.csv")
    count = (
        candidates[candidates.split == "test"].groupby("class").size().reindex(CLASSES)
    )
    budget = pd.DataFrame(
        {"情境": CLASSES, "Test候选锚点": count.values, "入选独立车辆": 45}
    )
    outcomes = pd.read_csv(OUT / "all_run_outcomes.csv")
    outcomes = outcomes.merge(
        context[["event_id", "recording"]], on="event_id", validate="many_to_one"
    )
    # Outcome rates also use physical events as the statistical unit.
    outcomes["collision_fraction"] = outcomes.collision_runs / np.where(
        outcomes["mode"] == "frozen", 32, 1
    )
    outcomes["offroad_fraction"] = outcomes.offroad_runs / np.where(
        outcomes["mode"] == "frozen", 32, 1
    )
    clustered_summary(
        outcomes,
        ["class", "mode"],
        ["terminal_lane_agreement_fraction", "terminal_settled_fraction"],
    ).to_csv(OUT / "maneuver_summary.csv", index=False)
    clustered_summary(
        outcomes, ["mode"], ["collision_fraction", "offroad_fraction"]
    ).to_csv(OUT / "outcome_summary.csv", index=False)
    report = f"""# 冻结交通响应组件：短时真实条件与交接证据

状态：2026-11-13 已完成方案规定的新增执行与复用分析。模型成绩和实验完成分别判断；本轮没有训练、模型选择或门限调整。

## 1. 用途、数据与执行身份

世界模型作为约 6 s 长尾闭环测试的交通演化组件，验证参考保持、选择性交接及短时行为依据。highD 风险分支继续使用完整事件母集与全尾部 Flow；本轮行为评价直接使用真实录像，与 Flow 采样无关。Train 42 段拟合、Val 9 段选择、Test 9 段评价的划分不变。源 Test 已参与开发诊断，本文结果称冻结回归，不称新盲测。

评价使用锁定的 `ObservedManeuverAutonomous` 实际策略，包括历史初始化、持久驾驶参数、随机残差、保护及限幅。条件展开只将目标车作为内生参与者，邻车全部作为当时日志输入；目标车通过本地 HighwayEnv 的 Road.step、项目单轨动力学和碰撞链执行。策略只获得当前与过去状态。

确定性对照采用现有标定 IDM 参数的对数均值、冻结 MOBIL 参数／物理门槛；关闭学习的纵向残差及换道风险率，保留相同的冻结机动执行器和动作限幅，机动执行器的风格输入固定为零。它应命名“标定 IDM/MOBIL，共享机动执行器”，不能当成其他文献完整模型复现。该策略没有新增拟合。

[执行冻结](execution_freeze.json)记录资产、实际源码、接口及选样身份；[源码快照](execution_sources.zip)保留执行源码，入选队列和选样协议从[队列](cohort.csv)及[选样协议](selection_protocol.json)按原摘要核验。两个历史绘图／报告模块与旧锁存在差异，实际策略和动力学与锁一致。10 项冻结资产前后 SHA256 一致。原方案先规定了评分公式、分母与门槛；数值汇总脚本在原始轨迹执行期间及之后完成，未按 Test 结果调整样本、模型或评价定义。因此不将整个新增统计实现描述为事先注册的代码。

## 2. 实际样本与运行量

原录像中清点 Test 候选锚点 **18,491** 个、Val **24,587** 个；同一物理车辆可有多个候选锚点，这些数量不等于独立事件数。先抽动态情境，再从剩余车辆抽自由行驶；冲突及紧迫程度分层按种子 20261113 和 Train 得到的分层界限处理。Test 最终为 **270 个不同的录像—车辆身份**，每类 45 个，每段录像每类 5 个；Val 仅 12 个接口事件。

{markdown(budget)}

Test 两种协议各为每事件 32 个随机实现＋1 个确定性对照，共 **17,820 条序列**，其中 **8,910 条实际道路展开**。Val 为 **792 条序列**，其中 **396 条道路展开**。全部展开合计 **1,279,245 次 Road.step**。不存在提前终止后只保存有利样本的情况；每条序列执行至来源可观察终点，最长 5.96 s。

实验 B 复用 **329 对 highD 来源配对、147 对受控拓扑配对、40 对 Val 配对／诊断**，共 516 对、1,032 条既有轨迹；其中 Val 由 28 对基本对照及 12 对强制目标自主诊断组成。B 新增交通执行为 **0**。

所有窗口纳入窗口内出现的可见同向车辆，没有七车数量上限。以 115 m 源观察范围检查目标车道拓扑；缺少足够前后可见距离标为 `unknown_visibility`。本车换道线索 45 个样本中，无邻车／仅前／仅后／前后／可见范围不足分别为 **2／4／7／18／14**。这里的换道分组依据当前可见侧向线索，不要求原录像完整换道结局；不把截断作为换道失败，也不将 45 个样本称为 45 次完整换道。该组只有 8 个事件在当前观察窗内发生最近车道索引变化；未来是否跨车道未用于选样。最近车道变化、末端同观测车道比例与末端稳定比例保存在 `all_run_outcomes.csv` 和 `maneuver_summary.csv`；后者不是完整换道成功率。

## 3. 实验 A：真实条件行为与短时条件展开

真实状态评分逐帧使用真实当前状态、真实上一实际动作及因果历史；驾驶风格和内部残差持续推进。展开从同一状态与 25 帧历史开始，之后使用目标车自己的执行历史。加速度标签直接投影 highD 已提供的笛卡尔加速度，不再额外平滑；横向标签是速度方向角变化率，非直接测量的车身横摆角速度。

主指标是最终纵向动作经验 CRPS。时间先在事件内平均，种子仅估计模型分布；再事件等权。RMSE 由样本均值的事件均方误差汇总后开方。95% 区间为 2,000 次录像聚类重采样；差值采用相同事件与共同掩码。单个确定性预测作为点质量，其 CRPS 为绝对误差。

{markdown(display)}

纵向动作 CRPS 为 **0.15936 对 0.25122 m/s²**，配对差 **−0.09186**，95% 录像聚类区间 **[−0.11338, −0.07151]**；六类情境的均值均较对照低。动作 RMSE 为 **0.23271 对 0.29242 m/s²**。这些结果说明当前冻结组合在已覆盖真实状态条件下具有纵向行为依据，并优于本项目这一确定性对照的概率评分。

分布覆盖仍不足：名义 50%／90% 纵向动作区间的实际覆盖为 **41.24%／75.42%**，平均宽度 **0.2685／0.5696 m/s²**。横向名义 90% 区间仅覆盖 **10.01%**，宽度约 **0.000483 rad/s**；横向 CRPS 虽略低于对照，不能据此声称横向响应分布充分拟人。确定性基线的零宽区间不承担概率校准目标，不能把它的接近零覆盖作为模型自然性的证据。

展开在 1／3／5.96 s 的源完整观察数为 **270／255／208**，共同无接触速度评分数为 **270／255／203**；净距还要求每个实现与观测有同一物理前车，有效数为 **212／154／80**。剩余样本的来源截断、接触及前车关系分歧逐事件保存在 [exposure.csv](exposure.csv)。未逐点移除碰撞实现后对幸存样本重算 CRPS。1 s 速度与净距 RMSE 均没有优于对照；概率评分改善不等于所有均值误差最优。不同时间点的有效队列不同，图中的误差增长不应解释为同一完整队列的纯时间漂移。

全部可观察展开中，冻结策略碰撞 **9/8,640** 次、涉及 **6/270** 个事件，旋转车身超出道路外边界 **192/8,640** 次、涉及 **6/270** 个事件；对照分别为 **0/270** 次碰撞和 **6/270** 次车身越界。32 个技术实现与 1 个确定性执行的原始数量须分别给分母；事件等权率和录像区间见 [outcome_summary.csv](outcome_summary.csv)。6 个车身越界事件在真实初态已经越过道路外边界；初态车身在界内的 264 个事件中，两方法新增道路越界均为 0（冻结策略 0/8,448 次，对照 0/264 次）。完整真实观察中共有 8 个事件出现车身边缘越界，中心均在界内；保留这些事件，不将初态条件记作策略新增失效。邻车日志不响应目标车，碰撞不自动归为 NPC 责任。

个案审阅修复了评测适配口径：原始缓存的 `offroad` 是 HighwayEnv 最近车道的 `on_road` 标记，原计数冻结／对照为 575/8640、18/270；不等宽车道交界处可误报，且没有检查旋转车身。主结果改为调用工程正式后端同一 `SceneGeometry.offroad` 与 `rectangle_lateral_span`，从已存状态重算外边界。原字段不覆盖、不删除，另存为 `backend_lane_membership_outside_runs`。没有改动策略、动力学或重跑模型。

可核查个案 `real_04_001095_025969_own_lane_change` 中，真实 y 从 18.54 到 18.45 m，冻结策略末端均值约 15 m，说明可见侧向线索不唯一决定未来机动；32 个实现的旧车道标记均曾报越界，但正式道路外边界口径为零。该案例保留为机动意图歧义与评测误报的诊断，不能把当前侧向线索当作已经完成换道的真值。

条件覆盖限制也保留：A 的实际初态前车净距最小 **9.338 m**，没有净距 ≤2 m 的观测，不能用总体 CRPS 为极紧迫交接状态背书。B 中原压力组完整模型共有 27 条配对在记录的交接／约束时刻净距落在 A 的范围之外。Train 的逐变量支持范围、A／B 对比及缺失上下文见 [handover_support.csv](handover_support.csv)；这是边缘范围诊断，不构成联合分布覆盖证明或真实人类反事实标签。未按支持度剔除任何干预失败。

## 4. 实验 B：刺激、约束、交接与动作

四个时刻都针对同一个目标车。动作 k 对应输入前缀状态 k，接触步不纳入动作检测；检测沿用 |Δa|≥0.2 m/s² 或 |Δ方向角变化率|≥0.01 rad/s，持续三帧。约束依据实际车身通道侵入／离开、可观测加减速定义。时差保留符号，没有交接／动作就保持缺失。

原压力组已响应完整模型中，约束至交接平均延迟：制动 **1.92 s（15/27 对有完整时刻）**，接近切入 **0.825 s（24/27）**，加速 **1.022 s（27/27）**，释放 **0 s（6/27）**；弱切入没有可统计的交接。制动、接近切入和加速的已检测动作均在交接当帧达幅；释放的交接至动作平均 **0.02 s**。这是 25 Hz 检测与事件平均，不是人类反应时间；这些有条件时延必须与全体分母和无响应结果一起阅读。

全队列中，原压力组完整模型的任何动作检测为：制动 15/27、弱切入 0/21、接近切入 24/27、加速 27/27、释放 6/27。方向性释放仍只有 **4/27**，加速／释放碰撞 **21/27、20/27**，已有不利结果不被删除。时序表同时保留未交接、交接后未达幅、接触截断及完整观察未响应。

Val 通道释放的方向性响应仍为完整模型 **0/6**、相同实际前缀下强制目标自主 **5/6**；12 对强制自主诊断与相应完整模型在刺激前的 25 步状态／动作均逐位一致，见 [共同前缀检查](../handover_process/val_common_prefix_checks.json)。它支持定位交接准入限制，不能当成人类正确响应率。历史 Val 的部分 `target_y` 可选字段只有 108 帧，无法与 149 帧状态可靠对齐，横向超调按未记录处理并保存标记，没有用填零或自动续跑补齐。

## 5. 可写结论与下一步边界

当前可写：**在已测短时情境中，模型能够保持仍适用的参考，以实际交互依据选择性交接，并通过统一动力学与完整随机实现支持连续、可重复执行；当前自主策略在覆盖到的真实状态条件下具有纵向动作与短时分布依据。** 已有事实保持、选择范围、受控拓扑及执行重放证据继续支撑这一组件作用。

本轮结果同时收缩主张：不宣称普遍人类式响应、横向概率校准充分、任意 ADS 干预均合理或更安全。纵向概率评分改善并未消除横向分布失配、机动意图歧义、释放准入和紧迫状态覆盖的缺口。后续若修复，先针对真实可见历史下的横向分布／机动初始化和释放交接判据，在 Train／Val 上处理并冻结回归；本轮不继续训练或按 Test 结果调参。下游 ADS 的安全收益留给方法链第三部分。

## 6. 图表、核查与复现

- 新增[真实条件短时行为图](../../../../../figures/hierarchical_world_model/highD/natural_traffic/real_conditioned_short_horizon_behavior.png)：动作密度、六情境动作 CRPS、速度与同前车净距 CRPS。
- 更新[交接时序图](../../../../../figures/hierarchical_world_model/highD/interactive_response/paired_response_timing_and_observation.png)：分解两段时延，保留全体分母、未响应及接触截断。仅增加一张图，未新增图片子目录。
- [综合数值表](evidence_summary.csv)、[配对差与区间](paired_differences.csv)、[紧迫程度分层](urgency_summary.csv)、[拓扑分层](topology_summary.csv)、[窗内机动](maneuver_summary.csv)和[图注](../../figures/captions.json)提供写作与排版数据。图件为真实 Times New Roman、蓝橙风格、300 dpi PNG；面板对齐、文字下限和渲染碰撞审查均通过。临时 PDF 只用于几何审查，未交付 PDF。
- [执行审计](execution_audit.json)：9306 组评分与展开首动作逐位相同，接触前最大位置／速度积分残差为 **3.052×10⁻⁵ m／7.629×10⁻⁶ m/s**，固定资产与执行源码未改动。
- 原执行时56项相关测试通过，包括 CRPS 全样本对公式、动作投影、随机身份、历史、动力学和交接。

在 `tread` 环境从项目根目录运行 `python hierarchical_world_model/highD/evaluate_traffic_response_evidence.py val` 或 `test`，可核对已保存的源和轨迹哈希。重算统计时依次运行 `analyze_traffic_response_evidence.py` 的 `behavior`、`handover`、`audit`、`summarize` 阶段，再运行 `plot_traffic_response_evidence.py`。重做已封存的执行按原始源码快照与资产身份另行复现。

文献方法对应沿用原方案：[Dynamic IDM](https://doi.org/10.1016/j.trc.2024.104719)对应短时 RMSE／CRPS；[LitSim](https://arxiv.org/html/2403.04299v2)与[InterSim](https://arxiv.org/pdf/2210.14413)对应交互中的接管范围、进度和接触；[Schumann 等](https://doi.org/10.1038/s41467-026-73345-0)对应情境、动作与时序的验证组织。本工程没有复现它们的模型，不进行跨数据集数值排名。
"""
    (OUT / "README.md").write_text(report)
    save_json(
        OUT / "run_counts.json",
        {
            "test_events": 270,
            "val_interface_events": 12,
            "test_sequences": 17820,
            "test_rollouts": 8910,
            "val_sequences": 792,
            "val_rollouts": 396,
            "reused_highd_pairs": 329,
            "reused_controlled_pairs": 147,
            "reused_val_pairs": 40,
            "new_B_runs": 0,
            "models_trained": 0,
            "thresholds_adjusted": False,
        },
    )
