"""用冻结双尺度预测、两跳移交和因果风格模型执行 ADS 闭环。"""

from contextlib import contextmanager, nullcontext
from functools import lru_cache
from types import SimpleNamespace
from unittest.mock import patch

from ads.comparison import quota_scale
from ads.comparison.highD import nominal_base_audit as high_audit
from ads.comparison.highD.traffic_modes import Factory
from ads.flow_planner.rounD import diagnostic_search as ring
from hierarchical_world_model.comparison import deepening_final as fin
from hierarchical_world_model.comparison import deepening_upgrades as upgrades
from hierarchical_world_model.src import deepening_cascade as cascade
from hierarchical_world_model.src import style_autonomous as policy
from process_dataset.shared.risk_bands import classify

RISK_BANDS = ("B1", "B2", "B3")
CAUSAL_CLASSES = (
    "single_hop_counterfactual",
    "cascade_two_hop",
    "social_game",
    "uninteractive_offroad",
)
CELLS = [(band, interaction) for band in RISK_BANDS for interaction in CAUSAL_CLASSES]


def flow_decoder_graph(domain, planner):
    """供批宽为一的环岛推理在世界上下文外复用解码图。"""
    if domain == "rounD":
        return upgrades.flow_decoder_graph(planner.network)
    return nullcontext()


def _overlaps(diagnostics):
    return [bool(step["collision_pairs"][1:, 1:].any()) for step in diagnostics]


@contextmanager
def _high_diagnostics():
    describe = high_audit.describe

    def inspect(episode, mode):
        env = episode.environment
        env.world.controller.overlaps = _overlaps(env.physics_diagnostics)
        return describe(episode, mode)

    with patch.object(high_audit, "describe", inspect):
        yield


@contextmanager
def integrated_world(domain):
    """每进程一次只安装一个域。直道调用方可直接使用返回的世界工厂。"""
    if domain not in fin.DOMAINS:
        raise ValueError(f"未知交通域 {domain}")
    with (
        fin.dual_gate(domain, fin.final_config(domain), 2, fin.final_quantiles(domain)),
        patch.object(policy, "encoder_for", fin.final_encoder),
        _high_diagnostics() if domain == "highD" else nullcontext(),
        cascade.round_ramp() if domain == "rounD" else nullcontext(),
        policy.execute(domain, policy.V2),
        ring.monitor("Emp", 0.0) if domain == "rounD" else nullcontext(),
    ):
        yield Factory("Emp", 0.0) if domain == "highD" else None


def _prefix_events(domain, trace, controller, terminal_frame):
    key = "events" if domain == "highD" else "takeovers"
    records = [
        event for event in getattr(controller, key, ())
        if int(event["frame"]) <= terminal_frame
    ]
    if not records:
        return [], False

    # 仅把前缀传给冻结提取器，尚未触发的车辆无需查询风格后验。
    if domain == "highD":
        commands = trace["commands"][:terminal_frame]
        overlaps = getattr(controller, "overlaps", None)
        if overlaps is None:
            diagnostics = trace.get("physics_diagnostics", trace.get("diagnostics"))
            overlaps = (
                _overlaps(diagnostics[:terminal_frame]) if diagnostics is not None
                else trace.get("overlaps", [False] * len(commands))
            )
        view = SimpleNamespace(
            events=records,
            styles=controller.styles,
            admission_frame=controller.admission_frame,
            overlaps=overlaps[:terminal_frame],
        )
        trace = {"commands": commands}
    else:
        view = SimpleNamespace(
            takeovers=records,
            styles=controller.styles,
            collision_pairs=getattr(controller, "collision_pairs", ()),
        )
    return upgrades.panel_events(domain, trace, view)


def extract_causal_signals(domain, trace, controller, *, terminal_frame, collision, offroad):
    """只根据已发生的移交分类，碰撞与越界结局不参与因果判定。"""
    events, contact = _prefix_events(domain, trace, controller, terminal_frame)
    breach = min(
        (int(e["frame"]) for e in events if e["hop"] == 1 and e["paired"]),
        default=-1,
    )
    first = min((int(e["frame"]) for e in events), default=-1)
    depth = max((int(e["hop"]) for e in events), default=0)
    social = max((float(e["e_soc"]) for e in events), default=0.0)
    if depth >= 2:
        interaction = "cascade_two_hop"
    elif social > 0:
        interaction = "social_game"
    elif events:
        interaction = "single_hop_counterfactual"
    else:
        interaction = "uninteractive_offroad"
    return {
        "events": events,
        "t_breach": breach,
        "first_handover_frame": first,
        "breach_source": (
            "paired_lcb" if breach >= 0 else "aux_handover" if first >= 0 else "none"
        ),
        "max_hop": depth,
        "has_cascade": depth >= 2,
        "max_e_soc": social,
        "has_social_evidence": social > 0,
        "handover_count": len(events),
        "cf_triggers": sum(bool(e["paired"]) for e in events),
        "npc_npc_collision": bool(events and contact),
        "causal_class": interaction,
    }


@lru_cache(None)
def _limits(domain):
    return tuple(quota_scale.scales(domain)["evt"])


def classify_risk_band(domain, risk_value):
    limits = _limits(domain)
    band = classify(risk_value, limits).item()
    return {
        "risk_band_raw": "below_B1" if risk_value < limits[0] else band,
        "risk_band": band if band in RISK_BANDS else "B3",
    }
