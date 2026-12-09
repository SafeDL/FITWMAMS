"""Build anchored references and summarize paired handover calibration."""

from diffusion.rounD.ablation import ZERO
from diffusion.rounD.anchored_ablation import anchored_residual, supported_residual
from diffusion.rounD.reference import curved_reference
from hierarchical_world_model.rounD.interaction_evaluation import presence_collision
from process_dataset.rounD.config import RESULTS

OUTPUT = RESULTS / "world_evaluation"


def anchored_reference(scene, residual, control, decoder):
    scale, use_support = decoder
    reference = curved_reference(scene, scale * anchored_residual(scene, residual))
    return supported_residual(scene, curved_reference(scene, ZERO), reference, control) if use_support else reference


def target_outcome(world, slot, frame):
    collision = presence_collision(world.trace, world.present, world.size)[:, slot]
    return bool(collision[frame:].any())


def validation_summary(factual, responses):
    base = (factual.groupby("arm")[["retained", "actors"]].sum()
            .assign(factual_retention=lambda df: df["retained"] / df["actors"]))
    detail = (responses.groupby(["arm", "stimulus"], as_index=False)
              .agg(windows=("event_id", "size"), collisions=("collision", "sum"),
                   handovers=("handover_after_stimulus", "sum")))
    rates = detail.pivot(index="arm", columns="stimulus", values="collisions")
    trials = detail.pivot(index="arm", columns="stimulus", values="windows")
    candidates = base.join((rates - rates.loc["always_reference"]) / trials)
    candidates = candidates.join(detail.loc[detail.stimulus.eq("spatial_negative")].set_index("arm")[["handovers", "windows"]])
    candidates["negative_handover_rate"] = candidates.handovers / candidates.windows
    candidates["both_positive_stimuli_improve"] = candidates.entry_acceleration.lt(0) & candidates.circulating_brake.lt(0)
    return detail, candidates.reset_index()
