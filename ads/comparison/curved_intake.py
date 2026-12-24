"""Input-only intake for the natural and tail controls on the three curved domains."""

import hashlib
from time import perf_counter

import numpy as np

from ads.carl.exiD import diagnostic_search as lane
from ads.common import cross_domain_search as search
from ads.common.new_ads_admission import world_assets
from ads.common.randomness import PolicyRandomContext
from ads.comparison.lane_panels import collect
from ads.flow_planner.rounD import diagnostic_search as ring
from ads.vector_planner.inD import data
from hierarchical_world_model.exid_ind.curved_world import CurvedWorld
from process_dataset.shared.safety_envelope_risk import oriented_box_gap


def input_fields(scene, plan):
    active = np.flatnonzero(scene.activity[1:, 0] == 0) + 1
    initial = plan[:, 0, :4]
    fields = {
        "reference_sha256": hashlib.sha256(
            np.ascontiguousarray(plan).tobytes()
        ).hexdigest(),
        "risk": search.reference_envelope(scene, plan),
        "gap": np.inf,
        "visible_npc": len(active),
        "actors": len(scene.size),
    }
    if len(active):
        gaps = oriented_box_gap(
            initial[0, :3], scene.size[0], initial[active, :3], scene.size[active]
        )
        i = active[gaps.argmin()]
        delta = initial[i, :2] - initial[0, :2]
        v = initial[:, 3, None] * np.stack(
            (np.cos(initial[:, 2]), np.sin(initial[:, 2])), axis=1
        )
        closing = delta @ (v[0] - v[i]) / max(1e-8, np.linalg.norm(delta))
        fields.update(gap=float(gaps.min()), closest=int(i), closing_mps=float(closing))
    return fields


class LaneSource:
    world = CurvedWorld

    def __init__(self, domain, prior, stream):
        self.domain, self.prior, self.stream = domain, prior, stream
        self.rng = np.random.default_rng(stream)
        self.run = lane.search.WORLD if domain == "exiD" else data.WORLD
        self.flow = search.ScenarioSampler(domain, self.run, prior, "cuda")
        self.obs = search.Observations(domain, self.run)
        self.refs = search.ReferenceSampler(self.obs, "cuda")
        self.assets = world_assets(self.obs)
        self.denied = lane.history() if domain == "exiD" else collect(domain, True)[0]
        self.draws = 0

    def sample(self, topology=None):
        if topology is None:
            topology = self.rng.integers(self.flow.count)
        self.draws += 1
        z = search.draw_prior(topology, self.rng)
        return z, search.content_digest(z.body())

    def prepare(self, z, row, meter):
        start = perf_counter()
        row.update(
            topology=z.topology,
            proposal=search.content_digest(z.body()),
            reference_seed=z.reference,
        )
        scene, plan = search.materialize(z, self.flow, self.refs)
        row["generation_s"] = perf_counter() - start
        if scene is None:
            return None
        encoded = search.encode_scene(scene)
        physical = search.root_digest(encoded)
        noise = search.exogenous_digest(z.reference)
        uid = search.content_digest([physical, noise, encoded])
        meta = {
            "root_sha256": physical,
            "exogenous_sha256": noise,
            "instance_id": uid,
            "reference_seed": z.reference,
            "site_id": scene.graph.spec.site,
            "source": self.prior,
        }
        row.update(meta)
        row.update(input_fields(scene, plan))
        if self.denied.intersection((physical, noise, uid, row["root_id"])):
            row["reason"] = "identity_overlap"
            return None
        with meter.monitor(self.world):
            bg = lane.search.qualify_background(
                scene, plan, self.assets.speed_limit, control=self.assets.control
            )
        assert bg["physical_steps"] == meter.paid["background"]
        if not bg["qualified"]:
            row["reason"] = (
                "background_rejected" if bg["initial_legal"] else "initial_illegal"
            )
            return None
        return meta, scene, plan, None


class RingSource:
    world = ring.World
    domain = "rounD"

    def __init__(self, prior, stream):
        self.prior, self.stream = prior, stream
        self.rng = np.random.default_rng(stream)
        self.control, _, _, self.decoder = ring.fresh_search.legacy.configuration()
        self.assets = ring.base.world_setup()[0]
        self.flow = ring.fresh_search.legacy.ScenarioSampler(
            prior, ring.fresh_search.legacy.graph(), "cuda"
        )
        self.refs = ring.fresh_search.legacy.References("cuda")
        self.denied = ring.exclusions(ring.ROOT / "discovery")
        self.draws = 0

    def sample(self):
        z = ring.base.draw_latents(self.rng)
        key = ring.base.json_hash([self.stream, z.to_record()])
        ref = f"discovery-{self.stream}-prior-{self.draws}"
        self.draws += 1
        return (z, ref), key

    def prepare(self, latent, row, meter):
        start = perf_counter()
        z, ref = latent
        row.update(
            topology=0,
            reference_identity=ref,
            proposal=ring.base.json_hash(z.to_record()),
        )
        ((_, scene),) = ring.base.decode(self.flow, [z])
        if scene is None:
            row["generation_s"] = perf_counter() - start
            return None
        key = ring.base.physical_key(scene)
        root = row["root_id"]
        uid = ring.base.json_hash([root, key, ref])
        meta = {
            "instance_id": uid,
            "source": self.prior,
            "root_id": root,
            "physical_key": key,
            "reference_identity": ref,
            "policy_seed": self.stream,
            "policy_mode": "development",
            "policy_random_id": root,
        }
        row.update(
            meta,
            root_sha256=key,
            exogenous_sha256=ref,
            policy_stream=PolicyRandomContext(
                "diffusion_planner", self.stream, "development", root
            ).identity,
        )
        if any(row[v] in self.denied[k] for k, v in ring.fresh_search.FIELDS.items()):
            row["reason"] = "identity_overlap"
            return None
        (residual,) = ring.search_roots.conditioned_residual(self.refs, [scene], [ref])
        row["generation_s"] = perf_counter() - start
        with meter.monitor(self.world):
            plan, bg = ring.search_roots.check_preview(
                (
                    scene.routes,
                    scene.anchors,
                    scene.physical,
                    scene.activity,
                    residual,
                    self.control,
                    self.decoder,
                    149,
                )
            )
        row.update(input_fields(scene, plan))
        assert bg["physical_steps"] == meter.paid["background"]
        if not bg["qualified"]:
            row["reason"] = "|".join(bg["reasons"])
            return None
        return meta, scene, plan


def source(domain, prior, stream):
    return (
        RingSource(prior, stream)
        if domain == "rounD"
        else LaneSource(domain, prior, stream)
    )
