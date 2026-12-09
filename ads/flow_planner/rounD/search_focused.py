"""Allocate terminal witness effort using completed costs and root support."""

from ads.flow_planner.rounD import budgeted_search as fixed
from ads.flow_planner.rounD.search_allocation import CostBalancedRoots


class FocusedSearch(fixed.SearchState):
    def __init__(self, method, repetition, roots, initial):
        super().__init__(method, repetition, roots, initial)
        if not self.balance:
            return
        self.random = fixed.np.random.default_rng(fixed.named_stream(fixed.SEED, "rounD_search_operator", repetition))
        self.pool = CostBalancedRoots()
        self.pool.initial = list(range(len(self.cases)))
        for index, (row, score) in enumerate(zip(self.cases, self.scores, strict=True)):
            self.record_cost(row, index)
            if row["qualified_failure"]:
                self.pool.register(index, row["outcome_hash"])
            self.pool.register_context(index, row["root_id"], score)
        self.pool.start(self.scores, self.random)

    def record_cost(self, row, index):
        root = row["root_id"]
        steps = row["qualification_steps"] + row["ads_steps"] + row["witness_steps"]
        self.pool.account(root, steps, row["qualified_failure"])
        if row["terminal"] is None and row["background_valid"]:
            self.pool.safe_status.add(index)

    def add(self, row, parent):
        if isinstance(self.pool, CostBalancedRoots):
            self.record_cost(row, len(self.cases))
        return super().add(row, parent)

    def reject(self, row, reason, seconds):
        if isinstance(self.pool, CostBalancedRoots):
            self.pool.account(row["root_id"], row["qualification_steps"], False)
        super().reject(row, reason, seconds)

    def budget(self, root):
        evidence = len(self.pool.recent[root])
        rate = self.pool.rate(root)
        if evidence < 3:
            return 1100
        if rate < .65:
            return 700
        return 1000

    def resume(self, path, identity):
        super().resume(path, identity)
        if isinstance(self.pool, CostBalancedRoots):
            self.pool.load_costs()


def focused_evidence(entries, worlds, state, folder, budget, pool):
    rows, jobs, seen = [], [], set(state.dedup)
    for i, ((item, scene, reference), world) in enumerate(zip(entries, worlds, strict=True)):
        row = fixed.outcome(item, world)
        rows.append(row)
        if row["terminal"] is not None:
            row["collision_family"], _ = fixed.failure_geometry(scene, world.valid_trace(), world.present,
                row["terminal"], row["failure_type"] == "collision")
        if row["terminal"] is not None and row["background_valid"] and row["outcome_hash"] not in seen:
            seen.add(row["outcome_hash"])
            jobs.append((i, item, scene, reference, world))
    fair = budget // max(1, len(jobs))
    if fair < 2 * fixed.STEPS:
        return rows
    active = []
    for i, item, scene, reference, world in jobs:
        case = folder / item["instance_id"]
        case.mkdir(exist_ok=True)
        sealed = fixed.scene_file(item, scene, reference, case)
        fixed.save_rollout(case / "official.npz", world)
        active.append((sealed, rows[i], str(case), min(fair, state.budget(item["root_id"]))))
    for (i, *_), row in zip(jobs, pool.map(fixed.check_witness, active, chunksize=1), strict=True):
        rows[i] = row
    return rows


def advance(state, flow, model, policy, pool, control, decoder, folder, total):
    if not state.balance and total == fixed.CREDITS:
        return fixed.iteration(state, flow, model, policy, pool, control, decoder, folder)
    room = total - state.cost
    proposals = state.draw(min(fixed.BATCH, max(1, room // (2 * fixed.STEPS))))
    decoded = fixed.decode(flow, [fixed.Latents.from_record(row["latent"]) for row in proposals])
    intake = {}
    for row, (_, scene) in zip(proposals, decoded, strict=True):
        row["qualification_steps"] = 0
        if scene is None:
            continue
        key = fixed.physical_key(scene)
        row["physical_key"] = key
        reference_id = row["reference_identity"]
        physical_id = (key, reference_id, row["policy_random_id"])
        if (key in state.denied["physical"] or reference_id in state.denied["external"]
                or row["root_id"] in state.denied["root"] or physical_id in state.seen):
            continue
        state.seen.add(physical_id)
        intake[row["number"]] = (reference_id, scene)
    raw = fixed.previews(list(intake.values()), model, pool, control, decoder, [min(room, fixed.STEPS)] * len(intake))
    checked = dict(zip(intake, raw, strict=True))
    admitted, positions = [], []
    for row in proposals:
        number = row["number"]
        if number not in checked:
            continue
        ref, approval = checked[number]
        row.update(qualification_steps=approval["physical_steps"], qualification_reason=";".join(approval["reasons"]),
                   nominal_collision_bound_frame=approval.get("nominal_bound_frame"))
        state.cost += row["qualification_steps"]
        if approval["qualified"]:
            identity = fixed.json_hash([state.method, state.repetition, row["physical_key"],
                                        row["reference_identity"], row["policy_random_id"]])
            item = dict(row, instance_id=identity, policy_mode="development", source="tail",
                        policy_seed=fixed.named_stream(fixed.SEED, "rounD_paired_search", state.repetition))
            admitted.append((item, intake[number][1], ref))
            positions.append(number)
    room = total - state.cost
    if room and admitted:
        limits = [min(room, fixed.STEPS)] * len(admitted)
        if sum(limits) > room:
            raise ValueError("ADS cost exceeds remaining credits")
        worlds = fixed.run_ads(admitted, policy, limits=limits)
    else:
        admitted, positions, worlds = [], [], []
    state.cost += sum(world.frame for world in worlds)
    if state.balance:
        results = focused_evidence(admitted, worlds, state, folder, total - state.cost, pool)
    else:
        results = fixed.dispatch(admitted, worlds, folder, state.dedup, total - state.cost, pool)
    records = dict(zip(positions, results, strict=True))
    state.cost += sum(row["witness_steps"] for row in results)
    for row in proposals:
        parent = row["parent"]
        if parent is not None and parent != state.pool.parent():
            raise AssertionError("Staged proposal no longer addresses the current parent")
        result = records.get(row["number"])
        if result is None:
            reason = row.get("qualification_reason", "initial_projection_or_reserved_identity") or "budget_censored_ads"
            state.reject(row, reason, max(.04, .04 * row["qualification_steps"]))
            continue
        utility = state.add(dict(row, **result, result="executed"), parent)
        if state.adaptive and parent is not None:
            steps = row["qualification_steps"] + result["ads_steps"] + result["witness_steps"]
            state.allocator.record(row["phase"], row["operator"], utility=utility, complete_cost_s=.04 * steps)
    if state.cost > total:
        raise ValueError("Adaptive dispatch exceeded the experiment budget")
