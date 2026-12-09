"""Map recorded development and adaptation windows to the search identity schema."""

import argparse
import json

from ads.common.cross_domain_admission import content_digest, root_digest
from ads.common.new_ads_admission import RUNS
from ads.common.new_ads_cases import freeze
from hierarchical_world_model.src.curved_qualification import encode_scene
from normalizing_flow.src.curved_conditions import Observations, domain_run
from process_dataset.src.recording_split import sha256
from tools.dataset_paths import MAPPED_EXIT_WORLD


def recorded_exclusions(dataset):
    root = domain_run(dataset, RUNS[dataset])
    paths = [root / "applicability/val_cohort.json", root / "base_adaptation/train_cohort.json"]
    if (root / "native_base_adaptation/train_cohort.json").exists():
        paths.append(root / "native_base_adaptation/train_cohort.json")
    sources = {str(p.relative_to(root)): sha256(p) for p in paths}
    output = root / ("native_base_adaptation" if len(paths) == 3 else "lqr_tracking_admission") / "recorded_exclusions.json"
    if output.exists():
        data = json.loads(output.read_text())
        if data["source_sha256"] != sources:
            raise ValueError("Recorded exclusion cohorts differ")
        return output
    data = Observations(dataset, domain_run(dataset, MAPPED_EXIT_WORLD))
    records = {}
    for p in paths:
        for r in json.loads(p.read_text())["selected"]:
            if data.split["recordings"][str(r["recording_id"])]["split"] != r["split"] or r["split"] not in ("train", "val"):
                raise ValueError("Invalid recorded selection")
            records[r["instance_id"]] = r
    identities = []
    for identity, r in sorted(records.items(), key=lambda item: (item[1]["recording_id"], item[1]["slot_index"])):
        scene = data.scene(r["recording_id"], r["slot_index"])[0]
        identities.append({"instance_id": identity, "root_sha256": root_digest(encode_scene(scene)),
                           "exogenous_sha256": content_digest(["observed", dataset, identity])})
    freeze(output, {"dataset": dataset, "source_sha256": sources, "identities": identities})
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=RUNS)
    print(recorded_exclusions(parser.parse_args().dataset))
