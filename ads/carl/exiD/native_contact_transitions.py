"""Compare first terminal events and exposure time in paired policy runs."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ads.common.native_policy_evaluation import ARMS


def outcome(table):
    return np.select([table.collision & table.offroad, table.collision, table.offroad],
                     ["contact_and_departure", "contact", "departure"], "safe")


def summarize(directory):
    tables = {arm: pd.read_csv(directory / (arm + ".csv")).set_index("instance_id", verify_integrity=True)
              for arm in ARMS}
    contact_changes, motion = [], []
    for arm in ARMS[:2]:
        for source, prior in tables[arm].groupby("source"):
            repaired = tables[ARMS[2]].loc[prior.index]
            if not prior[["root_sha256", "exogenous_sha256"]].equals(repaired[["root_sha256", "exogenous_sha256"]]):
                raise ValueError("The compared events have different initial conditions")
            pairs = pd.DataFrame({"before": outcome(prior), "after": outcome(repaired),
                                  "first_sector": prior.collision_sector, "last_sector": repaired.collision_sector,
                                  "later_terminal_frame": repaired.physical_steps > prior.physical_steps})
            for key, count in pairs.value_counts().items():
                contact_changes.append(dict(zip(pairs.columns, key), layer=source, reference=arm, count=count))
            common = ~prior.violation & ~repaired.violation
            for name in ("progress_m", "mean_speed_mps", "mean_braking_mps2"):
                a, b = prior.loc[common,name], repaired.loc[common,name]
                motion.append({"layer": source, "reference": arm, "metric": name, "common_safe_pairs": len(a),
                               "mean_before": a.mean(), "mean_after": b.mean(),
                               "mean_paired_change": (b-a).mean(), "median_paired_change": (b-a).median()})
    pd.DataFrame(contact_changes).to_csv(directory / "first_terminal_transitions.csv", index=False)
    pd.DataFrame(motion).to_csv(directory / "common_safe_motion.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    summarize(parser.parse_args().directory)
