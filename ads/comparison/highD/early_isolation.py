"""Extend the named ledgers with all archived highD tabular and JSON identities."""

import gzip
import re

from ads.common.cross_domain_admission import atomic_json
from ads.comparison.highD.braking import OUTPUT
from ads.comparison.highD.early_stream import DEST, KEYS, checked, exclusions, history


def archived():
    known = history()
    root = OUTPUT.parents[1]
    # Include hashes in path strings and nonstandard identity columns as a superset.
    pattern = re.compile(rb"[0-9a-f]{64}")
    sources = 0
    for path in root.rglob("*"):
        if (
            DEST in path.parents
            or not path.is_file()
            or not path.name.endswith((".csv", ".csv.gz", ".json", ".jsonl"))
        ):
            continue
        sources += 1
        reader = gzip.open if path.suffix == ".gz" else open
        with reader(path, "rb") as src:
            for line in src:
                known.update(m[0].decode("ascii") for m in pattern.finditer(line))
    table = checked()
    if known.intersection(table[KEYS].values.ravel()):
        raise ValueError("Archived identity in early pool")
    atomic_json(
        DEST / "isolation.json",
        {
            "scope": "highD historical ledgers plus all highD CSV/JSON hashes outside early",
            "files": sources,
            "excluded": exclusions(known),
            "overlap": 0,
        },
    )
    known.update(table[KEYS].values.ravel())
    return known


if __name__ == "__main__":
    print(exclusions(archived()))
