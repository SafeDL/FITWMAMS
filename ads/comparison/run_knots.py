"""Launch the frozen proposal runner using the Python CSV parser for its checkpoint merge."""

import sys
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from ads.comparison import knot_execution, proposal_tables


def run(domain, workers):
    read = pd.read_csv

    def parse(file, *args, **kwargs):
        if isinstance(file, Path) and file.parent.name == "batches":
            kwargs.update(engine="python", dtype={"instance": str, "origin": str})
        return read(file, *args, **kwargs)

    with patch.object(pd, "read_csv", parse):
        knot_execution.run(domain, workers)
    proposal_tables.knots(domain)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
