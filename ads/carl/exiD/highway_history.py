"""Verify the exiD exposure history used by the highway repair experiment."""

import json

from ads.carl.exiD.highway_base import ROOT
from process_dataset.shared.recording_split import sha256

ARCHIVE = ROOT / "base_admission/historical_exclusions.json"
HISTORY_RECEIPT = ARCHIVE.with_name("historical_exclusions_receipt.json")


def historical_snapshot():
    receipt = json.loads(HISTORY_RECEIPT.read_bytes())
    if sha256(ARCHIVE) != receipt["archive_sha256"]:
        raise ValueError("The sealed exiD exposure identities changed")
    return receipt


if __name__ == "__main__":
    print(json.dumps(historical_snapshot(), indent=2))
