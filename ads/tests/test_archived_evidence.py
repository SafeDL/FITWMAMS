import json

import pandas as pd
import pytest

from ads.common import native_policy_evaluation as evaluation
from process_dataset.src.recording_split import sha256


def test_completed_panel_binds_csv_rows_to_reserved_physical_inputs(tmp_path, monkeypatch):
    monkeypatch.setitem(evaluation.DEVELOPMENT_COUNT, "exiD", 1)
    monkeypatch.setattr(evaluation, "domain_run", lambda dataset, run: tmp_path / run)
    panel = tmp_path / "policy_repair_native_tracker/repair/development.json"
    panel.parent.mkdir(parents=True)
    cohort = [dict(source=source, instance_id=source, root_sha256=source, exogenous_sha256=source)
              for source in ("natural", "tail")]
    panel.write_text(json.dumps({"identities": cohort}))
    protocol = dict(arm="Base", purpose="development", input_receipt=sha256(panel))
    table = pd.DataFrame(cohort).assign(protocol=evaluation.content_digest(protocol))
    csv = tmp_path / "Base.csv"
    receipt = tmp_path / "paired_results.json"

    def publish():
        table.to_csv(csv, index=False)
        receipt.write_text(json.dumps({"counts": {"tail": 1, "natural": 1}, "tables": {"Base": sha256(csv)}}))

    publish()
    assert evaluation.sealed_development_table("exiD", tmp_path, "Base", protocol).equals(table)
    table.loc[0, "exogenous_sha256"] = "another stream"
    publish()
    with pytest.raises(ValueError, match="physical inputs"):
        evaluation.sealed_development_table("exiD", tmp_path, "Base", protocol)
