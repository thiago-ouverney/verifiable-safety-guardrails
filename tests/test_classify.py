import csv
import json
from pathlib import Path

from classify import run_classification


class FakeBackend:
    model = "fake-model"

    def __init__(self, responses: list[str]) -> None:
        self._responses = iter(responses)

    def classify(self, text: str) -> str:
        return next(self._responses)


def test_pipeline_writes_valid_and_invalid_rows(tmp_path: Path) -> None:
    input_path = tmp_path / "input.csv"
    output_path = tmp_path / "output.csv"
    input_path.write_text(
        'id,text,label\n1,"Texto neutro.",non_hate\n2,"Outro texto.",hate\n',
        encoding="utf-8",
    )
    valid = json.dumps(
        {
            "target": "",
            "target_type": "none",
            "attack": "none",
            "evidence": "Texto neutro.",
            "context": "other",
            "decision": "non_hate",
        }
    )
    backend = FakeBackend([valid, "not json"])

    processed, failed = run_classification(input_path, output_path, backend)

    with output_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert (processed, failed) == (2, 1)
    assert rows[0]["pred"] == "non_hate"
    assert rows[0]["all_constraints_pass"] == "true"
    assert rows[1]["valid_schema"] == "false"
    assert rows[1]["error"]
