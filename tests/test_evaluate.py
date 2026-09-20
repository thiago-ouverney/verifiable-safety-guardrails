import pytest

from evaluate import evaluate_rows


def row(gold: str, pred: str, **checks: str) -> dict[str, str]:
    values = {
        "gold": gold,
        "pred": pred,
        "valid_schema": "true",
        "evidence_in_text": "true",
        "target_required": "true",
        "hate_requires_attack": "true",
        "non_hate_consistency": "true",
    }
    values.update(checks)
    return values


def test_metrics_count_invalid_prediction_as_classification_error() -> None:
    rows = [
        row("hate", "hate"),
        row("non_hate", "", valid_schema="false", evidence_in_text="false"),
    ]

    metrics = evaluate_rows(rows)

    assert metrics["n_examples"] == 2
    assert metrics["classification"]["accuracy"] == 0.5
    assert metrics["classification"]["macro_f1"] == 0.5
    assert metrics["verification"]["valid_output_rate"] == 0.5
    assert metrics["verification"]["global_constraint_satisfaction_rate"] == 0.8
    assert metrics["verification"]["all_constraints_pass_rate"] == 0.5


def test_empty_input_is_rejected() -> None:
    with pytest.raises(ValueError, match="não contém linhas"):
        evaluate_rows([])
