"""Compute classification and deterministic-constraint metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

LABELS = ("offensive", "non_offensive")
VERIFIER_COLUMNS = (
    "valid_schema",
    "evidence_consistency",
    "target_required",
    "offensive_requires_attack",
    "non_offensive_consistency",
)


def _classification_metrics(predictions: pd.DataFrame) -> dict[str, Any]:
    gold = predictions["gold"].astype("string")
    predicted = predictions["pred"].astype("string").fillna("")
    report = classification_report(
        gold,
        predicted,
        labels=LABELS,
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy": float(accuracy_score(gold, predicted)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "per_class": {
            label: {
                "precision": float(report[label]["precision"]),
                "recall": float(report[label]["recall"]),
                "f1": float(report[label]["f1-score"]),
                "support": int(report[label]["support"]),
            }
            for label in LABELS
        },
    }


def _boolean_series(series: pd.Series, column: str) -> pd.Series:
    normalized = series.astype("string").str.strip().str.lower()
    invalid = normalized.isna() | ~normalized.isin(("true", "false"))
    if invalid.any():
        position = int(invalid.to_numpy().nonzero()[0][0])
        index = series.index[position]
        raise ValueError(
            f"Valor booleano inválido em {column}, índice {index!r}: {series.iloc[position]!r}"
        )
    return normalized.eq("true")


def evaluate_df(predictions: pd.DataFrame) -> dict[str, Any]:
    """Evaluate classification and verifier columns from an in-memory DataFrame."""

    if predictions.empty:
        raise ValueError("O DataFrame de predições não contém linhas.")

    required = {"gold", "pred", *VERIFIER_COLUMNS}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Colunas ausentes: {', '.join(sorted(missing))}")

    invalid_gold = ~predictions["gold"].isin(LABELS)
    if invalid_gold.any():
        position = int(invalid_gold.to_numpy().nonzero()[0][0])
        index = predictions.index[position]
        value = predictions["gold"].iloc[position]
        raise ValueError(f"Gold inválido no índice {index!r}: {value!r}")

    checks = predictions.loc[:, list(VERIFIER_COLUMNS)].copy()
    for column in VERIFIER_COLUMNS:
        checks[column] = _boolean_series(checks[column], column)

    return {
        "n_examples": int(len(predictions)),
        "classification": _classification_metrics(predictions),
        "verification": {
            "valid_output_rate": float(checks["valid_schema"].mean()),
            "constraint_satisfaction_rate": {
                column: float(checks[column].mean()) for column in VERIFIER_COLUMNS
            },
            "global_constraint_satisfaction_rate": float(checks.to_numpy().mean()),
            "all_constraints_pass_rate": float(checks.all(axis="columns").mean()),
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Calcula métricas do baseline verificável.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("outputs/classifications.csv"),
    )
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_path = args.output or args.input.with_suffix(".metrics.json")
    try:
        predictions = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("O CSV de predições não contém linhas.") from exc
    metrics = evaluate_df(predictions)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(metrics, ensure_ascii=False, indent=2)
    output_path.write_text(f"{rendered}\n", encoding="utf-8")
    print(rendered)
    print(f"Métricas salvas em {output_path}")


if __name__ == "__main__":
    main()
