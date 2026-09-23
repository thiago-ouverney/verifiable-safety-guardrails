"""Compute classification and deterministic-constraint metrics."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

LABELS = ("hate", "non_hate")
VERIFIER_COLUMNS = (
    "valid_schema",
    "evidence_in_text",
    "target_required",
    "hate_requires_attack",
    "non_hate_consistency",
)


def parse_bool(value: str, column: str) -> bool:
    normalized = value.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError(f"Valor booleano inválido em {column}: {value!r}")


def _classification_metrics(rows: list[Mapping[str, str]]) -> dict[str, Any]:
    total = len(rows)
    correct = sum(row["gold"] == row["pred"] for row in rows)
    per_class: dict[str, dict[str, float | int]] = {}

    for label in LABELS:
        true_positive = sum(row["gold"] == label and row["pred"] == label for row in rows)
        false_positive = sum(row["gold"] != label and row["pred"] == label for row in rows)
        false_negative = sum(row["gold"] == label and row["pred"] != label for row in rows)
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(row["gold"] == label for row in rows),
        }

    return {
        "accuracy": correct / total,
        "macro_f1": sum(float(per_class[label]["f1"]) for label in LABELS) / len(LABELS),
        "per_class": per_class,
    }


def evaluate_rows(rows: Iterable[Mapping[str, str]]) -> dict[str, Any]:
    materialized = list(rows)
    if not materialized:
        raise ValueError("O CSV de predições não contém linhas.")

    for index, row in enumerate(materialized, start=2):
        missing = {"gold", "pred", *VERIFIER_COLUMNS} - set(row)
        if missing:
            raise ValueError(f"Linha {index}: colunas ausentes: {', '.join(sorted(missing))}")
        if row["gold"] not in LABELS:
            raise ValueError(f"Linha {index}: gold inválido: {row['gold']!r}")

    checks = {
        column: [parse_bool(row[column], column) for row in materialized]
        for column in VERIFIER_COLUMNS
    }
    total = len(materialized)
    satisfied = sum(sum(values) for values in checks.values())
    evaluated = total * len(VERIFIER_COLUMNS)
    all_pass = sum(
        all(checks[column][index] for column in VERIFIER_COLUMNS) for index in range(total)
    )

    return {
        "n_examples": total,
        "classification": _classification_metrics(materialized),
        "verification": {
            "valid_output_rate": sum(checks["valid_schema"]) / total,
            "constraint_satisfaction_rate": {
                column: sum(values) / total for column, values in checks.items()
            },
            "global_constraint_satisfaction_rate": satisfied / evaluated,
            "all_constraints_pass_rate": all_pass / total,
        },
    }


def evaluate_file(input_path: Path) -> dict[str, Any]:
    try:
        predictions = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("O CSV de predições não contém linhas.") from exc

    return evaluate_rows(predictions.to_dict(orient="records"))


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
    metrics = evaluate_file(args.input)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(metrics, ensure_ascii=False, indent=2)
    output_path.write_text(f"{rendered}\n", encoding="utf-8")
    print(rendered)
    print(f"Métricas salvas em {output_path}")


if __name__ == "__main__":
    main()
