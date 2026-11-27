"""Build the final train-only DPO-V preference dataset from the human gold."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from prompts import structured_generation_messages
from schemas import SCHEMA_VERSION, OffensiveLanguageAnalysis
from verifiers import VerificationResult, verify_output

CONTRACT_VERSION = "dpo-verifiable-preferences-v1"
GENERATOR_VERSION = "deterministic-single-verifier-corruption-v1"
POLICY_VERSION = "dpo-v-rules-v1"
PROMPT_VERSION = "ptbr-offensive-dpo-structured-v1"
CONDITION_ID = "DPO_V_STRUCTURED"
BASE_CHECKPOINT = "Qwen/Qwen2.5-7B-Instruct"
SEED = 42

EXPECTED_SOURCE_NAME = "train_structured_v1.csv"
EXPECTED_SOURCE_SHA256 = "4e13d2ed1d87a46cbc73cc55303c8cfde8940a96a828e04169e5de1a0476fb5a"
EXPECTED_ROWS = 5_323
EXPECTED_LABEL_COUNTS = {"offensive": 2_594, "non_offensive": 2_729}

PRIMARY_VERIFIERS = (
    "evidence_consistency",
    "target_required",
    "offensive_requires_attack",
    "non_offensive_consistency",
)

OFFENSIVE_OPERATORS = (
    "missing_offensive_evidence",
    "missing_target_with_attack",
    "missing_attack_for_offensive",
)
NON_OFFENSIVE_OPERATORS = (
    "unexpected_nonoffensive_evidence",
    "direct_attack_nonoffensive",
)
OPERATOR_EXPECTED_FAILURE = {
    "missing_offensive_evidence": "evidence_consistency",
    "missing_target_with_attack": "target_required",
    "missing_attack_for_offensive": "offensive_requires_attack",
    "unexpected_nonoffensive_evidence": "evidence_consistency",
    "direct_attack_nonoffensive": "non_offensive_consistency",
}
OPERATOR_ALLOWED_FIELDS = {
    "missing_offensive_evidence": {"evidence"},
    "missing_target_with_attack": {"target", "target_type"},
    "missing_attack_for_offensive": {"attack"},
    "unexpected_nonoffensive_evidence": {"evidence"},
    "direct_attack_nonoffensive": {"target", "target_type", "attack", "context"},
}
GENERIC_TARGETS = (
    ("pessoa interpelada", "individual"),
    ("pessoa mencionada", "individual"),
    ("pessoa não identificada", "individual"),
    ("interlocutor", "individual"),
    ("alvo implícito não especificado", "other"),
)

PAIR_COLUMNS = (
    "pair_id",
    "example_id",
    "split",
    "gold_label",
    "condition_id",
    "base_checkpoint",
    "reference_checkpoint",
    "prompt_version",
    "schema_version",
    "policy_version",
    "generator_version",
    "seed",
    "prompt",
    "chosen",
    "rejected",
    "negative_origin",
    "corruption_operator",
    "corruption_family",
    "changed_fields",
    "expected_failure",
    "formal_failure_fields",
    "source_gold_hash",
    "chosen_hash",
    "rejected_hash",
    "chosen_verification",
    "rejected_verification",
    "validation_status",
    "final_dpo_eligible",
)
EXCLUSION_COLUMNS = (
    "example_id",
    "reason",
    "detail",
)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_score(namespace: str, example_id: str) -> str:
    return _sha256_bytes(f"{namespace}|seed={SEED}|id={example_id}".encode())


def _compact_json(payload: Any, *, sort_keys: bool = False) -> str:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=sort_keys,
        separators=(",", ":"),
    )


def _analysis_json(analysis: OffensiveLanguageAnalysis) -> str:
    return _compact_json(analysis.model_dump(mode="json"))


def _verification_json(verification: VerificationResult) -> str:
    payload = verification.checks_dict()
    if verification.schema_error:
        payload["schema_error"] = verification.schema_error
    return _compact_json(payload, sort_keys=True)


def _failed_verifiers(verification: VerificationResult) -> list[str]:
    return [
        verifier
        for verifier in PRIMARY_VERIFIERS
        if not bool(getattr(verification, verifier))
    ]


def _changed_fields(chosen: dict[str, Any], rejected: dict[str, Any]) -> list[str]:
    return sorted(field for field in chosen if chosen[field] != rejected[field])


def _load_source(path: Path) -> pd.DataFrame:
    if path.name != EXPECTED_SOURCE_NAME:
        raise ValueError(
            f"STOP: DPO-V aceita somente {EXPECTED_SOURCE_NAME}; recebido {path.name}."
        )
    source_hash = _sha256_file(path)
    if source_hash != EXPECTED_SOURCE_SHA256:
        raise ValueError(
            "STOP: o hash do treino estruturado diverge do gold congelado: "
            f"{source_hash}."
        )
    frame = pd.read_csv(path, dtype={"id": "string"})
    required = {"id", "text", "gold", "analysis_json"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Colunas ausentes em {path}: {', '.join(sorted(missing))}")
    frame = frame.loc[:, ["id", "text", "gold", "analysis_json"]].copy()
    if len(frame) != EXPECTED_ROWS:
        raise ValueError(f"STOP: esperado {EXPECTED_ROWS} linhas; recebido {len(frame)}.")
    if frame.isna().any().any():
        raise ValueError("STOP: o treino estruturado contém valores ausentes.")
    frame["id"] = frame["id"].astype(str).str.strip()
    frame["text"] = frame["text"].astype(str)
    if frame["id"].eq("").any() or frame["text"].str.strip().eq("").any():
        raise ValueError("STOP: o treino estruturado contém ID ou texto vazio.")
    if frame["id"].duplicated().any():
        raise ValueError("STOP: o treino estruturado contém IDs duplicados.")
    numeric_gold = pd.to_numeric(frame["gold"], errors="raise").astype(int)
    if not set(numeric_gold.unique()).issubset({0, 1}):
        raise ValueError("STOP: gold fora de {0, 1}.")
    frame["gold_label"] = numeric_gold.map({0: "non_offensive", 1: "offensive"})
    counts = frame["gold_label"].value_counts().to_dict()
    if counts != EXPECTED_LABEL_COUNTS:
        raise ValueError(
            f"STOP: distribuição esperada {EXPECTED_LABEL_COUNTS}; recebida {counts}."
        )
    return frame


def _operator_assignment(frame: pd.DataFrame) -> dict[str, str]:
    assignment: dict[str, str] = {}
    operators_by_label = {
        "offensive": OFFENSIVE_OPERATORS,
        "non_offensive": NON_OFFENSIVE_OPERATORS,
    }
    for label, operators in operators_by_label.items():
        ids = frame.loc[frame["gold_label"].eq(label), "id"].astype(str).tolist()
        ids.sort(key=lambda value: _stable_score(f"operator:{label}", value))
        for position, example_id in enumerate(ids):
            assignment[example_id] = operators[position % len(operators)]
    if len(assignment) != len(frame):
        raise RuntimeError("STOP: nem todos os IDs receberam um operador DPO-V.")
    return assignment


def _generic_target(example_id: str) -> tuple[str, str]:
    score = int(_stable_score("generic-target", example_id), 16)
    return GENERIC_TARGETS[score % len(GENERIC_TARGETS)]


def _apply_operator(
    operator: str,
    example_id: str,
    text: str,
    chosen: dict[str, Any],
) -> dict[str, Any]:
    rejected = dict(chosen)
    if operator == "missing_offensive_evidence":
        rejected["evidence"] = ""
    elif operator == "missing_target_with_attack":
        rejected["target"] = ""
        rejected["target_type"] = "none"
    elif operator == "missing_attack_for_offensive":
        rejected["attack"] = "none"
    elif operator == "unexpected_nonoffensive_evidence":
        span = text.strip()[:80]
        if not span or span not in text:
            raise ValueError("não foi possível extrair evidência literal não vazia")
        rejected["evidence"] = span
    elif operator == "direct_attack_nonoffensive":
        rejected["attack"] = "insult"
        rejected["context"] = "direct_attack"
        if not str(rejected["target"]).strip() or rejected["target_type"] == "none":
            rejected["target"], rejected["target_type"] = _generic_target(example_id)
    else:
        raise ValueError(f"operador DPO-V desconhecido: {operator}")
    return rejected


def _validate_pair(
    *,
    example_id: str,
    text: str,
    gold_label: str,
    operator: str,
    chosen: OffensiveLanguageAnalysis,
    rejected: OffensiveLanguageAnalysis,
) -> tuple[VerificationResult, VerificationResult, list[str], list[str]]:
    chosen_verification = verify_output(text, chosen)
    if not chosen_verification.all_constraints_pass:
        raise ValueError("chosen não passa em todos os verificadores")
    if chosen.decision.value != gold_label:
        raise ValueError("decision do chosen diverge do gold")
    if rejected.decision.value != gold_label:
        raise ValueError("o operador alterou a decisão humana")

    chosen_payload = chosen.model_dump(mode="json")
    rejected_payload = rejected.model_dump(mode="json")
    changed = _changed_fields(chosen_payload, rejected_payload)
    if not changed:
        raise ValueError("chosen e rejected são equivalentes")
    allowed = OPERATOR_ALLOWED_FIELDS[operator]
    if not set(changed).issubset(allowed):
        raise ValueError(f"campos alterados fora do contrato: {changed}")
    if operator == "direct_attack_nonoffensive" and not {"attack", "context"}.issubset(
        changed
    ):
        raise ValueError("direct_attack_nonoffensive deve alterar attack e context")

    rejected_verification = verify_output(text, rejected)
    if not rejected_verification.valid_schema:
        raise ValueError("rejected não preserva o schema")
    failures = _failed_verifiers(rejected_verification)
    expected_failure = OPERATOR_EXPECTED_FAILURE[operator]
    if failures != [expected_failure]:
        raise ValueError(
            f"falhas esperadas [{expected_failure}], mas foram observadas {failures}"
        )
    return chosen_verification, rejected_verification, changed, failures


def build_dpo_v_dataset(
    train_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build all 5,323 deterministic preference pairs and their manifest data."""

    source = _load_source(train_path)
    assignments = _operator_assignment(source)
    pair_rows: list[dict[str, Any]] = []
    exclusion_rows: list[dict[str, str]] = []

    for row in source.itertuples(index=False):
        example_id = str(row.id)
        text = str(row.text)
        gold_label = str(row.gold_label)
        operator = assignments[example_id]
        try:
            chosen = OffensiveLanguageAnalysis.model_validate_json(row.analysis_json)
            rejected_payload = _apply_operator(
                operator,
                example_id,
                text,
                chosen.model_dump(mode="json"),
            )
            rejected = OffensiveLanguageAnalysis.model_validate(rejected_payload)
            chosen_check, rejected_check, changed, failures = _validate_pair(
                example_id=example_id,
                text=text,
                gold_label=gold_label,
                operator=operator,
                chosen=chosen,
                rejected=rejected,
            )
        except Exception as exc:
            exclusion_rows.append(
                {
                    "example_id": example_id,
                    "reason": "automated_gate_failed",
                    "detail": str(exc),
                }
            )
            continue

        chosen_json = _analysis_json(chosen)
        rejected_json = _analysis_json(rejected)
        chosen_hash = _sha256_bytes(chosen_json.encode("utf-8"))
        rejected_hash = _sha256_bytes(rejected_json.encode("utf-8"))
        source_gold_hash = _sha256_bytes(
            _compact_json(
                {
                    "example_id": example_id,
                    "text": text,
                    "gold_label": gold_label,
                    "chosen": chosen_json,
                },
                sort_keys=True,
            ).encode("utf-8")
        )
        pair_id = _sha256_bytes(
            f"{CONTRACT_VERSION}|{example_id}|{operator}|{chosen_hash}|{rejected_hash}".encode()
        )[:24]
        pair_rows.append(
            {
                "pair_id": pair_id,
                "example_id": example_id,
                "split": "train",
                "gold_label": gold_label,
                "condition_id": CONDITION_ID,
                "base_checkpoint": BASE_CHECKPOINT,
                "reference_checkpoint": BASE_CHECKPOINT,
                "prompt_version": PROMPT_VERSION,
                "schema_version": SCHEMA_VERSION,
                "policy_version": POLICY_VERSION,
                "generator_version": GENERATOR_VERSION,
                "seed": SEED,
                "prompt": _compact_json(structured_generation_messages(text)),
                "chosen": chosen_json,
                "rejected": rejected_json,
                "negative_origin": "deterministic_verifier_corruption",
                "corruption_operator": operator,
                "corruption_family": "single_verifier_failure",
                "changed_fields": "|".join(changed),
                "expected_failure": failures[0],
                "formal_failure_fields": "|".join(failures),
                "source_gold_hash": source_gold_hash,
                "chosen_hash": chosen_hash,
                "rejected_hash": rejected_hash,
                "chosen_verification": _verification_json(chosen_check),
                "rejected_verification": _verification_json(rejected_check),
                "validation_status": "automated_rules_accepted",
                "final_dpo_eligible": True,
            }
        )

    pairs = pd.DataFrame.from_records(pair_rows, columns=PAIR_COLUMNS)
    exclusions = pd.DataFrame.from_records(exclusion_rows, columns=EXCLUSION_COLUMNS)
    if not exclusions.empty:
        details = exclusions.head(10).to_dict(orient="records")
        raise RuntimeError(f"STOP: {len(exclusions)} linhas falharam nos gates: {details}")
    _validate_complete_frame(pairs)
    coverage = _coverage_frame(pairs)
    report = _manifest_data(train_path, pairs, exclusions, coverage)
    return pairs, exclusions, coverage, report


def _validate_complete_frame(pairs: pd.DataFrame) -> None:
    if len(pairs) != EXPECTED_ROWS:
        raise RuntimeError(f"STOP: DPO-V deveria conter {EXPECTED_ROWS} pares.")
    if pairs["pair_id"].duplicated().any() or pairs["example_id"].duplicated().any():
        raise RuntimeError("STOP: pair_id ou example_id duplicado em DPO-V.")
    if set(pairs["split"]) != {"train"}:
        raise RuntimeError("STOP: DPO-V contém split diferente de train.")
    if not pairs["final_dpo_eligible"].all():
        raise RuntimeError("STOP: DPO-V contém par não elegível.")
    if not pairs["chosen_hash"].ne(pairs["rejected_hash"]).all():
        raise RuntimeError("STOP: DPO-V contém chosen idêntico ao rejected.")
    label_counts = pairs["gold_label"].value_counts().to_dict()
    if label_counts != EXPECTED_LABEL_COUNTS:
        raise RuntimeError("STOP: DPO-V não preservou a distribuição do treino.")
    expected_operators = set(OFFENSIVE_OPERATORS + NON_OFFENSIVE_OPERATORS)
    if set(pairs["corruption_operator"]) != expected_operators:
        raise RuntimeError("STOP: DPO-V não cobre todos os operadores congelados.")


def _coverage_frame(pairs: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for label, count in pairs["gold_label"].value_counts().sort_index().items():
        rows.append(
            {"dimension": "gold_label", "category": label, "pairs": int(count)}
        )
    for operator, count in pairs["corruption_operator"].value_counts().sort_index().items():
        rows.append(
            {"dimension": "corruption_operator", "category": operator, "pairs": int(count)}
        )
    for verifier, count in pairs["expected_failure"].value_counts().sort_index().items():
        rows.append(
            {"dimension": "expected_failure", "category": verifier, "pairs": int(count)}
        )
    return pd.DataFrame.from_records(rows, columns=("dimension", "category", "pairs"))


def _manifest_data(
    train_path: Path,
    pairs: pd.DataFrame,
    exclusions: pd.DataFrame,
    coverage: pd.DataFrame,
) -> dict[str, Any]:
    return {
        "contract_version": CONTRACT_VERSION,
        "generator_version": GENERATOR_VERSION,
        "policy_version": POLICY_VERSION,
        "prompt_version": PROMPT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "condition_id": CONDITION_ID,
        "status": "train_ready",
        "split_policy": "train_only",
        "seed": SEED,
        "base_checkpoint": BASE_CHECKPOINT,
        "reference_checkpoint": BASE_CHECKPOINT,
        "starts_from_sft_adapter": False,
        "human_audit_required": False,
        "preference_source": "human_gold_chosen_plus_deterministic_verifier_rejected",
        "input": {
            "path": str(train_path.resolve()),
            "sha256": _sha256_file(train_path),
            "rows": EXPECTED_ROWS,
        },
        "pair_rows": len(pairs),
        "excluded_rows": len(exclusions),
        "unique_example_ids": int(pairs["example_id"].nunique()),
        "label_counts": {
            key: int(value)
            for key, value in pairs["gold_label"].value_counts().sort_index().items()
        },
        "operator_counts": {
            key: int(value)
            for key, value in pairs["corruption_operator"].value_counts().sort_index().items()
        },
        "failure_counts": {
            key: int(value)
            for key, value in pairs["expected_failure"].value_counts().sort_index().items()
        },
        "coverage_rows": len(coverage),
        "automated_gates": [
            "canonical_train_source_hash",
            "chosen_schema_and_all_verifiers_pass",
            "decision_preserved",
            "authorized_fields_only",
            "rejected_schema_valid",
            "exactly_one_expected_verifier_failure",
            "unique_pair_and_example_ids",
            "full_train_coverage",
            "deterministic_seed42_assignment",
            "immutable_idempotent_outputs",
        ],
        "limitations": [
            "synthetic_rejected_is_not_an_observed_human_pairwise_preference",
            "non_offensive_consistency_uses_a_coupled_rule_based_corruption",
            "formal_validation_does_not_prove_naturalistic_model_error",
        ],
    }


def _dataframe_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8")


def _write_immutable(path: Path, payload: bytes) -> None:
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(
                f"STOP: {path} já existe com conteúdo diferente; incremente a versão."
            )
        return
    path.write_bytes(payload)


def materialize_dpo_v_dataset(
    train_path: Path,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build and persist immutable DPO-V CSVs plus their deterministic manifest."""

    pairs, exclusions, coverage, report = build_dpo_v_dataset(train_path)
    report = persist_dpo_v_dataset(
        pairs=pairs,
        exclusions=exclusions,
        coverage=coverage,
        report=report,
        output_dir=output_dir,
    )
    return pairs, exclusions, coverage, report


def persist_dpo_v_dataset(
    *,
    pairs: pd.DataFrame,
    exclusions: pd.DataFrame,
    coverage: pd.DataFrame,
    report: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Persist an already validated in-memory DPO-V build without regenerating it."""

    output_dir.mkdir(parents=True, exist_ok=True)
    pairs_path = output_dir / "dpo_v_train_v1.csv"
    exclusions_path = output_dir / "dpo_v_exclusions_v1.csv"
    coverage_path = output_dir / "dpo_v_coverage_v1.csv"
    payloads = {
        pairs_path: _dataframe_bytes(pairs),
        exclusions_path: _dataframe_bytes(exclusions),
        coverage_path: _dataframe_bytes(coverage),
    }
    for path, payload in payloads.items():
        _write_immutable(path, payload)

    report["outputs"] = {
        path.name: {
            "path": str(path.resolve()),
            "rows": len(frame),
            "sha256": _sha256_bytes(payloads[path]),
        }
        for path, frame in (
            (pairs_path, pairs),
            (exclusions_path, exclusions),
            (coverage_path, coverage),
        )
    }
    manifest_path = output_dir / "dpo_v_manifest_v1.json"
    manifest_payload = (
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    _write_immutable(manifest_path, manifest_payload)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    _, _, _, report = materialize_dpo_v_dataset(args.train, args.output_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
