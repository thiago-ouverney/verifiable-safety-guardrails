"""Build an auditable preflight inventory of natural DPO preference candidates.

The builder is deliberately limited to ``train_structured_v1.csv``. It does
not synthesize corruptions, train a model, or promote any row to the final B3
or B4 datasets. Its output is evidence for deciding which reviewed model
responses can be reused and which controlled synthetic negatives are missing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from prompts import structured_generation_messages
from schemas import SCHEMA_VERSION, OffensiveLanguageAnalysis
from verifiers import VerificationResult, verify_output

CONTRACT_VERSION = "dpo-natural-preference-preflight-v1"
GENERATOR_VERSION = "natural-candidates-v1"
PROMPT_VERSION = "ptbr-offensive-dpo-structured-v1"
POLICY_VERSION = "hybrid-natural-synthetic-candidate-v1"
SEED = 42

ANALYSIS_FIELDS = (
    "target",
    "target_type",
    "attack",
    "evidence",
    "context",
    "decision",
)
PRIMARY_VERIFIERS = (
    "evidence_consistency",
    "target_required",
    "offensive_requires_attack",
    "non_offensive_consistency",
)

INVENTORY_COLUMNS = (
    "candidate_id",
    "example_id",
    "split",
    "gold_label",
    "human_review_status",
    "human_selected_candidate",
    "candidate_slots",
    "candidate_sources",
    "review_evidence",
    "chosen_json",
    "rejected_json",
    "differs_from_chosen",
    "decision_matches_gold",
    "valid_schema",
    "all_constraints_pass",
    "formal_failure_fields",
    "changed_fields",
    "condition_candidate",
    "eligibility_status",
    "exclusion_reason",
    "audit_status",
    "source_gold_hash",
    "chosen_hash",
    "rejected_hash",
    "chosen_verification",
    "rejected_verification",
)

PAIR_COLUMNS = (
    "pair_id",
    "example_id",
    "split",
    "gold_label",
    "condition_candidate",
    "prompt_version",
    "schema_version",
    "policy_version",
    "generator_version",
    "seed",
    "prompt",
    "chosen_json",
    "rejected_json",
    "negative_origin",
    "review_evidence",
    "candidate_slots",
    "candidate_sources",
    "corruption_operator",
    "corruption_family",
    "changed_fields",
    "formal_failure_fields",
    "source_gold_hash",
    "chosen_hash",
    "rejected_hash",
    "chosen_verification",
    "rejected_verification",
    "audit_status",
    "final_dpo_eligible",
)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _analysis_json(analysis: OffensiveLanguageAnalysis) -> str:
    return _canonical_json(analysis.model_dump(mode="json"))


def _verification_json(verification: VerificationResult) -> str:
    payload = verification.checks_dict()
    if verification.schema_error:
        payload["schema_error"] = verification.schema_error
    return _canonical_json(payload)


def _cell(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value)


def _require_columns(frame: pd.DataFrame, required: set[str], source: Path) -> None:
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{source}: colunas ausentes: {', '.join(sorted(missing))}")


def _read_unique_csv(path: Path, required: set[str]) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"id": "string"}, keep_default_na=False)
    _require_columns(frame, required, path)
    frame["id"] = frame["id"].astype(str).str.strip()
    if frame["id"].eq("").any():
        raise ValueError(f"{path}: contém id vazio")
    if frame["id"].duplicated().any():
        raise ValueError(f"{path}: contém IDs duplicados")
    return frame


def _load_sources(
    train_path: Path,
    review_package_path: Path,
    human_validation_path: Path,
) -> pd.DataFrame:
    if train_path.name != "train_structured_v1.csv":
        raise ValueError(
            f"STOP: o preflight aceita somente train_structured_v1.csv; recebido {train_path.name}."
        )

    train = _read_unique_csv(
        train_path,
        {"id", "text", "gold", "analysis_json"},
    )
    candidate_columns = {
        f"candidate_{slot}_{field}"
        for slot in ("a", "b")
        for field in ("target", "target_type", "attack", "context", "evidence", "pred")
    }
    candidate_columns.update(
        {
            "id",
            "candidate_a_source",
            "candidate_b_source",
        }
    )
    package = _read_unique_csv(review_package_path, candidate_columns)
    validation = _read_unique_csv(
        human_validation_path,
        {"id", "human_review_status", "human_selected_candidate"},
    )
    package = package.loc[:, sorted(candidate_columns)].copy()
    validation = validation.loc[:, ["id", "human_review_status", "human_selected_candidate"]].copy()

    train_ids = set(train["id"])
    for source, name in ((package, "review package"), (validation, "human validation")):
        missing_ids = train_ids - set(source["id"])
        if missing_ids:
            preview = sorted(missing_ids)[:10]
            raise ValueError(f"{name}: faltam {len(missing_ids)} IDs de train: {preview}")

    train = train.loc[:, ["id", "text", "gold", "analysis_json"]].copy()
    train["gold"] = pd.to_numeric(train["gold"], errors="raise").astype(int)
    if not set(train["gold"].unique()).issubset({0, 1}):
        raise ValueError("train_structured_v1.csv contém gold fora de {0, 1}")
    train["gold_label"] = train["gold"].map({0: "non_offensive", 1: "offensive"})

    package = package.loc[package["id"].isin(train_ids)].copy()
    validation = validation.loc[validation["id"].isin(train_ids)].copy()
    merged = train.merge(package, on="id", how="left", validate="one_to_one")
    merged = merged.merge(validation, on="id", how="left", validate="one_to_one")
    if len(merged) != len(train):
        raise RuntimeError("O merge alterou a população congelada de train")
    return merged


def _candidate_payload(row: dict[str, Any], slot: str) -> dict[str, str]:
    return {
        "target": _cell(row[f"candidate_{slot}_target"]),
        "target_type": _cell(row[f"candidate_{slot}_target_type"]),
        "attack": _cell(row[f"candidate_{slot}_attack"]),
        "evidence": _cell(row[f"candidate_{slot}_evidence"]),
        "context": _cell(row[f"candidate_{slot}_context"]),
        "decision": _cell(row[f"candidate_{slot}_pred"]),
    }


def _candidate_slots(row: dict[str, Any]) -> tuple[str, ...]:
    status = _cell(row["human_review_status"]).strip().lower()
    selected = _cell(row["human_selected_candidate"]).strip().lower()
    if status == "approved":
        if selected == "candidate_a":
            return ("b",)
        if selected == "candidate_b":
            return ("a",)
        raise ValueError(f"{row['id']}: approved sem candidato A/B selecionado")
    if status == "corrected":
        if selected != "human_synthesis":
            raise ValueError(f"{row['id']}: corrected sem human_synthesis")
        return ("a", "b")
    raise ValueError(f"{row['id']}: train estruturado contém status humano inesperado {status!r}")


def _changed_fields(
    chosen: OffensiveLanguageAnalysis,
    rejected: OffensiveLanguageAnalysis | None,
) -> list[str]:
    if rejected is None:
        return []
    chosen_payload = chosen.model_dump(mode="json")
    rejected_payload = rejected.model_dump(mode="json")
    return [field for field in ANALYSIS_FIELDS if chosen_payload[field] != rejected_payload[field]]


def _failure_fields(verification: VerificationResult) -> list[str]:
    checks = verification.checks_dict()
    return [field for field in PRIMARY_VERIFIERS if not checks[field]]


def _exclusion_reason(
    *,
    valid_schema: bool,
    differs_from_chosen: bool,
    decision_matches_gold: bool,
) -> str:
    if not valid_schema:
        return "invalid_schema"
    if not differs_from_chosen:
        return "equivalent_to_chosen"
    if not decision_matches_gold:
        return "decision_mismatch"
    return ""


def _audit_status(
    human_status: str,
    eligible: bool,
    all_constraints_pass: bool,
) -> str:
    if not eligible:
        return "excluded"
    if human_status == "corrected":
        return "human_rejected_candidate"
    if all_constraints_pass:
        return "needs_semantic_audit"
    return "verifier_confirmed_preference"


def build_natural_preference_preflight(
    train_path: Path,
    review_package_path: Path,
    human_validation_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build the train-only inventory, eligible pair candidates and coverage table."""

    merged = _load_sources(train_path, review_package_path, human_validation_path)
    inventory_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []

    for source in merged.to_dict(orient="records"):
        example_id = _cell(source["id"])
        text = _cell(source["text"])
        gold_label = _cell(source["gold_label"])
        human_status = _cell(source["human_review_status"]).strip().lower()
        selected = _cell(source["human_selected_candidate"]).strip().lower()

        try:
            chosen = OffensiveLanguageAnalysis.model_validate_json(source["analysis_json"])
        except Exception as exc:
            raise ValueError(f"{example_id}: chosen analysis_json inválido") from exc
        chosen_verification = verify_output(text, chosen)
        if not chosen_verification.all_constraints_pass:
            raise ValueError(f"{example_id}: chosen falha nos verificadores")
        if chosen.decision.value != gold_label:
            raise ValueError(f"{example_id}: chosen diverge do gold binário")

        chosen_json = _analysis_json(chosen)
        chosen_hash = _sha256_bytes(chosen_json.encode("utf-8"))
        source_gold_hash = _sha256_bytes(
            _canonical_json(
                {
                    "example_id": example_id,
                    "text": text,
                    "gold_label": gold_label,
                    "chosen_json": chosen_json,
                }
            ).encode("utf-8")
        )

        candidates_by_hash: dict[str, dict[str, Any]] = {}
        for slot in _candidate_slots(source):
            raw_candidate = _candidate_payload(source, slot)
            rejected_verification = verify_output(text, raw_candidate)
            rejected = rejected_verification.analysis
            rejected_json = (
                _analysis_json(rejected) if rejected is not None else _canonical_json(raw_candidate)
            )
            rejected_hash = _sha256_bytes(rejected_json.encode("utf-8"))
            if rejected_hash in candidates_by_hash:
                candidates_by_hash[rejected_hash]["slots"].append(slot)
                candidates_by_hash[rejected_hash]["sources"].append(
                    _cell(source[f"candidate_{slot}_source"])
                )
                continue
            candidates_by_hash[rejected_hash] = {
                "slots": [slot],
                "sources": [_cell(source[f"candidate_{slot}_source"])],
                "json": rejected_json,
                "hash": rejected_hash,
                "analysis": rejected,
                "verification": rejected_verification,
            }

        for candidate in candidates_by_hash.values():
            rejected = candidate["analysis"]
            verification = candidate["verification"]
            rejected_json = candidate["json"]
            rejected_hash = candidate["hash"]
            valid_schema = verification.valid_schema
            differs_from_chosen = rejected_hash != chosen_hash
            decision_matches_gold = bool(rejected and rejected.decision.value == gold_label)
            eligible = valid_schema and differs_from_chosen and decision_matches_gold
            condition_candidate = (
                "B3" if eligible and verification.all_constraints_pass else "B4" if eligible else ""
            )
            failure_fields = _failure_fields(verification)
            changed_fields = _changed_fields(chosen, rejected)
            exclusion_reason = _exclusion_reason(
                valid_schema=valid_schema,
                differs_from_chosen=differs_from_chosen,
                decision_matches_gold=decision_matches_gold,
            )
            slots = sorted(candidate["slots"])
            sources = sorted(set(filter(None, candidate["sources"])))
            review_evidence = (
                "human_synthesis_replaced_candidates"
                if human_status == "corrected"
                else "human_selected_alternative_candidate"
            )
            audit_status = _audit_status(
                human_status,
                eligible,
                verification.all_constraints_pass,
            )
            candidate_id = _sha256_bytes(
                f"{CONTRACT_VERSION}|{example_id}|{rejected_hash}".encode()
            )[:24]

            inventory_rows.append(
                {
                    "candidate_id": candidate_id,
                    "example_id": example_id,
                    "split": "train",
                    "gold_label": gold_label,
                    "human_review_status": human_status,
                    "human_selected_candidate": selected,
                    "candidate_slots": "|".join(f"candidate_{slot}" for slot in slots),
                    "candidate_sources": "|".join(sources),
                    "review_evidence": review_evidence,
                    "chosen_json": chosen_json,
                    "rejected_json": rejected_json,
                    "differs_from_chosen": differs_from_chosen,
                    "decision_matches_gold": decision_matches_gold,
                    "valid_schema": valid_schema,
                    "all_constraints_pass": verification.all_constraints_pass,
                    "formal_failure_fields": "|".join(failure_fields),
                    "changed_fields": "|".join(changed_fields),
                    "condition_candidate": condition_candidate,
                    "eligibility_status": "eligible_preflight" if eligible else "excluded",
                    "exclusion_reason": exclusion_reason,
                    "audit_status": audit_status,
                    "source_gold_hash": source_gold_hash,
                    "chosen_hash": chosen_hash,
                    "rejected_hash": rejected_hash,
                    "chosen_verification": _verification_json(chosen_verification),
                    "rejected_verification": _verification_json(verification),
                }
            )

            if not eligible:
                continue
            pair_id = _sha256_bytes(
                f"natural-pair-v1|{example_id}|{chosen_hash}|{rejected_hash}".encode()
            )[:24]
            pair_rows.append(
                {
                    "pair_id": pair_id,
                    "example_id": example_id,
                    "split": "train",
                    "gold_label": gold_label,
                    "condition_candidate": condition_candidate,
                    "prompt_version": PROMPT_VERSION,
                    "schema_version": SCHEMA_VERSION,
                    "policy_version": POLICY_VERSION,
                    "generator_version": GENERATOR_VERSION,
                    "seed": SEED,
                    "prompt": _canonical_json({"messages": structured_generation_messages(text)}),
                    "chosen_json": chosen_json,
                    "rejected_json": rejected_json,
                    "negative_origin": "natural_ai_error",
                    "review_evidence": review_evidence,
                    "candidate_slots": "|".join(f"candidate_{slot}" for slot in slots),
                    "candidate_sources": "|".join(sources),
                    "corruption_operator": "observed_model_error",
                    "corruption_family": (
                        "natural_semantic_preference"
                        if condition_candidate == "B3"
                        else "natural_verifier_failure"
                    ),
                    "changed_fields": "|".join(changed_fields),
                    "formal_failure_fields": "|".join(failure_fields),
                    "source_gold_hash": source_gold_hash,
                    "chosen_hash": chosen_hash,
                    "rejected_hash": rejected_hash,
                    "chosen_verification": _verification_json(chosen_verification),
                    "rejected_verification": _verification_json(verification),
                    "audit_status": audit_status,
                    "final_dpo_eligible": False,
                }
            )

    inventory = pd.DataFrame.from_records(inventory_rows, columns=INVENTORY_COLUMNS)
    pairs = pd.DataFrame.from_records(pair_rows, columns=PAIR_COLUMNS)
    if inventory["candidate_id"].duplicated().any():
        raise RuntimeError("candidate_id duplicado no inventário")
    if pairs["pair_id"].duplicated().any():
        raise RuntimeError("pair_id duplicado no preflight")
    if set(inventory["split"]) != {"train"} or set(pairs["split"]) != {"train"}:
        raise RuntimeError("O preflight contém split diferente de train")

    coverage_rows: list[dict[str, Any]] = []
    for field in ANALYSIS_FIELDS:
        count = int(
            pairs["changed_fields"]
            .str.split("|")
            .map(lambda values, current=field: current in values)
            .sum()
        )
        coverage_rows.append(
            {
                "condition_candidate": "B3+B4",
                "coverage_dimension": "changed_field",
                "category": field,
                "eligible_pairs": count,
                "coverage_present": count > 0,
                "synthetic_gap": False,
            }
        )
    b4 = pairs.loc[pairs["condition_candidate"].eq("B4")]
    for verifier in PRIMARY_VERIFIERS:
        count = int(
            b4["formal_failure_fields"]
            .str.split("|")
            .map(lambda values, current=verifier: current in values)
            .sum()
        )
        coverage_rows.append(
            {
                "condition_candidate": "B4",
                "coverage_dimension": "verifier_failure",
                "category": verifier,
                "eligible_pairs": count,
                "coverage_present": count > 0,
                "synthetic_gap": count == 0,
            }
        )
    coverage = pd.DataFrame.from_records(coverage_rows)

    exclusion_counts = Counter(
        inventory.loc[
            inventory["eligibility_status"].eq("excluded"),
            "exclusion_reason",
        ]
    )
    failure_counts = Counter()
    for value in pairs.loc[pairs["condition_candidate"].eq("B4"), "formal_failure_fields"]:
        failure_counts.update(filter(None, value.split("|")))
    report = {
        "contract_version": CONTRACT_VERSION,
        "generator_version": GENERATOR_VERSION,
        "policy_version": POLICY_VERSION,
        "prompt_version": PROMPT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "seed": SEED,
        "status": "provisional_preflight_not_train_ready",
        "split_policy": "train_only",
        "inputs": {
            "train": {
                "path": str(train_path.resolve()),
                "sha256": _sha256_file(train_path),
                "rows": len(merged),
            },
            "review_package": {
                "path": str(review_package_path.resolve()),
                "sha256": _sha256_file(review_package_path),
            },
            "human_validation": {
                "path": str(human_validation_path.resolve()),
                "sha256": _sha256_file(human_validation_path),
            },
        },
        "inventory_rows": len(inventory),
        "eligible_pair_candidates": len(pairs),
        "condition_candidates": {
            key: int(value)
            for key, value in pairs["condition_candidate"].value_counts().sort_index().items()
        },
        "human_review_status": {
            key: int(value)
            for key, value in pairs["review_evidence"].value_counts().sort_index().items()
        },
        "audit_status": {
            key: int(value)
            for key, value in pairs["audit_status"].value_counts().sort_index().items()
        },
        "excluded": dict(sorted(exclusion_counts.items())),
        "b4_failure_coverage": dict(sorted(failure_counts.items())),
        "final_dpo_eligible_rows": 0,
        "promotion_requirements": [
            "canonical_method_accepts_hybrid_natural_and_synthetic_negatives",
            "semantic_audit_completed_for_approved_unselected_candidates",
            "controlled_synthetic_coverage_completed",
            "B3_B4_volume_and_token_budget_balanced",
            "adapter_B2b_accepted_before_DPO_training",
        ],
    }
    return inventory, pairs, coverage, report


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


def materialize_natural_preference_preflight(
    train_path: Path,
    review_package_path: Path,
    human_validation_path: Path,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build and persist immutable CSVs plus their deterministic manifest."""

    inventory, pairs, coverage, report = build_natural_preference_preflight(
        train_path,
        review_package_path,
        human_validation_path,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    inventory_path = output_dir / "natural_candidate_inventory_v1.csv"
    pairs_path = output_dir / "natural_preference_pairs_preflight_v1.csv"
    coverage_path = output_dir / "natural_coverage_preflight_v1.csv"
    payloads = {
        inventory_path: _dataframe_bytes(inventory),
        pairs_path: _dataframe_bytes(pairs),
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
            (inventory_path, inventory),
            (pairs_path, pairs),
            (coverage_path, coverage),
        )
    }
    manifest_path = output_dir / "natural_preference_manifest_v1.json"
    manifest_payload = (
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    _write_immutable(manifest_path, manifest_payload)
    return inventory, pairs, coverage, report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--review-package", required=True, type=Path)
    parser.add_argument("--human-validation", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    _, _, _, report = materialize_natural_preference_preflight(
        args.train,
        args.review_package,
        args.human_validation,
        args.output_dir,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
