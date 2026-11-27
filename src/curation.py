"""Validate the human XLSX gate and materialize reviewed gold and grouped splits."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from review_workbook import HUMAN_COLUMNS, canonical_row_hash, sha256_file
from verifiers import verify_output


class HumanReviewBlocked(ValueError):
    """The workbook is intact but the external human gate is incomplete."""


def _cell(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    return str(value)


def _human_bool(value: Any) -> bool | None:
    normalized = _cell(value).strip().lower()
    if not normalized:
        return None
    if normalized in {"true", "1", "yes", "sim"}:
        return True
    if normalized in {"false", "0", "no", "não", "nao"}:
        return False
    raise ValueError(f"human_ok inválido: {value!r}")


def validate_human_workbook(
    workbook_path: Path,
    manifest_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Reject tampering/pending rows and resolve approved or corrected analyses."""

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    package_path = Path(manifest["package_csv"])
    if not package_path.is_absolute():
        package_path = manifest_path.parent / package_path
    if not package_path.exists():
        raise ValueError(f"Pacote CSV de origem não encontrado: {package_path}")
    if sha256_file(package_path) != manifest["package_sha256"]:
        raise ValueError("O pacote CSV de origem diverge do hash registrado")

    review = pd.read_excel(
        workbook_path,
        sheet_name=manifest.get("review_sheet", "Review"),
        dtype=str,
        keep_default_na=False,
        engine="openpyxl",
    )
    contract_version = manifest.get("contract_version", "human-review-v2")
    human_columns = list(manifest.get("human_columns", HUMAN_COLUMNS))
    immutable_columns = list(manifest["immutable_columns"])
    required = {*immutable_columns, "row_hash", *human_columns}
    missing = required - set(review.columns)
    if missing:
        raise ValueError(f"XLSX sem colunas obrigatórias: {', '.join(sorted(missing))}")
    if review["id"].duplicated().any():
        raise ValueError("XLSX contém IDs duplicados")
    expected_ids = set(manifest["ids"])
    received_ids = set(review["id"].map(_cell))
    if received_ids != expected_ids:
        raise ValueError(
            "Conjunto de IDs alterado; "
            f"ausentes={sorted(expected_ids - received_ids)}; "
            f"extras={sorted(received_ids - expected_ids)}"
        )

    tampered: list[str] = []
    for row in review.to_dict(orient="records"):
        example_id = _cell(row["id"])
        calculated = canonical_row_hash(row, immutable_columns)
        expected = manifest["row_hashes"][example_id]
        if calculated != expected or _cell(row["row_hash"]) != expected:
            tampered.append(example_id)
    if tampered:
        raise ValueError(f"Colunas imutáveis alteradas nos IDs: {tampered}")

    statuses = review["human_review_status"].map(lambda value: _cell(value).strip().lower())
    invalid_statuses = sorted(set(statuses) - {"pending", "approved", "corrected", "rejected"})
    if invalid_statuses:
        raise ValueError(f"human_review_status inválido: {invalid_statuses}")
    pending_ids = review.loc[statuses.eq("pending"), "id"].tolist()
    if pending_ids:
        raise HumanReviewBlocked(
            f"Gate humano incompleto: {len(pending_ids)} linha(s) pending: {pending_ids}"
        )

    validated_rows: list[dict[str, str]] = []
    gold_rows: list[dict[str, str]] = []
    for source in review.to_dict(orient="records"):
        example_id = _cell(source["id"])
        status = _cell(source["human_review_status"]).strip().lower()
        human_ok = _human_bool(source["human_ok"])
        selected_candidate = _cell(source.get("human_selected_candidate")).strip().lower()
        if status == "approved" and human_ok is not True:
            raise ValueError(f"{example_id}: approved exige human_ok=TRUE")
        if status in {"corrected", "rejected"} and human_ok is not False:
            raise ValueError(f"{example_id}: {status} exige human_ok=FALSE")
        if contract_version == "human-review-v3":
            expected_selections = {
                "approved": {"candidate_a", "candidate_b"},
                "corrected": {"human_synthesis"},
                "rejected": {"none"},
            }
            if selected_candidate not in expected_selections[status]:
                expected = ", ".join(sorted(expected_selections[status]))
                raise ValueError(
                    f"{example_id}: {status} exige human_selected_candidate em {{{expected}}}"
                )

        validation = {
            "id": example_id,
            "human_review_status": status,
            "human_ok": str(human_ok).lower(),
            "human_selected_candidate": selected_candidate,
            "resolution_source": "none" if status == "rejected" else status,
            "valid_schema": "false",
            "all_constraints_pass": "false",
            "decision_matches_gold": "false",
            "error": "",
        }
        if status == "rejected":
            validated_rows.append(validation)
            continue

        if status == "approved":
            correction_columns = (
                "human_target",
                "human_target_type",
                "human_attack",
                "human_context",
                "human_evidence",
            )
            correction_values = [_cell(source[column]) for column in correction_columns]
            if any(correction_values):
                raise ValueError(
                    f"{example_id}: approved não pode conter campos human_* de correção"
                )
            if contract_version == "human-review-v3":
                candidate = selected_candidate.removeprefix("candidate_")
                analysis = {
                    "target": _cell(source[f"candidate_{candidate}_target"]),
                    "target_type": _cell(source[f"candidate_{candidate}_target_type"]),
                    "attack": _cell(source[f"candidate_{candidate}_attack"]),
                    "context": _cell(source[f"candidate_{candidate}_context"]),
                    "evidence": _cell(source[f"candidate_{candidate}_evidence"]),
                    "decision": _cell(source[f"candidate_{candidate}_pred"]),
                }
                model_source = _cell(source.get(f"candidate_{candidate}_source"))
                resolution_source = f"human_selected_{model_source or selected_candidate}"
            else:
                analysis = {
                    "target": _cell(source["qwen_review_target"]),
                    "target_type": _cell(source["qwen_review_target_type"]),
                    "attack": _cell(source["qwen_review_attack"]),
                    "context": _cell(source["qwen_review_context"]),
                    "evidence": _cell(source["qwen_review_evidence"]),
                    "decision": _cell(source["qwen_review_pred"]),
                }
                resolution_source = "qwen_review"
        else:
            required_human = ("human_target_type", "human_attack", "human_context")
            missing_human = [column for column in required_human if not _cell(source[column])]
            if missing_human:
                raise ValueError(
                    f"{example_id}: corrected sem campos obrigatórios: {missing_human}"
                )
            analysis = {
                "target": _cell(source["human_target"]),
                "target_type": _cell(source["human_target_type"]),
                "attack": _cell(source["human_attack"]),
                "context": _cell(source["human_context"]),
                "evidence": _cell(source["human_evidence"]),
                "decision": _cell(source["gold"]),
            }
            resolution_source = (
                "human_synthesis" if contract_version == "human-review-v3" else "human_correction"
            )

        verification = verify_output(_cell(source["text"]), analysis)
        decision_matches_gold = bool(
            verification.analysis and verification.analysis.decision.value == _cell(source["gold"])
        )
        if not verification.all_constraints_pass or not decision_matches_gold:
            raise ValueError(
                f"{example_id}: resolução inválida: "
                f"{verification.schema_error or verification.checks_dict()}"
            )

        analysis_json = json.dumps(analysis, ensure_ascii=False, separators=(",", ":"))
        validation.update(
            {
                "resolution_source": resolution_source,
                "valid_schema": "true",
                "all_constraints_pass": "true",
                "decision_matches_gold": "true",
            }
        )
        validated_rows.append(validation)
        gold_rows.append(
            {
                "id": example_id,
                "text": _cell(source["text"]),
                "gold": _cell(source["gold"]),
                "links_post": _cell(source["links_post"]),
                **analysis,
                "analysis_json": analysis_json,
                "resolution_source": resolution_source,
                "human_review_status": status,
                "human_selected_candidate": selected_candidate,
                "human_notes": _cell(source["human_notes"]),
            }
        )

    validated = pd.DataFrame.from_records(validated_rows)
    gold = pd.DataFrame.from_records(gold_rows)
    report = {
        "validated_at_utc": datetime.now(UTC).isoformat(),
        "workbook": str(workbook_path),
        "manifest": str(manifest_path),
        "contract_version": contract_version,
        "total_rows": len(review),
        "approved": int(statuses.eq("approved").sum()),
        "corrected": int(statuses.eq("corrected").sum()),
        "rejected": int(statuses.eq("rejected").sum()),
        "gold_rows": len(gold),
        "immutable_hashes_valid": True,
    }
    return validated, gold, report


def create_grouped_split(
    source_path: Path,
    output_dir: Path,
    *,
    random_state: int = 42,
) -> dict[str, Any]:
    """Create a deterministic 80/10/10 split without links_post leakage."""

    source = pd.read_csv(source_path, dtype={"id": "string"})
    required = {"id", "label_final", "links_post"}
    missing = required - set(source.columns)
    if missing:
        raise ValueError(f"{source_path}: colunas ausentes: {', '.join(sorted(missing))}")
    if source["id"].duplicated().any():
        raise ValueError("A fonte contém IDs duplicados")
    if source["links_post"].isna().any():
        raise ValueError("links_post não pode conter valores ausentes")

    first_split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=random_state)
    train_index, holdout_index = next(
        first_split.split(source, y=source["label_final"], groups=source["links_post"])
    )
    holdout = source.iloc[holdout_index]
    second_split = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=random_state)
    calibration_relative, test_relative = next(
        second_split.split(
            holdout,
            y=holdout["label_final"],
            groups=holdout["links_post"],
        )
    )
    split_by_index = pd.Series(index=source.index, dtype="string")
    split_by_index.iloc[train_index] = "train"
    split_by_index.iloc[holdout_index[calibration_relative]] = "calibration"
    split_by_index.iloc[holdout_index[test_relative]] = "test"
    if split_by_index.isna().any():
        raise RuntimeError("Nem todas as linhas receberam um split")

    assignments = source[["id", "links_post", "label_final"]].copy()
    assignments["split"] = split_by_index
    group_leakage = assignments.groupby("links_post")["split"].nunique().gt(1)
    if group_leakage.any():
        raise RuntimeError("Um ou mais links_post cruzaram splits")

    output_dir.mkdir(parents=True, exist_ok=True)
    assignments_path = output_dir / "split_assignments_links_post_v1.csv"
    assignments.to_csv(assignments_path, index=False, encoding="utf-8")
    paths: dict[str, Path] = {}
    for split_name in ("train", "calibration", "test"):
        split_frame = source.loc[split_by_index.eq(split_name)].copy()
        path = output_dir / f"{split_name}_binary_v1.csv"
        split_frame.to_csv(path, index=False, encoding="utf-8")
        paths[split_name] = path

    manifest = {
        "split_version": "links-post-v1",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "source": str(source_path),
        "source_sha256": sha256_file(source_path),
        "random_state": random_state,
        "group_column": "links_post",
        "counts": assignments["split"].value_counts().sort_index().to_dict(),
        "group_counts": assignments.groupby("split")["links_post"].nunique().to_dict(),
        "label_counts": (
            assignments.groupby(["split", "label_final"])
            .size()
            .rename("count")
            .reset_index()
            .to_dict("records")
        ),
        "artifacts": {
            "assignments": {"path": str(assignments_path), "sha256": sha256_file(assignments_path)},
            **{
                name: {"path": str(path), "sha256": sha256_file(path)}
                for name, path in paths.items()
            },
        },
        "no_group_leakage": True,
    }
    return manifest


def load_frozen_grouped_split(
    source_path: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    """Validate and return an existing grouped split without rewriting its artifacts."""

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("source_sha256") != sha256_file(source_path):
        raise ValueError("A fonte HateBR diverge do manifesto do split congelado")
    if manifest.get("no_group_leakage") is not True:
        raise ValueError("O manifesto congelado não confirma ausência de leakage")

    for name, artifact in manifest.get("artifacts", {}).items():
        artifact_path = Path(artifact["path"])
        if not artifact_path.is_absolute():
            artifact_path = manifest_path.parent / artifact_path.name
        if not artifact_path.exists():
            raise ValueError(f"Artefato congelado ausente ({name}): {artifact_path}")
        if sha256_file(artifact_path) != artifact["sha256"]:
            raise ValueError(f"Hash divergente no artefato congelado: {artifact_path}")
    return manifest


def materialize_structured_splits(
    structured_gold: pd.DataFrame,
    assignments_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Join reviewed gold to the frozen split and write structured datasets."""

    required_gold = {"id", "text", "gold", "analysis_json"}
    missing_gold = required_gold - set(structured_gold.columns)
    if missing_gold:
        raise ValueError(
            "Gold estruturado sem colunas obrigatórias: "
            f"{', '.join(sorted(missing_gold))}"
        )
    if structured_gold["id"].duplicated().any():
        raise ValueError("Gold estruturado contém IDs duplicados")

    assignments = pd.read_csv(assignments_path, dtype={"id": "string"})
    required_assignments = {"id", "label_final", "split"}
    missing_assignments = required_assignments - set(assignments.columns)
    if missing_assignments:
        raise ValueError(
            f"{assignments_path}: colunas ausentes: "
            f"{', '.join(sorted(missing_assignments))}"
        )
    if assignments["id"].duplicated().any():
        raise ValueError("Manifesto de split contém IDs duplicados")
    invalid_splits = set(assignments["split"].dropna().unique()) - {
        "train",
        "calibration",
        "test",
    }
    if invalid_splits:
        raise ValueError(f"Manifesto contém splits inválidos: {sorted(invalid_splits)}")

    gold = structured_gold.copy()
    gold["id"] = gold["id"].astype("string")
    merged = gold.merge(
        assignments[["id", "label_final", "split"]],
        on="id",
        how="left",
        validate="one_to_one",
    )
    if merged["split"].isna().any():
        missing_ids = merged.loc[merged["split"].isna(), "id"].tolist()
        raise ValueError(f"Gold contém IDs sem split congelado: {missing_ids}")

    label_by_id = {0: "non_offensive", 1: "offensive"}
    numeric_labels = pd.to_numeric(merged["label_final"], errors="raise").astype(int)
    if not set(numeric_labels.unique()).issubset(label_by_id):
        raise ValueError("Manifesto contém label_final fora de {0, 1}")
    expected_gold = numeric_labels.map(label_by_id)
    mismatch = merged["gold"].astype(str).ne(expected_gold)
    if mismatch.any():
        mismatch_ids = merged.loc[mismatch, "id"].tolist()
        raise ValueError(
            "Gold estruturado diverge do label binário nos IDs: "
            f"{mismatch_ids}"
        )
    merged["label_final"] = numeric_labels

    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, dict[str, Any]] = {}
    for split_name in ("train", "calibration", "test"):
        split_frame = merged.loc[
            merged["split"].eq(split_name),
            ["id", "text", "label_final", "analysis_json"],
        ].rename(columns={"label_final": "gold"})
        split_path = output_dir / f"{split_name}_structured_v1.csv"
        split_frame.to_csv(split_path, index=False, encoding="utf-8")
        artifacts[split_name] = {
            "path": str(split_path),
            "sha256": sha256_file(split_path),
            "rows": len(split_frame),
            "label_counts": {
                str(label): int(count)
                for label, count in split_frame["gold"].value_counts().sort_index().items()
            },
        }

    return {
        "version": "reviewed-structured-v1",
        "total_rows": len(merged),
        "counts": {name: artifact["rows"] for name, artifact in artifacts.items()},
        "artifacts": artifacts,
    }
