"""Contratos e métricas da avaliação incremental do Notebook 6.

O preflight trabalha somente com manifestos, recibos e hashes. O conteúdo de
``test`` só entra nas funções que recebem explicitamente um DataFrame ou caminho
de predição depois do protocolo congelado e autorizado.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

LABELS = ("non_offensive", "offensive")
STRUCTURED_FIELDS = ("decision", "target", "target_type", "attack", "context", "evidence")
FORMAL_FLAGS = (
    "evidence_consistency",
    "target_required",
    "offensive_requires_attack",
    "non_offensive_consistency",
    "all_constraints_pass",
)
PREDICTION_REQUIRED_COLUMNS = {
    "example_id",
    "split",
    "gold_label",
    "condition_id",
    "run_id",
    "seed",
    "model",
    "base_checkpoint",
    "output_mode",
    "raw_response",
    "parsed_decision",
    "structured_fields",
    "valid_schema",
    "verification_flags",
    "latency_ms",
    "error_type",
}


class _TrainingTableParser(HTMLParser):
    """Extract table cells from the HTML persisted by the Trainer notebook."""

    def __init__(self) -> None:
        super().__init__()
        self._in_cell = False
        self._cell: list[str] = []
        self._row: list[str] = []
        self.rows: list[list[str]] = []

    def handle_starttag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        del attrs
        if tag in {"td", "th"}:
            self._in_cell = True
            self._cell = []

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag in {"td", "th"} and self._in_cell:
            self._row.append("".join(self._cell).strip())
            self._in_cell = False
        elif tag == "tr" and self._row:
            self.rows.append(self._row)
            self._row = []


def sha256_file(path: Path) -> str:
    """Return a stable SHA-256 for an existing file."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    """Load a JSON object and reject non-object roots."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: objeto JSON esperado.")
    return payload


def _relative(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def _dataset_contract(manifest_path: Path) -> dict[str, Any]:
    manifest = read_json(manifest_path)
    artifact = manifest.get("artifacts", {}).get("test", {})
    rows = manifest.get("counts", {}).get("test")
    if rows != 811:
        raise ValueError(f"Manifesto exige 811 linhas de test; recebido {rows!r}.")
    if not isinstance(artifact, dict) or not artifact.get("sha256"):
        raise ValueError("Manifesto sem hash do artefato de test.")
    file_name = Path(str(artifact.get("path", ""))).name
    if file_name != "test_binary_v1.csv":
        raise ValueError(f"Arquivo de test inesperado no manifesto: {file_name!r}.")
    if manifest.get("no_group_leakage") is not True:
        raise ValueError("Manifesto não confirma ausência de leakage entre grupos.")
    return {
        "file": file_name,
        "sha256": str(artifact["sha256"]),
        "rows": int(rows),
        "split": "test",
    }


def _structured_dataset_contract(manifest_path: Path) -> dict[str, Any]:
    manifest = read_json(manifest_path)
    artifact = manifest.get("structured", {}).get("artifacts", {}).get("test", {})
    if not isinstance(artifact, dict):
        raise ValueError("Manifesto sem contrato estruturado de test.")
    file_name = Path(str(artifact.get("path", ""))).name
    if file_name != "test_structured_v1.csv":
        raise ValueError(f"Arquivo estruturado de test inesperado: {file_name!r}.")
    rows = artifact.get("rows")
    if rows != 811 or not artifact.get("sha256"):
        raise ValueError("Contrato estruturado de test exige 811 linhas e SHA-256.")
    return {
        "file": file_name,
        "sha256": str(artifact["sha256"]),
        "rows": int(rows),
        "split": "test",
        "schema": "ptbr-offensive-structured-v1",
    }


def validate_condition_spec(spec: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """Validate one base or adapter condition without loading evaluation data."""

    required = {"condition_id", "run_id", "output_mode", "model", "seed", "run_dir"}
    missing = required - set(spec)
    if missing:
        raise ValueError(f"Condição sem campos: {sorted(missing)}")
    mode = str(spec["output_mode"])
    if mode not in {"direct", "structured"}:
        raise ValueError(f"Modo inválido: {mode!r}")

    run_dir = Path(spec["run_dir"])
    adapter_value = spec.get("adapter")
    adapter = Path(adapter_value) if adapter_value else None
    receipt: dict[str, Any] = {
        "condition_id": str(spec["condition_id"]),
        "run_id": str(spec["run_id"]),
        "output_mode": mode,
        "model": str(spec["model"]),
        "seed": int(spec["seed"]),
        "run_dir": _relative(run_dir, root),
        "adapter": None,
        "adapter_sha256": None,
        "config_sha256": None,
        "training_metrics_sha256": None,
        "adapter_config_sha256": None,
        "ready": True,
    }
    if adapter is None:
        return receipt

    config_path = run_dir / "config.json"
    metrics_path = run_dir / "training_metrics.json"
    adapter_config_path = adapter / "adapter_config.json"
    adapter_model_path = adapter / "adapter_model.safetensors"
    expected = (config_path, metrics_path, adapter_config_path, adapter_model_path)
    missing_paths = [str(path) for path in expected if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(f"Artefatos ausentes em {spec['condition_id']}: {missing_paths}")

    config = read_json(config_path)
    metrics = read_json(metrics_path)
    adapter_config = read_json(adapter_config_path)
    expected_config = {
        "condition_id": spec["condition_id"],
        "run_id": spec["run_id"],
        "model": spec["model"],
        "seed": int(spec["seed"]),
    }
    received_config = {key: config.get(key) for key in expected_config}
    received_config["output_mode"] = config.get("output_mode", metrics.get("output_mode"))
    expected_config["output_mode"] = mode
    divergences = {
        key: {"expected": value, "received": received_config.get(key)}
        for key, value in expected_config.items()
        if received_config.get(key) != value
    }
    if divergences:
        raise ValueError(f"Configuração divergente em {spec['condition_id']}: {divergences}")
    if metrics.get("status") != "passed" or metrics.get("adapter_reload") != "ok":
        raise ValueError(f"Recibo de treino não aceito em {spec['condition_id']}.")
    if metrics.get("smoke_inference", {}).get("valid") is not True:
        raise ValueError(f"Smoke de recarga inválido em {spec['condition_id']}.")

    expected_training = spec.get("expected_training", {})
    training_divergences = {
        key: {"expected": value, "received": config.get(key)}
        for key, value in expected_training.items()
        if config.get(key) != value
    }
    if training_divergences:
        raise ValueError(
            f"Contrato de treino divergente em {spec['condition_id']}: "
            f"{training_divergences}"
        )
    if mode == "structured":
        if metrics.get("smoke_inference", {}).get("valid_schema") is not True:
            raise ValueError("Recibo estruturado não confirma schema válido após recarga.")

    expected_adapter = {
        "base_model_name_or_path": spec["model"],
        "peft_type": "LORA",
        "r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
    }
    adapter_divergences = {
        key: {"expected": value, "received": adapter_config.get(key)}
        for key, value in expected_adapter.items()
        if adapter_config.get(key) != value
    }
    if adapter_divergences:
        raise ValueError(
            f"Adapter divergente em {spec['condition_id']}: {adapter_divergences}"
        )

    artifact_hashes = {
        "adapter_sha256": sha256_file(adapter_model_path),
        "config_sha256": sha256_file(config_path),
        "training_metrics_sha256": sha256_file(metrics_path),
        "adapter_config_sha256": sha256_file(adapter_config_path),
    }
    accepted_hashes = spec.get("accepted_hashes", {})
    hash_divergences = {
        key: {"expected": value, "received": artifact_hashes.get(key)}
        for key, value in accepted_hashes.items()
        if artifact_hashes.get(key) != value
    }
    if hash_divergences:
        raise ValueError(
            f"Hash aceito divergente em {spec['condition_id']}: {hash_divergences}"
        )

    receipt.update(
        {
            "adapter": _relative(adapter, root),
            **artifact_hashes,
        }
    )
    return receipt


def build_candidate_protocol(
    *,
    root: Path,
    manifest_path: Path,
    structured_manifest_path: Path,
    round_id: str,
    model: str,
    seed: int,
    runtime: Mapping[str, Any],
    condition_specs: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Build the frozen-input candidate using receipts only, never test rows."""

    receipts = [validate_condition_spec(spec, root) for spec in condition_specs]
    by_id = {item["condition_id"]: item for item in receipts}
    if len(by_id) != len(receipts):
        raise ValueError("condition_id duplicado no protocolo candidato.")
    expected = {
        "OPEN_BASE_DIRECT",
        "OPEN_BASE_STRUCTURED",
        "OPEN_SFT_BINARY",
        "OPEN_SFT_STRUCTURED",
    }
    if set(by_id) != expected:
        raise ValueError(f"Rodada sft-v1 exige {sorted(expected)}; recebido {sorted(by_id)}")
    if by_id["OPEN_BASE_DIRECT"]["output_mode"] != "direct":
        raise ValueError("OPEN_BASE_DIRECT exige output_mode=direct.")
    if by_id["OPEN_SFT_BINARY"]["output_mode"] != "direct":
        raise ValueError("OPEN_SFT_BINARY exige output_mode=direct.")
    for condition_id in ("OPEN_BASE_STRUCTURED", "OPEN_SFT_STRUCTURED"):
        if by_id[condition_id]["output_mode"] != "structured":
            raise ValueError(f"{condition_id} exige output_mode=structured.")

    protocol = {
        "protocol_version": "final-test-v1",
        "round_id": round_id,
        "round_strategy": "incremental_append_only",
        "status": "candidate",
        "test_authorized": False,
        "selection_policy": "fixed_before_test_without_test_feedback",
        "dataset": _dataset_contract(manifest_path),
        "structured_dataset": _structured_dataset_contract(structured_manifest_path),
        "model": model,
        "seed": int(seed),
        "runtime": dict(runtime),
        "decoding": {
            "deterministic": True,
            "do_sample": False,
            "direct_max_new_tokens": 8,
            "structured_max_new_tokens": 512,
        },
        "failure_policy": {
            "invalid_outputs_remain_in_denominator": True,
            "existing_predictions_require_validation": True,
            "overwrite_predictions": False,
        },
        "contract_files": {
            relative: sha256_file(root / relative)
            for relative in (
                "src/post_training.py",
                "src/prompts.py",
                "src/schemas.py",
                "src/verifiers.py",
            )
        },
        "preparation_receipt": {
            "test_loaded": False,
            "calibration_loaded": False,
            "source": "manifest_metadata_and_accepted_train_artifacts_only",
        },
        "primary_pairs": [
            {"baseline": "OPEN_BASE_DIRECT", "candidate": "OPEN_SFT_BINARY"},
            {"baseline": "OPEN_BASE_STRUCTURED", "candidate": "OPEN_SFT_STRUCTURED"},
        ],
        "conditions": by_id,
    }
    readiness = pd.DataFrame(receipts).sort_values("condition_id").reset_index(drop=True)
    return protocol, readiness


def build_incremental_candidate_protocol(
    *,
    root: Path,
    manifest_path: Path,
    structured_manifest_path: Path,
    round_id: str,
    model: str,
    seed: int,
    runtime: Mapping[str, Any],
    condition_specs: Sequence[Mapping[str, Any]],
    expected_condition_modes: Mapping[str, str],
    primary_pairs: Sequence[Mapping[str, str]],
    append_to_rounds: Sequence[str],
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Build one append-only candidate without loading test rows or predictions."""

    receipts = [validate_condition_spec(spec, root) for spec in condition_specs]
    by_id = {item["condition_id"]: item for item in receipts}
    if len(by_id) != len(receipts):
        raise ValueError("condition_id duplicado no protocolo candidato incremental.")
    if set(by_id) != set(expected_condition_modes):
        raise ValueError(
            "Condições incrementais divergentes: "
            f"esperado {sorted(expected_condition_modes)}, recebido {sorted(by_id)}"
        )
    for condition_id, expected_mode in expected_condition_modes.items():
        if by_id[condition_id]["output_mode"] != expected_mode:
            raise ValueError(f"{condition_id} exige output_mode={expected_mode}.")

    normalized_pairs: list[dict[str, str]] = []
    for pair in primary_pairs:
        baseline = str(pair.get("baseline", ""))
        candidate = str(pair.get("candidate", ""))
        if baseline not in by_id or candidate not in by_id:
            raise ValueError(f"Par primário referencia condição ausente: {pair}")
        if by_id[baseline]["output_mode"] != by_id[candidate]["output_mode"]:
            raise ValueError(f"Par primário mistura modos de saída: {pair}")
        normalized_pairs.append({"baseline": baseline, "candidate": candidate})
    if not normalized_pairs:
        raise ValueError("Rodada incremental exige ao menos um par primário.")

    protocol = {
        "protocol_version": "final-test-v1",
        "round_id": round_id,
        "round_strategy": "incremental_append_only",
        "append_to_rounds": [str(value) for value in append_to_rounds],
        "status": "candidate",
        "test_authorized": False,
        "selection_policy": "fixed_before_test_without_test_feedback",
        "dataset": _dataset_contract(manifest_path),
        "structured_dataset": _structured_dataset_contract(structured_manifest_path),
        "model": model,
        "seed": int(seed),
        "runtime": dict(runtime),
        "decoding": {
            "deterministic": True,
            "do_sample": False,
            "direct_max_new_tokens": 8,
            "structured_max_new_tokens": 512,
        },
        "failure_policy": {
            "invalid_outputs_remain_in_denominator": True,
            "existing_predictions_require_validation": True,
            "overwrite_predictions": False,
        },
        "contract_files": {
            relative: sha256_file(root / relative)
            for relative in (
                "src/post_training.py",
                "src/prompts.py",
                "src/schemas.py",
                "src/verifiers.py",
            )
        },
        "preparation_receipt": {
            "test_loaded": False,
            "calibration_loaded": False,
            "source": "manifest_metadata_and_accepted_train_artifacts_only",
        },
        "primary_pairs": normalized_pairs,
        "conditions": by_id,
    }
    readiness = pd.DataFrame(receipts).sort_values("condition_id").reset_index(drop=True)
    return protocol, readiness


def write_protocol(path: Path, protocol: Mapping[str, Any], *, allow_equal: bool = True) -> str:
    """Persist a protocol without silently replacing a different contract."""

    serialized = json.dumps(dict(protocol), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if path.exists():
        current = path.read_text(encoding="utf-8")
        if allow_equal and current == serialized:
            return "preserved_equal"
        raise FileExistsError(f"STOP: protocolo existente diverge e não será sobrescrito: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialized, encoding="utf-8")
    return "created"


def write_candidate_revision(path: Path, protocol: Mapping[str, Any]) -> str:
    """Archive a divergent candidate by hash before writing its validated revision."""

    serialized = json.dumps(dict(protocol), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(serialized, encoding="utf-8")
        return "created"
    current = path.read_text(encoding="utf-8")
    if current == serialized:
        return "preserved_equal"
    previous = json.loads(current)
    if previous.get("status") != "candidate" or previous.get("test_authorized") is not False:
        raise FileExistsError(f"STOP: somente candidato bloqueado pode ser revisado: {path}")
    history = path.parent / "history"
    history.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(current.encode("utf-8")).hexdigest()
    archive = history / f"{path.stem}.{digest}.json"
    if archive.exists() and archive.read_text(encoding="utf-8") != current:
        raise FileExistsError(f"STOP: colisão inesperada no arquivo histórico: {archive}")
    if not archive.exists():
        archive.write_text(current, encoding="utf-8")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(serialized, encoding="utf-8")
    temporary.replace(path)
    return "archived_previous_candidate_and_created_revision"


def write_json_artifact(path: Path, payload: Mapping[str, Any]) -> str:
    """Write an immutable JSON artifact or preserve byte-identical content."""

    serialized = json.dumps(dict(payload), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") == serialized:
            return "preserved_equal"
        raise FileExistsError(f"STOP: artefato existente diverge e não será sobrescrito: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialized, encoding="utf-8")
    return "created"


def write_csv_artifact(path: Path, frame: pd.DataFrame) -> str:
    """Write an immutable CSV artifact or preserve byte-identical content."""

    serialized = frame.to_csv(index=False)
    if path.exists():
        if path.read_text(encoding="utf-8") == serialized:
            return "preserved_equal"
        raise FileExistsError(f"STOP: artefato existente diverge e não será sobrescrito: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialized, encoding="utf-8")
    return "created"


def _write_revision_text(path: Path, serialized: str) -> str:
    """Archive divergent text by hash before replacing the canonical revision."""

    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(serialized, encoding="utf-8")
        return "created"
    current = path.read_text(encoding="utf-8")
    if current == serialized:
        return "preserved_equal"
    history = path.parent / "history"
    history.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(current.encode("utf-8")).hexdigest()
    archive = history / f"{path.stem}.{digest}{path.suffix}"
    if archive.exists() and archive.read_text(encoding="utf-8") != current:
        raise FileExistsError(f"STOP: colisão inesperada no histórico: {archive}")
    if not archive.exists():
        archive.write_text(current, encoding="utf-8")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(serialized, encoding="utf-8")
    temporary.replace(path)
    return "archived_previous_and_created_revision"


def write_json_revision(path: Path, payload: Mapping[str, Any]) -> str:
    """Write a cumulative JSON view while retaining the previous revision."""

    serialized = json.dumps(dict(payload), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    return _write_revision_text(path, serialized)


def write_csv_revision(path: Path, frame: pd.DataFrame) -> str:
    """Write a cumulative CSV view while retaining the previous revision."""

    return _write_revision_text(path, frame.to_csv(index=False))


def freeze_candidate_protocol(
    candidate_path: Path,
    frozen_path: Path,
    *,
    authorized: bool,
    authorization_note: str,
) -> dict[str, Any]:
    """Freeze an accepted candidate; caller owns the explicit human gate."""

    if authorized is not True:
        raise PermissionError("STOP: o congelamento exige autorização humana explícita.")
    candidate = read_json(candidate_path)
    if candidate.get("status") != "candidate" or candidate.get("test_authorized") is not False:
        raise ValueError("Candidato não está no estado bloqueado esperado.")
    frozen = dict(candidate)
    frozen.update(
        {
            "status": "frozen",
            "test_authorized": True,
            "authorization_note": authorization_note,
            "candidate_sha256": sha256_file(candidate_path),
        }
    )
    write_protocol(frozen_path, frozen)
    return frozen


def validate_test_frame(test: pd.DataFrame, dataset: Mapping[str, Any]) -> pd.DataFrame:
    """Validate the authorized in-memory test population."""

    required = {"id", "comentario"}
    missing = required - set(test.columns)
    if missing:
        raise ValueError(f"Test sem colunas obrigatórias: {sorted(missing)}")
    frame = test.copy()

    if "label_final" in frame.columns:
        numeric_labels = pd.to_numeric(frame["label_final"], errors="raise")
        if numeric_labels.isna().any() or not numeric_labels.isin((0, 1)).all():
            raise ValueError("Test contém label_final fora de {0, 1}.")
        mapped_labels = numeric_labels.astype(int).map(
            {0: "non_offensive", 1: "offensive"}
        )
        if "gold_label" in frame.columns:
            received_labels = frame["gold_label"].astype("string").str.strip()
            if not received_labels.equals(mapped_labels.astype("string")):
                raise ValueError("gold_label diverge do label_final humano congelado.")
        frame["gold_label"] = mapped_labels
    elif "gold_label" not in frame.columns:
        raise ValueError("Test sem label_final nem gold_label.")

    frame["id"] = frame["id"].astype("string")
    frame["comentario"] = frame["comentario"].astype("string")
    frame["gold_label"] = frame["gold_label"].astype("string").str.strip()
    if len(frame) != int(dataset["rows"]) or frame["id"].duplicated().any():
        raise ValueError("Cobertura ou unicidade de test divergente.")
    if frame[["id", "comentario", "gold_label"]].isna().any().any():
        raise ValueError("Test contém valores ausentes nas colunas obrigatórias.")
    if frame["id"].str.strip().eq("").any() or frame["comentario"].str.strip().eq("").any():
        raise ValueError("Test contém id ou comentário vazio.")
    if not set(frame["gold_label"].unique()).issubset(LABELS):
        raise ValueError(f"Test contém gold_label fora de {list(LABELS)}.")
    return frame


def validate_prediction_artifact(
    path: Path,
    spec: Mapping[str, Any],
    expected_ids: Iterable[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate a complete prediction file before accepting or preserving it."""

    frame = pd.read_csv(path, dtype={"example_id": "string"}, keep_default_na=False)
    missing = PREDICTION_REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: colunas ausentes: {sorted(missing)}")
    expected_id_set = {str(value) for value in expected_ids}
    actual_ids = set(frame["example_id"].astype(str))
    if len(frame) != len(expected_id_set) or frame["example_id"].duplicated().any():
        raise ValueError(f"{path}: cobertura ou unicidade inválida.")
    if actual_ids != expected_id_set:
        raise ValueError(f"{path}: conjunto de IDs diverge do test congelado.")
    exact_columns = {
        "split": "test",
        "condition_id": spec["condition_id"],
        "run_id": spec["run_id"],
        "output_mode": spec["output_mode"],
        "model": spec["model"],
    }
    for column, expected in exact_columns.items():
        if not frame[column].astype(str).eq(str(expected)).all():
            raise ValueError(f"{path}: {column} diverge de {expected!r}.")
    receipt = {
        "condition_id": spec["condition_id"],
        "run_id": spec["run_id"],
        "rows": len(frame),
        "predictions_sha256": sha256_file(path),
        "path": str(path),
    }
    return frame, receipt


def _as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.fillna(False).astype(bool)
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({"true": True, "false": False})
        .fillna(False)
    )


def _parse_json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return {}
    text = str(value).strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def evaluate_structured_exact_match(
    predictions: pd.DataFrame,
    structured_gold: pd.DataFrame,
) -> dict[str, Any]:
    """Compute strict field matches; do not call lexical equality semantic truth."""

    required_gold = {"id", "analysis_json"}
    missing = required_gold - set(structured_gold.columns)
    if missing:
        raise ValueError(f"Gold estruturado sem colunas: {sorted(missing)}")
    gold = structured_gold.loc[:, ["id", "analysis_json"]].copy()
    gold["id"] = gold["id"].astype("string")
    if gold["id"].duplicated().any():
        raise ValueError("Gold estruturado contém IDs duplicados.")
    pred = predictions.loc[:, ["example_id", "structured_fields"]].copy()
    pred["example_id"] = pred["example_id"].astype("string")
    joined = gold.merge(
        pred,
        left_on="id",
        right_on="example_id",
        how="left",
        validate="one_to_one",
    )
    if len(joined) != len(predictions) or joined["structured_fields"].isna().any():
        raise ValueError("Gold estruturado e predições não cobrem os mesmos IDs.")
    gold_objects = joined["analysis_json"].map(_parse_json_object)
    pred_objects = joined["structured_fields"].map(_parse_json_object)
    rates: dict[str, float] = {}
    matches: dict[str, pd.Series] = {}
    for field in STRUCTURED_FIELDS:
        field_match = pd.Series(
            [
                str(pred_obj.get(field, "")) == str(gold_obj.get(field, ""))
                for gold_obj, pred_obj in zip(gold_objects, pred_objects, strict=True)
            ],
            index=joined.index,
            dtype=bool,
        )
        matches[field] = field_match
        rates[f"{field}_exact_match_rate"] = float(field_match.mean())
    all_fields = pd.DataFrame(matches).all(axis="columns")
    return {
        "interpretation": "strict_exact_match_diagnostic_not_semantic_equivalence",
        "n": len(joined),
        **rates,
        "all_fields_exact_match_rate": float(all_fields.mean()),
    }


def evaluate_condition(
    frame: pd.DataFrame,
    *,
    structured_gold: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Evaluate one complete condition with invalid outputs kept in the denominator."""

    gold = frame["gold_label"].astype(str)
    pred = frame["parsed_decision"].fillna("").astype(str)
    valid = pred.isin(LABELS)
    matrix = confusion_matrix(gold, pred, labels=LABELS)
    report = classification_report(
        gold,
        pred,
        labels=LABELS,
        output_dict=True,
        zero_division=0,
    )
    latency = pd.to_numeric(frame["latency_ms"], errors="coerce")
    errors = frame["error_type"].fillna("").astype(str)
    result: dict[str, Any] = {
        "n": int(len(frame)),
        "macro_f1": float(f1_score(gold, pred, labels=LABELS, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(gold, pred)),
        "valid_label_rate": float(valid.mean()),
        "failure_rate": float(errors.ne("").mean()),
        "generation_error_rate": float(errors.str.startswith("generation_error:").mean()),
        "invalid_or_unparsed": int((~valid).sum()),
        "latency_ms_p50": float(latency.median()),
        "latency_ms_p95": float(latency.quantile(0.95)),
        "confusion_matrix": {"labels": list(LABELS), "values": matrix.tolist()},
        "per_class": {label: report[label] for label in LABELS},
    }
    if int(matrix.sum()) + result["invalid_or_unparsed"] != len(frame):
        raise ValueError("Matriz de confusão não reconcilia com inválidos.")

    if frame["output_mode"].astype(str).eq("structured").all():
        flags = frame["verification_flags"].map(_parse_json_object)
        formal = {"valid_schema_rate": float(_as_bool(frame["valid_schema"]).mean())}
        formal.update(
            {
                f"{key}_rate": float(np.mean([bool(item.get(key, False)) for item in flags]))
                for key in FORMAL_FLAGS
            }
        )
        result["formal_only"] = formal
        result["structured_exact_match"] = (
            evaluate_structured_exact_match(frame, structured_gold)
            if structured_gold is not None
            else "pending_authorized_structured_gold"
        )
    return result


def paired_comparison(
    baseline: pd.DataFrame,
    candidate: pd.DataFrame,
    *,
    bootstrap_samples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare aligned conditions with McNemar discordance and paired bootstrap."""

    base = baseline.set_index("example_id").sort_index()
    cand = candidate.set_index("example_id").sort_index()
    if not base.index.equals(cand.index):
        raise ValueError("Comparação pareada exige exatamente os mesmos IDs.")
    if not base["gold_label"].astype(str).equals(cand["gold_label"].astype(str)):
        raise ValueError("Gold diverge entre as condições pareadas.")

    gold = base["gold_label"].astype(str).to_numpy()
    base_pred = base["parsed_decision"].fillna("").astype(str).to_numpy()
    cand_pred = cand["parsed_decision"].fillna("").astype(str).to_numpy()
    base_correct = base_pred == gold
    cand_correct = cand_pred == gold
    corrected = int((~base_correct & cand_correct).sum())
    introduced = int((base_correct & ~cand_correct).sum())
    discordant = corrected + introduced
    p_value = (
        float(binomtest(min(corrected, introduced), discordant, 0.5).pvalue)
        if discordant
        else 1.0
    )

    base_f1 = float(f1_score(gold, base_pred, labels=LABELS, average="macro", zero_division=0))
    cand_f1 = float(f1_score(gold, cand_pred, labels=LABELS, average="macro", zero_division=0))
    rng = np.random.default_rng(seed)
    boot = np.empty(bootstrap_samples, dtype=float)
    positions = np.arange(len(gold))
    for index in range(bootstrap_samples):
        sampled = rng.choice(positions, size=len(positions), replace=True)
        boot[index] = f1_score(
            gold[sampled],
            cand_pred[sampled],
            labels=LABELS,
            average="macro",
            zero_division=0,
        ) - f1_score(
            gold[sampled],
            base_pred[sampled],
            labels=LABELS,
            average="macro",
            zero_division=0,
        )
    return {
        "n": int(len(gold)),
        "errors_corrected": corrected,
        "errors_introduced": introduced,
        "net_corrected": corrected - introduced,
        "mcnemar_exact_p_value": p_value,
        "baseline_macro_f1": base_f1,
        "candidate_macro_f1": cand_f1,
        "macro_f1_delta": cand_f1 - base_f1,
        "macro_f1_delta_ci95_paired_bootstrap": [
            float(np.quantile(boot, 0.025)),
            float(np.quantile(boot, 0.975)),
        ],
        "bootstrap_samples": int(bootstrap_samples),
        "bootstrap_seed": int(seed),
    }


def comparison_matrix(metrics_by_condition: Mapping[str, Mapping[str, Any]]) -> pd.DataFrame:
    """Build the compact, condition-level metric table."""

    columns = (
        "n",
        "macro_f1",
        "accuracy",
        "valid_label_rate",
        "failure_rate",
        "generation_error_rate",
        "latency_ms_p50",
        "latency_ms_p95",
        "invalid_or_unparsed",
    )
    return pd.DataFrame(
        [
            {"condition_id": condition_id, **{key: metrics.get(key) for key in columns}}
            for condition_id, metrics in metrics_by_condition.items()
        ]
    ).sort_values("condition_id").reset_index(drop=True)


def extract_training_history_from_notebook(
    notebook_path: Path,
    *,
    condition_id: str,
    run_id: str,
    expected_steps: int,
    rolling_window: int = 5,
) -> pd.DataFrame:
    """Recover Trainer loss logs preserved as an HTML table in a notebook."""

    if expected_steps <= 0:
        raise ValueError("expected_steps deve ser positivo.")
    if rolling_window <= 0:
        raise ValueError("rolling_window deve ser positivo.")

    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    html_tables: list[str] = []
    for cell in notebook.get("cells", []):
        for output in cell.get("outputs", []):
            html = output.get("data", {}).get("text/html")
            if isinstance(html, list):
                html = "".join(str(item) for item in html)
            if isinstance(html, str) and "Training Loss" in html and "Step" in html:
                html_tables.append(html)
    if not html_tables:
        raise ValueError(f"{notebook_path}: tabela Step/Training Loss não encontrada.")

    records: list[dict[str, float | int]] = []
    for html in html_tables:
        parser = _TrainingTableParser()
        parser.feed(html)
        header: list[str] | None = None
        for row in parser.rows:
            normalized = [value.strip() for value in row]
            if "Step" in normalized and "Training Loss" in normalized:
                header = normalized
                continue
            if header is None or len(row) != len(header):
                continue
            record = dict(zip(header, row, strict=True))
            try:
                records.append(
                    {
                        "step": int(float(record["Step"])),
                        "loss": float(record["Training Loss"]),
                    }
                )
            except (KeyError, TypeError, ValueError):
                continue
    if not records:
        raise ValueError(f"{notebook_path}: tabela de treino sem linhas numéricas.")

    history = pd.DataFrame(records).drop_duplicates().sort_values("step").reset_index(drop=True)
    if history["step"].duplicated().any():
        raise ValueError(f"{notebook_path}: step duplicado com losses divergentes.")
    if not np.isfinite(history[["step", "loss"]].to_numpy(dtype=float)).all():
        raise ValueError(f"{notebook_path}: histórico contém valores não finitos.")
    if history["step"].le(0).any() or history["step"].gt(expected_steps).any():
        raise ValueError(f"{notebook_path}: step fora de 1..{expected_steps}.")

    history.insert(0, "run_id", run_id)
    history.insert(0, "condition_id", condition_id)
    history["progress"] = history["step"] / expected_steps
    history["rolling_loss"] = history["loss"].rolling(
        rolling_window,
        min_periods=1,
    ).mean()
    history["expected_steps"] = expected_steps
    history["source_notebook"] = notebook_path.name
    history["source_sha256"] = sha256_file(notebook_path)
    return history


def training_convergence_summary(
    history: pd.DataFrame,
    *,
    window: int = 5,
) -> pd.DataFrame:
    """Summarize optimization loss without implying validation convergence."""

    required = {"condition_id", "run_id", "step", "loss", "expected_steps"}
    missing = required - set(history.columns)
    if missing:
        raise ValueError(f"Histórico de treino sem colunas: {sorted(missing)}")
    if window <= 0:
        raise ValueError("window deve ser positivo.")

    rows: list[dict[str, Any]] = []
    for (condition_id, run_id), group in history.groupby(
        ["condition_id", "run_id"],
        sort=False,
    ):
        ordered = group.sort_values("step")
        initial_loss = float(ordered["loss"].head(window).mean())
        final_loss = float(ordered["loss"].tail(window).mean())
        tail_points = max(window, len(ordered) // 5)
        tail = ordered.tail(tail_points)
        slope = float(np.polyfit(tail["step"], tail["loss"], deg=1)[0])
        rows.append(
            {
                "condition_id": condition_id,
                "run_id": run_id,
                "logged_points": int(len(ordered)),
                "first_step": int(ordered["step"].iloc[0]),
                "last_step": int(ordered["step"].iloc[-1]),
                "expected_steps": int(ordered["expected_steps"].iloc[0]),
                "initial_window_loss": initial_loss,
                "final_window_loss": final_loss,
                "relative_loss_reduction": (
                    (initial_loss - final_loss) / initial_loss if initial_loss else np.nan
                ),
                "tail_slope_per_100_steps": slope * 100,
            }
        )
    return pd.DataFrame(rows)


def binary_metrics_wide(
    metrics_by_condition: Mapping[str, Mapping[str, Any]],
    condition_order: Sequence[str],
) -> pd.DataFrame:
    """Build a metric-by-condition view of binary classification quality."""

    metric_getters = {
        "accuracy": lambda item: item["accuracy"],
        "macro_precision": lambda item: np.mean(
            [item["per_class"][label]["precision"] for label in LABELS]
        ),
        "macro_recall": lambda item: np.mean(
            [item["per_class"][label]["recall"] for label in LABELS]
        ),
        "macro_f1": lambda item: item["macro_f1"],
        "non_offensive_precision": lambda item: item["per_class"]["non_offensive"][
            "precision"
        ],
        "non_offensive_recall": lambda item: item["per_class"]["non_offensive"][
            "recall"
        ],
        "non_offensive_f1": lambda item: item["per_class"]["non_offensive"][
            "f1-score"
        ],
        "offensive_precision": lambda item: item["per_class"]["offensive"][
            "precision"
        ],
        "offensive_recall": lambda item: item["per_class"]["offensive"]["recall"],
        "offensive_f1": lambda item: item["per_class"]["offensive"]["f1-score"],
        "valid_label_rate": lambda item: item["valid_label_rate"],
        "failure_rate": lambda item: item["failure_rate"],
    }
    missing = set(condition_order) - set(metrics_by_condition)
    if missing:
        raise ValueError(f"Métricas ausentes para condições: {sorted(missing)}")
    rows = []
    for metric, getter in metric_getters.items():
        rows.append(
            {
                "metric": metric,
                **{
                    condition_id: float(getter(metrics_by_condition[condition_id]))
                    for condition_id in condition_order
                },
            }
        )
    return pd.DataFrame(rows)


def structured_exact_match_table(
    metrics_by_condition: Mapping[str, Mapping[str, Any]],
    *,
    baseline_id: str = "OPEN_BASE_STRUCTURED",
    candidate_id: str = "OPEN_SFT_STRUCTURED",
) -> pd.DataFrame:
    """Compare strict structured-field equality separately from formal checks."""

    baseline = metrics_by_condition[baseline_id]["structured_exact_match"]
    candidate = metrics_by_condition[candidate_id]["structured_exact_match"]
    metric_names = [
        *(f"{field}_exact_match_rate" for field in STRUCTURED_FIELDS),
        "all_fields_exact_match_rate",
    ]
    return pd.DataFrame(
        [
            {
                "metric": metric,
                baseline_id: float(baseline[metric]),
                candidate_id: float(candidate[metric]),
                "delta": float(candidate[metric] - baseline[metric]),
            }
            for metric in metric_names
        ]
    )


def structured_formal_table(
    metrics_by_condition: Mapping[str, Mapping[str, Any]],
    *,
    baseline_id: str = "OPEN_BASE_STRUCTURED",
    candidate_id: str = "OPEN_SFT_STRUCTURED",
) -> pd.DataFrame:
    """Compare deterministic structured-output checks in their own table."""

    baseline = metrics_by_condition[baseline_id]["formal_only"]
    candidate = metrics_by_condition[candidate_id]["formal_only"]
    metric_names = ["valid_schema_rate", *(f"{key}_rate" for key in FORMAL_FLAGS)]
    return pd.DataFrame(
        [
            {
                "metric": metric,
                baseline_id: float(baseline[metric]),
                candidate_id: float(candidate[metric]),
                "delta": float(candidate[metric] - baseline[metric]),
            }
            for metric in metric_names
        ]
    )


def _f1_components(gold: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    columns = []
    for label in LABELS:
        columns.extend(
            [
                (gold == label) & (prediction == label),
                (gold != label) & (prediction == label),
                (gold == label) & (prediction != label),
            ]
        )
    return np.column_stack(columns).astype(np.int16)


def _macro_f1_from_counts(counts: np.ndarray) -> np.ndarray:
    scores = []
    for offset in (0, 3):
        true_positive = counts[:, offset]
        denominator = 2 * true_positive + counts[:, offset + 1] + counts[:, offset + 2]
        scores.append(
            np.divide(
                2 * true_positive,
                denominator,
                out=np.zeros_like(true_positive, dtype=float),
                where=denominator != 0,
            )
        )
    return np.mean(scores, axis=0)


def _bootstrap_deltas(
    baseline_components: np.ndarray,
    candidate_components: np.ndarray,
    *,
    samples: int,
    rng: np.random.Generator,
    batch_size: int,
) -> np.ndarray:
    units = len(baseline_components)
    probabilities = np.full(units, 1 / units)
    deltas = np.empty(samples, dtype=float)
    for start in range(0, samples, batch_size):
        stop = min(start + batch_size, samples)
        weights = rng.multinomial(units, probabilities, size=stop - start)
        baseline_counts = weights @ baseline_components
        candidate_counts = weights @ candidate_components
        deltas[start:stop] = _macro_f1_from_counts(
            candidate_counts
        ) - _macro_f1_from_counts(baseline_counts)
    return deltas


def paired_bootstrap_distribution(
    baseline: pd.DataFrame,
    candidate: pd.DataFrame,
    *,
    pair_id: str,
    cluster_frame: pd.DataFrame | None = None,
    cluster_column: str = "links_post",
    bootstrap_samples: int = 10_000,
    seed: int = 42,
    batch_size: int = 1_000,
) -> pd.DataFrame:
    """Return paired macro-F1 deltas under example and optional cluster resampling."""

    if bootstrap_samples <= 0 or batch_size <= 0:
        raise ValueError("bootstrap_samples e batch_size devem ser positivos.")
    base = baseline.set_index("example_id").sort_index()
    cand = candidate.set_index("example_id").sort_index()
    if not base.index.equals(cand.index):
        raise ValueError("Bootstrap pareado exige exatamente os mesmos IDs.")
    if not base["gold_label"].astype(str).equals(cand["gold_label"].astype(str)):
        raise ValueError("Gold diverge entre as condições pareadas.")

    gold = base["gold_label"].astype(str).to_numpy()
    base_pred = base["parsed_decision"].fillna("").astype(str).to_numpy()
    cand_pred = cand["parsed_decision"].fillna("").astype(str).to_numpy()
    base_components = _f1_components(gold, base_pred)
    cand_components = _f1_components(gold, cand_pred)
    observed_delta = float(
        _macro_f1_from_counts(cand_components.sum(axis=0, keepdims=True))[0]
        - _macro_f1_from_counts(base_components.sum(axis=0, keepdims=True))[0]
    )

    unit_components = [("example", base_components, cand_components)]
    if cluster_frame is not None:
        required = {"example_id", cluster_column}
        missing = required - set(cluster_frame.columns)
        if missing:
            raise ValueError(f"Clusters sem colunas: {sorted(missing)}")
        clusters = cluster_frame.loc[:, ["example_id", cluster_column]].copy()
        clusters["example_id"] = clusters["example_id"].astype("string")
        clusters = clusters.set_index("example_id").reindex(base.index)
        if clusters[cluster_column].isna().any():
            raise ValueError("Cluster ausente para pelo menos um example_id.")
        codes, unique_clusters = pd.factorize(clusters[cluster_column], sort=True)
        if len(unique_clusters) < 2:
            raise ValueError("Bootstrap por cluster exige ao menos dois clusters.")
        cluster_base = np.zeros((len(unique_clusters), base_components.shape[1]), dtype=int)
        cluster_cand = np.zeros((len(unique_clusters), cand_components.shape[1]), dtype=int)
        np.add.at(cluster_base, codes, base_components)
        np.add.at(cluster_cand, codes, cand_components)
        unit_components.append((f"{cluster_column}_cluster", cluster_base, cluster_cand))

    frames = []
    for unit_offset, (sampling_unit, unit_base, unit_cand) in enumerate(unit_components):
        deltas = _bootstrap_deltas(
            unit_base,
            unit_cand,
            samples=bootstrap_samples,
            rng=np.random.default_rng(seed + unit_offset),
            batch_size=batch_size,
        )
        frames.append(
            pd.DataFrame(
                {
                    "pair_id": pair_id,
                    "sampling_unit": sampling_unit,
                    "resample_id": np.arange(bootstrap_samples),
                    "macro_f1_delta": deltas,
                    "observed_delta": observed_delta,
                    "unique_units": len(unit_base),
                    "seed": seed + unit_offset,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def bootstrap_delta_summary(samples: pd.DataFrame) -> pd.DataFrame:
    """Summarize paired bootstrap distributions for reporting."""

    required = {
        "pair_id",
        "sampling_unit",
        "macro_f1_delta",
        "observed_delta",
        "unique_units",
        "seed",
    }
    missing = required - set(samples.columns)
    if missing:
        raise ValueError(f"Amostras bootstrap sem colunas: {sorted(missing)}")
    rows = []
    for (pair_id, sampling_unit), group in samples.groupby(
        ["pair_id", "sampling_unit"],
        sort=False,
    ):
        rows.append(
            {
                "pair_id": pair_id,
                "sampling_unit": sampling_unit,
                "observed_delta": float(group["observed_delta"].iloc[0]),
                "ci95_low": float(group["macro_f1_delta"].quantile(0.025)),
                "ci95_high": float(group["macro_f1_delta"].quantile(0.975)),
                "positive_rate": float(group["macro_f1_delta"].gt(0).mean()),
                "bootstrap_samples": int(len(group)),
                "unique_units": int(group["unique_units"].iloc[0]),
                "seed": int(group["seed"].iloc[0]),
            }
        )
    return pd.DataFrame(rows)


def plot_training_convergence(
    history: pd.DataFrame,
    *,
    labels: Mapping[str, str] | None = None,
) -> Any:
    """Plot raw and rolling train loss in one panel per SFT condition."""

    import matplotlib.pyplot as plt

    labels = labels or {}
    condition_ids = history["condition_id"].drop_duplicates().tolist()
    figure, axes = plt.subplots(
        1,
        len(condition_ids),
        figsize=(6.2 * len(condition_ids), 4.2),
        squeeze=False,
    )
    for axis, condition_id in zip(axes[0], condition_ids, strict=True):
        group = history.loc[history["condition_id"].eq(condition_id)].sort_values("step")
        axis.plot(
            group["step"],
            group["loss"],
            marker="o",
            markersize=3,
            linewidth=1,
            alpha=0.28,
            label="loss registrada",
        )
        axis.plot(
            group["step"],
            group["rolling_loss"],
            linewidth=2.2,
            label="média móvel (5 logs)",
        )
        axis.axhline(group["rolling_loss"].iloc[-1], color="0.35", linestyle=":", linewidth=1)
        axis.set(
            title=labels.get(condition_id, condition_id),
            xlabel="Passo do otimizador",
            ylabel="Loss de treino",
            xlim=(0, int(group["expected_steps"].iloc[0])),
        )
        axis.grid(alpha=0.2)
        axis.legend(frameon=False)
    figure.suptitle("Evolução da loss durante o SFT (1 época)", fontweight="bold")
    figure.tight_layout()
    return figure


def plot_delta_forest(
    summary: pd.DataFrame,
    *,
    pair_labels: Mapping[str, str] | None = None,
    unit_labels: Mapping[str, str] | None = None,
) -> Any:
    """Plot observed paired deltas and bootstrap intervals by sampling unit."""

    import matplotlib.pyplot as plt

    pair_labels = pair_labels or {}
    unit_labels = unit_labels or {}
    pairs = summary["pair_id"].drop_duplicates().tolist()
    units = summary["sampling_unit"].drop_duplicates().tolist()
    figure, axis = plt.subplots(figsize=(9, 1.6 + 1.25 * len(pairs)))
    offsets = np.linspace(-0.16, 0.16, len(units)) if len(units) > 1 else [0.0]
    for unit, offset in zip(units, offsets, strict=True):
        group = summary.loc[summary["sampling_unit"].eq(unit)].set_index("pair_id")
        x = np.array([group.loc[pair, "observed_delta"] for pair in pairs], dtype=float)
        low = np.array([group.loc[pair, "ci95_low"] for pair in pairs], dtype=float)
        high = np.array([group.loc[pair, "ci95_high"] for pair in pairs], dtype=float)
        y = np.arange(len(pairs), dtype=float) + offset
        axis.errorbar(
            x,
            y,
            xerr=np.vstack([x - low, high - x]),
            fmt="o",
            capsize=4,
            linewidth=1.8,
            label=unit_labels.get(unit, unit),
        )
    axis.axvline(0, color="0.25", linestyle="--", linewidth=1.2, label="diferença zero")
    axis.set_yticks(np.arange(len(pairs)))
    axis.set_yticklabels([pair_labels.get(pair, pair) for pair in pairs])
    axis.set(
        xlabel="Delta macro-F1 (modelo pós-treinado − base)",
        title="Contrastes pareados com IC 95% por bootstrap",
    )
    axis.grid(axis="x", alpha=0.2)
    axis.legend(frameon=False, loc="best")
    figure.tight_layout()
    return figure


def plot_bootstrap_distributions(
    samples: pd.DataFrame,
    *,
    pair_labels: Mapping[str, str] | None = None,
    sampling_unit: str = "example",
) -> Any:
    """Plot paired bootstrap delta distributions for diagnostic inspection."""

    import matplotlib.pyplot as plt

    pair_labels = pair_labels or {}
    selected = samples.loc[samples["sampling_unit"].eq(sampling_unit)]
    pairs = selected["pair_id"].drop_duplicates().tolist()
    if not pairs:
        raise ValueError(f"Nenhuma amostra para sampling_unit={sampling_unit!r}.")
    figure, axes = plt.subplots(
        1,
        len(pairs),
        figsize=(6.2 * len(pairs), 4.1),
        squeeze=False,
    )
    for axis, pair in zip(axes[0], pairs, strict=True):
        group = selected.loc[selected["pair_id"].eq(pair)]
        delta = group["macro_f1_delta"]
        observed = float(group["observed_delta"].iloc[0])
        low, high = delta.quantile([0.025, 0.975])
        positive = float(delta.gt(0).mean())
        axis.hist(delta, bins=40, density=True, alpha=0.78, color="#2a9d8f")
        axis.axvspan(low, high, color="#2a9d8f", alpha=0.13, label="IC 95%")
        axis.axvline(0, color="0.2", linestyle="--", linewidth=1.2, label="diferença zero")
        axis.axvline(observed, color="#e76f51", linewidth=2, label="delta observado")
        axis.set(
            title=pair_labels.get(pair, pair),
            xlabel="Delta macro-F1",
            ylabel="Densidade",
        )
        axis.text(
            0.03,
            0.95,
            f"IC 95% [{low:.3f}, {high:.3f}]\nP(delta > 0) = {positive:.1%}",
            transform=axis.transAxes,
            va="top",
        )
        axis.grid(axis="y", alpha=0.18)
        axis.legend(frameon=False, loc="upper right")
    figure.suptitle(
        f"Distribuições bootstrap pareadas — unidade: {sampling_unit}",
        fontweight="bold",
    )
    figure.tight_layout()
    return figure
