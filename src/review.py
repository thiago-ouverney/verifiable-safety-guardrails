"""Build an auditable GPT comparison and an anonymous Qwen review pass."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

import pandas as pd
from tqdm.auto import tqdm

from schemas import SCHEMA_VERSION, QwenReview
from verifiers import verify_output

REVIEW_PROMPT_VERSION = "ptbr-offensive-qwen-review-v2"
STRUCTURED_FIELDS = ("target", "target_type", "attack", "context", "evidence", "pred")
CHECK_FIELDS = (
    "valid_schema",
    "evidence_consistency",
    "target_required",
    "offensive_requires_attack",
    "non_offensive_consistency",
    "decision_matches_gold",
    "all_constraints_pass",
)
ANNOTATION_REQUIRED_FIELDS = {
    "id",
    "text",
    "gold",
    "annotator_id",
    "provider",
    "model",
    "prompt_version",
    "schema_version",
    "raw_response",
    "analysis_json",
    "error",
    *STRUCTURED_FIELDS,
    *CHECK_FIELDS,
}

REVIEW_SYSTEM_PROMPT = """Você revisa anotações estruturadas de linguagem ofensiva em PT-BR.

O rótulo binário informado em <rotulo_binario_fixo> foi decidido pela anotação humana da base e
é imutável. Não o reclassifique. Você receberá dois candidatos anônimos, em ordem variada por
exemplo, e verificações formais determinísticas. Compare cada campo com o texto original.

Regras:
- preserve decision exatamente igual ao rótulo fixo;
- para offensive, evidence deve ser trecho literal, contíguo e não vazio do texto;
- para non_offensive, evidence deve ser vazio;
- escolha candidate_a ou candidate_b somente se o candidato inteiro estiver correto;
- use synthesized quando precisar combinar ou corrigir campos;
- use unresolved quando não houver base suficiente e liste os campos em unresolved_fields;
- não suponha a identidade dos candidatos e não acrescente campos fora do schema.
"""


def _cell(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    return str(value)


def _as_bool(value: Any) -> bool:
    return _cell(value).strip().lower() in {"true", "1", "yes"}


def _analysis_from_row(row: Mapping[str, Any]) -> dict[str, str]:
    return {
        "target": _cell(row.get("target")),
        "target_type": _cell(row.get("target_type")),
        "attack": _cell(row.get("attack")),
        "evidence": _cell(row.get("evidence")),
        "context": _cell(row.get("context")),
        "decision": _cell(row.get("pred")),
    }


def _normalize_for_agreement(field: str, value: Any) -> str:
    text = _cell(value)
    if field == "target":
        return " ".join(text.split())
    return text


def _candidate_order(example_id: str) -> tuple[str, str]:
    digest = hashlib.sha256(example_id.encode("utf-8")).digest()
    return ("gpt_a", "gpt_b") if digest[0] % 2 == 0 else ("gpt_b", "gpt_a")


def _read_annotation(path: Path, expected_annotator: str) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = ANNOTATION_REQUIRED_FIELDS - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: colunas ausentes: {', '.join(sorted(missing))}")
    if frame.empty:
        raise ValueError(f"{path}: arquivo de anotação vazio")
    if frame["id"].duplicated().any():
        duplicates = frame.loc[frame["id"].duplicated(), "id"].tolist()
        raise ValueError(f"{path}: IDs duplicados: {duplicates}")
    annotators = set(frame["annotator_id"])
    if annotators != {expected_annotator}:
        raise ValueError(
            f"{path}: annotator_id esperado {expected_annotator!r}, recebido {sorted(annotators)}"
        )
    return frame.set_index("id", drop=False).sort_index()


def _validate_common_rows(frames: Mapping[str, pd.DataFrame]) -> list[str]:
    first_name, first = next(iter(frames.items()))
    expected_ids = set(first.index)
    for name, frame in frames.items():
        if set(frame.index) != expected_ids:
            missing = sorted(expected_ids - set(frame.index))
            extra = sorted(set(frame.index) - expected_ids)
            raise ValueError(f"{name}: cobertura incompatível; ausentes={missing}; extras={extra}")
        for column in ("text", "gold", "schema_version", "prompt_version"):
            mismatch = frame[column].ne(first[column])
            if mismatch.any():
                ids = frame.index[mismatch].tolist()
                raise ValueError(f"{name}: {column} diverge de {first_name} nos IDs {ids}")
    if frames["gpt_a"]["model"].iloc[0] == frames["gpt_b"]["model"].iloc[0]:
        raise ValueError("GPT A e GPT B precisam usar IDs de modelo distintos")
    return sorted(expected_ids)


def prepare_review_inputs(
    gpt_a_path: Path,
    gpt_b_path: Path,
    qwen_initial_path: Path | None = None,
    source_path: Path | None = None,
) -> pd.DataFrame:
    """Validate the two GPT runs and optionally attach legacy Qwen diagnostics."""

    frames = {
        "gpt_a": _read_annotation(gpt_a_path, "gpt_a"),
        "gpt_b": _read_annotation(gpt_b_path, "gpt_b"),
    }
    if qwen_initial_path is not None:
        frames["qwen_initial"] = _read_annotation(qwen_initial_path, "qwen_initial")
    ids = _validate_common_rows(frames)

    links_by_id: dict[str, str] = {}
    if source_path is not None:
        source = pd.read_csv(source_path, dtype={"id": "string"})
        required = {"id", "links_post"}
        missing = required - set(source.columns)
        if missing:
            raise ValueError(f"{source_path}: colunas ausentes: {', '.join(sorted(missing))}")
        links_by_id = source.set_index(source["id"].astype(str))["links_post"].map(_cell).to_dict()

    rows: list[dict[str, str]] = []
    for example_id in ids:
        first = frames["gpt_a"].loc[example_id]
        row: dict[str, str] = {
            "id": example_id,
            "text": _cell(first["text"]),
            "gold": _cell(first["gold"]),
            "links_post": links_by_id.get(example_id, ""),
        }
        for source_name, frame in frames.items():
            source_row = frame.loc[example_id]
            for column in (
                "annotator_id",
                "provider",
                "model",
                "quantization",
                "prompt_version",
                "schema_version",
                "raw_response",
                "analysis_json",
                "error",
                *STRUCTURED_FIELDS,
                *CHECK_FIELDS,
            ):
                row[f"{source_name}_{column}"] = _cell(source_row.get(column))

        divergent_fields = [
            field
            for field in STRUCTURED_FIELDS
            if _normalize_for_agreement(field, frames["gpt_a"].loc[example_id, field])
            != _normalize_for_agreement(field, frames["gpt_b"].loc[example_id, field])
        ]
        row["gpt_agreement_count"] = str(len(STRUCTURED_FIELDS) - len(divergent_fields))
        row["gpt_agreement_all"] = str(not divergent_fields).lower()
        row["gpt_divergent_fields"] = ",".join(divergent_fields)

        candidate_a_source, candidate_b_source = _candidate_order(example_id)
        row["candidate_a_source"] = candidate_a_source
        row["candidate_b_source"] = candidate_b_source
        for label, source_name in (("a", candidate_a_source), ("b", candidate_b_source)):
            source_row = frames[source_name].loc[example_id]
            row[f"candidate_{label}_json"] = json.dumps(
                _analysis_from_row(source_row), ensure_ascii=False, separators=(",", ":")
            )
            row[f"candidate_{label}_checks_json"] = json.dumps(
                {field: _as_bool(source_row[field]) for field in CHECK_FIELDS},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        rows.append(row)
    return pd.DataFrame.from_records(rows)


def build_human_review_package(review_inputs: pd.DataFrame) -> pd.DataFrame:
    """Expose anonymous GPT candidates and checks without running an adjudicator model."""

    if review_inputs.empty:
        raise ValueError("Os insumos de revisão estão vazios")
    if review_inputs["id"].duplicated().any():
        raise ValueError("review_inputs contém IDs duplicados")

    rows: list[dict[str, str]] = []
    for source in review_inputs.to_dict(orient="records"):
        row = {key: _cell(value) for key, value in source.items()}
        for label in ("a", "b"):
            analysis = json.loads(row[f"candidate_{label}_json"])
            checks = json.loads(row[f"candidate_{label}_checks_json"])
            for field in STRUCTURED_FIELDS:
                analysis_field = "decision" if field == "pred" else field
                row[f"candidate_{label}_{field}"] = _cell(analysis.get(analysis_field))
            for field in CHECK_FIELDS:
                row[f"candidate_{label}_{field}"] = str(bool(checks.get(field, False))).lower()

        formal_failure = any(
            bool(row[f"{source_name}_error"])
            or not _as_bool(row[f"{source_name}_all_constraints_pass"])
            or not _as_bool(row[f"{source_name}_decision_matches_gold"])
            for source_name in ("gpt_a", "gpt_b")
        )
        row["review_mode"] = "human_only"
        row["needs_human_attention"] = str(
            formal_failure or not _as_bool(row["gpt_agreement_all"])
        ).lower()
        rows.append(row)
    return pd.DataFrame.from_records(rows)


class QwenReviewerBackend(Protocol):
    provider: str
    model: str

    def review(
        self,
        text: str,
        gold_label: str,
        candidate_a: Mapping[str, Any],
        candidate_b: Mapping[str, Any],
        checks_a: Mapping[str, Any],
        checks_b: Mapping[str, Any],
    ) -> str:
        """Return one QwenReview JSON object."""


class OllamaQwenReviewer:
    """Second-pass Qwen reviewer using Ollama structured output."""

    provider = "ollama"

    def __init__(
        self,
        model: str,
        host: str | None = None,
        client: Any | None = None,
    ) -> None:
        self.model = model
        if client is None:
            try:
                from ollama import Client
            except ImportError as exc:  # pragma: no cover - broken installation only
                raise RuntimeError("Instale as dependências com: make setup") from exc
            client = Client(host=host) if host else Client()
        self._client = client

    def review(
        self,
        text: str,
        gold_label: str,
        candidate_a: Mapping[str, Any],
        candidate_b: Mapping[str, Any],
        checks_a: Mapping[str, Any],
        checks_b: Mapping[str, Any],
    ) -> str:
        payload = {
            "texto": text,
            "rotulo_binario_fixo": gold_label,
            "candidate_a": candidate_a,
            "candidate_a_deterministic_checks": checks_a,
            "candidate_b": candidate_b,
            "candidate_b_deterministic_checks": checks_b,
        }
        response = self._client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": REVIEW_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            think=False,
            format=QwenReview.model_json_schema(),
            options={"temperature": 0},
        )
        raw = response.message.content
        if not raw:
            raise RuntimeError("O Qwen revisor não produziu texto estruturado")
        return raw


QWEN_REVIEW_FIELDS = [
    "id",
    "provider",
    "model",
    "prompt_version",
    "schema_version",
    "raw_response",
    "review_action",
    "rationale",
    "unresolved_fields",
    "pred",
    "target",
    "target_type",
    "attack",
    "context",
    "evidence",
    *CHECK_FIELDS,
    "error",
]


def run_qwen_review(
    review_inputs: pd.DataFrame,
    output_path: Path,
    reviewer: QwenReviewerBackend,
) -> pd.DataFrame:
    """Execute the reviewer without exposing annotator identity or qwen_initial."""

    rows: list[dict[str, str]] = []
    progress = tqdm(
        review_inputs.to_dict(orient="records"),
        total=len(review_inputs),
        desc="Revisando com Qwen",
        unit="texto",
        dynamic_ncols=True,
    )
    for source in progress:
        raw_response = ""
        error = ""
        parsed: QwenReview | None = None
        verification = verify_output(source["text"], None)
        try:
            raw_response = reviewer.review(
                source["text"],
                source["gold"],
                json.loads(source["candidate_a_json"]),
                json.loads(source["candidate_b_json"]),
                json.loads(source["candidate_a_checks_json"]),
                json.loads(source["candidate_b_checks_json"]),
            )
            parsed = QwenReview.model_validate_json(raw_response)
            verification = verify_output(source["text"], parsed.analysis)
        except Exception as exc:  # keep the remaining review package auditable
            error = f"{type(exc).__name__}: {exc}"

        analysis = parsed.analysis.model_dump(mode="json") if parsed else {}
        checks = verification.checks_dict()
        decision_matches_gold = bool(parsed and analysis.get("decision") == source["gold"])
        row = {
            "id": source["id"],
            "provider": reviewer.provider,
            "model": reviewer.model,
            "prompt_version": REVIEW_PROMPT_VERSION,
            "schema_version": SCHEMA_VERSION,
            "raw_response": raw_response,
            "review_action": parsed.review_action.value if parsed else "",
            "rationale": parsed.rationale if parsed else "",
            "unresolved_fields": (
                json.dumps(parsed.unresolved_fields, ensure_ascii=False) if parsed else ""
            ),
            "pred": _cell(analysis.get("decision")),
            "target": _cell(analysis.get("target")),
            "target_type": _cell(analysis.get("target_type")),
            "attack": _cell(analysis.get("attack")),
            "context": _cell(analysis.get("context")),
            "evidence": _cell(analysis.get("evidence")),
            **{field: str(bool(checks.get(field, False))).lower() for field in CHECK_FIELDS[:-2]},
            "decision_matches_gold": str(decision_matches_gold).lower(),
            "all_constraints_pass": str(verification.all_constraints_pass).lower(),
            "error": error or verification.schema_error,
        }
        rows.append(row)
        progress.set_postfix(id=source["id"], erro=bool(row["error"]))

    result = pd.DataFrame.from_records(rows, columns=QWEN_REVIEW_FIELDS)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False, encoding="utf-8")
    return result


def merge_review_package(
    review_inputs: pd.DataFrame,
    qwen_reviews: pd.DataFrame,
) -> pd.DataFrame:
    """Combine provenance, agreement and reviewer recommendation for human inspection."""

    if qwen_reviews["id"].duplicated().any():
        raise ValueError("qwen_reviews contém IDs duplicados")
    if set(qwen_reviews["id"]) != set(review_inputs["id"]):
        raise ValueError("qwen_reviews precisa cobrir exatamente os IDs de review_inputs")

    reviews = qwen_reviews.set_index("id", drop=False)
    rows: list[dict[str, str]] = []
    for source in review_inputs.to_dict(orient="records"):
        review = reviews.loc[source["id"]]
        row = {key: _cell(value) for key, value in source.items()}
        for column in QWEN_REVIEW_FIELDS:
            if column != "id":
                row[f"qwen_review_{column}"] = _cell(review[column])

        initial_review_agree = all(
            _normalize_for_agreement(field, row[f"qwen_initial_{field}"])
            == _normalize_for_agreement(field, row[f"qwen_review_{field}"])
            for field in STRUCTURED_FIELDS
        )
        formal_failure = any(
            not _as_bool(row[f"{source_name}_all_constraints_pass"])
            or not _as_bool(row[f"{source_name}_decision_matches_gold"])
            for source_name in ("gpt_a", "gpt_b", "qwen_initial", "qwen_review")
        )
        unresolved = row["qwen_review_review_action"] == "unresolved"
        row["qwen_initial_vs_review_agree"] = str(initial_review_agree).lower()
        row["needs_human_attention"] = str(
            formal_failure
            or not _as_bool(row["gpt_agreement_all"])
            or unresolved
            or bool(row["qwen_review_error"])
        ).lower()
        rows.append(row)
    return pd.DataFrame.from_records(rows)


def build_ollama_reviewer_from_env() -> OllamaQwenReviewer:
    model = os.getenv("QWEN_MODEL") or os.getenv("OLLAMA_MODEL", "qwen3:4b")
    return OllamaQwenReviewer(model=model, host=os.getenv("OLLAMA_HOST"))
