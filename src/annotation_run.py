"""Incremental, resumable annotation runs with per-call telemetry and cost tracking."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm.auto import tqdm

from classify import (
    ANNOTATION_PROMPT_VERSION,
    OUTPUT_FIELDS,
    SYSTEM_PROMPT,
    _user_message,
    build_output_row,
)
from schemas import SCHEMA_VERSION, OffensiveLanguageAnalysis
from verifiers import verify_output

TELEMETRY_FIELDS = [
    "manifest_id",
    "attempt_id",
    "recorded_at_utc",
    "latency_seconds",
    "response_id",
    "response_status",
    "service_tier",
    "input_tokens",
    "cached_input_tokens",
    "output_tokens",
    "cost_usd",
    "prompt_eval_count",
    "eval_count",
    "total_duration_ns",
]

HALT_PROVIDER_ERROR_TYPES = {
    "APIConnectionError",
    "APITimeoutError",
    "AuthenticationError",
    "BadRequestError",
    "ConnectError",
    "ConnectTimeout",
    "InternalServerError",
    "NotFoundError",
    "PermissionDeniedError",
    "RateLimitError",
    "ReadTimeout",
    "ResponseError",
}


@dataclass(frozen=True)
class ModelSpec:
    """Immutable identity and pricing for one annotation route."""

    annotator_id: str
    provider: str
    model: str
    quantization: str = "none"
    input_usd_per_million: float = 0.0
    cached_input_usd_per_million: float = 0.0
    output_usd_per_million: float = 0.0
    max_workers: int = 1

    def __post_init__(self) -> None:
        if self.provider not in {"openai", "ollama"}:
            raise ValueError(f"provider não suportado neste runner: {self.provider!r}")
        if not self.annotator_id or not self.model:
            raise ValueError("annotator_id e model são obrigatórios")
        if self.max_workers < 1:
            raise ValueError("max_workers deve ser maior que zero")
        prices = (
            self.input_usd_per_million,
            self.cached_input_usd_per_million,
            self.output_usd_per_million,
        )
        if any(price < 0 for price in prices):
            raise ValueError("preços não podem ser negativos")


@dataclass(frozen=True)
class InvocationResult:
    """Raw model response and provider telemetry for one call."""

    raw_response: str
    telemetry: Mapping[str, Any]


@dataclass(frozen=True)
class RouteSummary:
    """Compact evidence returned after a route is materialized."""

    annotator_id: str
    model: str
    total: int
    completed: int
    pending: int
    ambiguous: int
    errors: int
    valid_schema: int
    all_constraints_pass: int
    cost_usd: float
    elapsed_seconds: float
    output_csv: str
    halted: bool = False
    halt_reason: str = ""


Invoker = Callable[[str, str], InvocationResult]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as stream:
        temporary = Path(stream.name)
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        newline="",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as stream:
        temporary = Path(stream.name)
        frame.to_csv(stream, index=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _stable_order(example_id: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{example_id}".encode()).hexdigest()


def prepare_dry_run_sample(
    source_path: Path,
    population_path: Path,
    output_path: Path,
    *,
    sample_size: int = 20,
    seed: int = 42,
) -> pd.DataFrame:
    """Select a deterministic, split/class-aware sample from the missing population."""

    if sample_size < 6:
        raise ValueError("sample_size deve permitir ao menos um caso por split/classe")
    source = pd.read_csv(source_path, dtype={"id": "string"})
    population = pd.read_csv(population_path, dtype={"id": "string"})
    source_required = {"id", "comentario", "label_final", "links_post"}
    population_required = {"id", "split"}
    if missing := source_required - set(source.columns):
        raise ValueError(f"fonte sem colunas obrigatórias: {sorted(missing)}")
    if missing := population_required - set(population.columns):
        raise ValueError(f"população sem colunas obrigatórias: {sorted(missing)}")
    if source["id"].duplicated().any() or population["id"].duplicated().any():
        raise ValueError("fonte e população precisam ter IDs únicos")

    candidates = population[["id", "split"]].merge(
        source[["id", "comentario", "label_final", "links_post"]],
        on="id",
        how="left",
        validate="one_to_one",
    )
    if candidates[["comentario", "label_final", "links_post"]].isna().any().any():
        raise ValueError("um ou mais IDs da população não existem integralmente na fonte")
    if not candidates["label_final"].isin([0, 1]).all():
        raise ValueError("label_final deve conter somente 0/1")

    groups = [(split, label) for split in ("train", "calibration", "test") for label in (0, 1)]
    base, remainder = divmod(sample_size, len(groups))
    group_sizes = {
        group: len(
            candidates.loc[
                candidates["split"].eq(group[0]) & candidates["label_final"].eq(group[1])
            ]
        )
        for group in groups
    }
    allocation = {group: base for group in groups}
    for group in sorted(groups, key=lambda item: (-group_sizes[item], item))[:remainder]:
        allocation[group] += 1

    selected: list[pd.DataFrame] = []
    for split, label in groups:
        size = allocation[(split, label)]
        subset = candidates.loc[
            candidates["split"].eq(split) & candidates["label_final"].eq(label)
        ].copy()
        if len(subset) < size:
            raise ValueError(
                f"estrato {(split, label)} possui {len(subset)} casos; esperado {size}"
            )
        subset["_stable_order"] = subset["id"].map(lambda value: _stable_order(str(value), seed))
        subset["_group_rank"] = subset.groupby("links_post").cumcount()
        selected.append(subset.sort_values(["_group_rank", "_stable_order"]).head(size))

    sample = pd.concat(selected, ignore_index=True).sort_values(["split", "label_final", "id"])
    sample = sample.assign(
        text=sample["comentario"],
        label=sample["label_final"].map({0: "non_offensive", 1: "offensive"}),
        source_split=sample["split"],
    )[["id", "text", "label", "label_final", "links_post", "source_split"]].reset_index(drop=True)
    if len(sample) != sample_size or sample["id"].duplicated().any():
        raise RuntimeError("amostra produzida com tamanho ou unicidade inválidos")
    _atomic_write_csv(sample, output_path)
    return sample


def prepare_full_population(
    source_path: Path,
    split_path: Path,
    output_path: Path,
    *,
    expected_rows: int = 7000,
) -> pd.DataFrame:
    """Materialize the complete source with its frozen grouped split."""

    source = pd.read_csv(source_path, dtype={"id": "string"})
    assignments = pd.read_csv(split_path, dtype={"id": "string"})
    source_required = {"id", "comentario", "label_final", "links_post"}
    assignment_required = {"id", "links_post", "label_final", "split"}
    if missing := source_required - set(source.columns):
        raise ValueError(f"fonte sem colunas obrigatórias: {sorted(missing)}")
    if missing := assignment_required - set(assignments.columns):
        raise ValueError(f"split sem colunas obrigatórias: {sorted(missing)}")
    if source["id"].duplicated().any() or assignments["id"].duplicated().any():
        raise ValueError("fonte e split precisam ter IDs únicos")
    if len(source) != expected_rows or len(assignments) != expected_rows:
        raise ValueError(
            "fonte e split precisam cobrir exatamente "
            f"{expected_rows} linhas; recebido {len(source)} e {len(assignments)}"
        )

    source_ids = set(source["id"].astype(str))
    assignment_ids = set(assignments["id"].astype(str))
    if source_ids != assignment_ids:
        raise ValueError(
            "fonte e split possuem conjuntos de IDs diferentes: "
            f"somente_fonte={len(source_ids - assignment_ids)}, "
            f"somente_split={len(assignment_ids - source_ids)}"
        )
    if not source["label_final"].isin([0, 1]).all():
        raise ValueError("label_final da fonte deve conter somente 0/1")
    if not assignments["label_final"].isin([0, 1]).all():
        raise ValueError("label_final do split deve conter somente 0/1")
    expected_splits = {"train", "calibration", "test"}
    if set(assignments["split"].dropna().unique()) != expected_splits:
        raise ValueError("split deve conter exatamente train, calibration e test")

    source = source.assign(_source_order=range(len(source)))
    population = source[["id", "comentario", "label_final", "links_post", "_source_order"]].merge(
        assignments[["id", "links_post", "label_final", "split"]],
        on="id",
        how="inner",
        validate="one_to_one",
        suffixes=("_source", "_split"),
    )
    if population[["comentario", "links_post_source", "links_post_split"]].isna().any().any():
        raise ValueError("fonte e split não podem conter texto ou links_post ausentes")
    if not population["label_final_source"].eq(population["label_final_split"]).all():
        raise ValueError("label_final diverge entre fonte e split")
    if (
        not population["links_post_source"]
        .astype(str)
        .eq(population["links_post_split"].astype(str))
        .all()
    ):
        raise ValueError("links_post diverge entre fonte e split")

    population = population.sort_values("_source_order").assign(
        text=lambda frame: frame["comentario"],
        label=lambda frame: frame["label_final_source"].map({0: "non_offensive", 1: "offensive"}),
        label_final=lambda frame: frame["label_final_source"],
        links_post=lambda frame: frame["links_post_source"],
        source_split=lambda frame: frame["split"],
    )[["id", "text", "label", "label_final", "links_post", "source_split"]]
    population = population.reset_index(drop=True)
    if len(population) != expected_rows or population["id"].duplicated().any():
        raise RuntimeError("população completa possui tamanho ou unicidade inválidos")
    _atomic_write_csv(population, output_path)
    return population


def ensure_run_manifest(
    manifest_path: Path,
    sample_path: Path,
    specs: Iterable[ModelSpec],
    *,
    run_id: str,
    run_mode: str,
    execution_policy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create one immutable manifest or validate an existing identical manifest."""

    sample = pd.read_csv(sample_path, dtype={"id": "string"})
    model_specs = [asdict(spec) for spec in specs]
    if len({item["annotator_id"] for item in model_specs}) != len(model_specs):
        raise ValueError("annotator_id precisa ser único no manifesto")
    contract = {
        "run_id": run_id,
        "run_mode": run_mode,
        "sample": {
            "path": str(sample_path.resolve()),
            "sha256": sha256_file(sample_path),
            "rows": len(sample),
            "ids_sha256": _canonical_hash(sample["id"].astype(str).tolist()),
        },
        "prompt_version": ANNOTATION_PROMPT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "models": model_specs,
        "execution_policy": dict(execution_policy or {}),
    }
    manifest = {
        "manifest_id": _canonical_hash(contract),
        "created_at_utc": datetime.now(UTC).isoformat(),
        "contract": contract,
    }
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("contract") != contract:
            raise ValueError(
                "manifesto existente diverge da configuração solicitada; use outro run_id"
            )
        return existing
    _atomic_write_text(
        manifest_path,
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
    )
    return manifest


def _read_attr(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def make_openai_invoker(spec: ModelSpec, client: Any | None = None) -> Invoker:
    """Build an OpenAI Responses API invoker that preserves usage metadata."""

    if spec.provider != "openai":
        raise ValueError("spec de OpenAI deve usar provider='openai'")
    if client is None:
        from openai import OpenAI

        client = OpenAI()
    schema = OffensiveLanguageAnalysis.model_json_schema()

    def invoke(text: str, gold_label: str) -> InvocationResult:
        response = client.responses.create(
            model=spec.model,
            input=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _user_message(text, gold_label)},
            ],
            text={
                "format": {
                    "type": "json_schema",
                    "name": "offensive_language_analysis",
                    "description": "Análise estruturada de linguagem ofensiva em PT-BR.",
                    "strict": True,
                    "schema": schema,
                }
            },
        )
        raw = _read_attr(response, "output_text", "")
        if not raw:
            raise RuntimeError(
                "O modelo não produziu texto estruturado "
                f"(status={_read_attr(response, 'status', '')})."
            )
        usage = _read_attr(response, "usage", {}) or {}
        details = _read_attr(usage, "input_tokens_details", {}) or {}
        input_tokens = int(_read_attr(usage, "input_tokens", 0) or 0)
        cached_tokens = int(_read_attr(details, "cached_tokens", 0) or 0)
        output_tokens = int(_read_attr(usage, "output_tokens", 0) or 0)
        billable_input = max(input_tokens - cached_tokens, 0)
        cost = (
            billable_input * spec.input_usd_per_million
            + cached_tokens * spec.cached_input_usd_per_million
            + output_tokens * spec.output_usd_per_million
        ) / 1_000_000
        return InvocationResult(
            raw_response=str(raw),
            telemetry={
                "response_id": _read_attr(response, "id", ""),
                "response_status": _read_attr(response, "status", ""),
                "service_tier": _read_attr(response, "service_tier", "standard"),
                "input_tokens": input_tokens,
                "cached_input_tokens": cached_tokens,
                "output_tokens": output_tokens,
                "cost_usd": cost,
            },
        )

    return invoke


def make_ollama_invoker(spec: ModelSpec, host: str, client: Any | None = None) -> Invoker:
    """Build a serial Ollama invoker with throughput metadata."""

    if spec.provider != "ollama":
        raise ValueError("spec de Ollama deve usar provider='ollama'")
    if spec.max_workers != 1:
        raise ValueError("Qwen/Ollama deve usar max_workers=1 nesta VM compartilhada")
    if client is None:
        from ollama import Client

        client = Client(host=host)
    schema = OffensiveLanguageAnalysis.model_json_schema()

    def invoke(text: str, gold_label: str) -> InvocationResult:
        response = client.chat(
            model=spec.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _user_message(text, gold_label)},
            ],
            think=False,
            format=schema,
            options={"temperature": 0},
        )
        message = _read_attr(response, "message", {}) or {}
        raw = _read_attr(message, "content", "")
        if not raw:
            raise RuntimeError("O Qwen não produziu texto estruturado")
        return InvocationResult(
            raw_response=str(raw),
            telemetry={
                "response_status": "completed",
                "prompt_eval_count": int(_read_attr(response, "prompt_eval_count", 0) or 0),
                "eval_count": int(_read_attr(response, "eval_count", 0) or 0),
                "total_duration_ns": int(_read_attr(response, "total_duration", 0) or 0),
                "cost_usd": 0.0,
            },
        )

    return invoke


class _ExclusiveFileLock:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._stream: Any | None = None

    def __enter__(self) -> _ExclusiveFileLock:
        import fcntl

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = self.path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(self._stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self._stream.close()
            raise RuntimeError(f"rota já está em execução: {self.path}") from exc
        self._stream.seek(0)
        self._stream.truncate()
        self._stream.write(f"pid={os.getpid()}\n")
        self._stream.flush()
        return self

    def __exit__(self, *_: Any) -> None:
        import fcntl

        if self._stream is not None:
            fcntl.flock(self._stream.fileno(), fcntl.LOCK_UN)
            self._stream.close()


def _read_events(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    events: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSONL inválido em {path}:{line_number}") from exc
    return events


def _append_event(path: Path, event: Mapping[str, Any], mutex: threading.Lock) -> None:
    encoded = json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n"
    with mutex, path.open("a", encoding="utf-8") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())


def _route_spec_from_manifest(manifest: Mapping[str, Any], annotator_id: str) -> dict[str, Any]:
    matches = [
        item for item in manifest["contract"]["models"] if item["annotator_id"] == annotator_id
    ]
    if len(matches) != 1:
        raise ValueError(f"manifesto não contém exatamente uma rota {annotator_id!r}")
    return matches[0]


def _execute_one(
    record: Mapping[str, Any],
    spec: ModelSpec,
    manifest_id: str,
    attempt_id: str,
    invoker: Invoker,
) -> dict[str, Any]:
    started = time.monotonic()
    raw_response = ""
    telemetry: dict[str, Any] = {}
    error = ""
    halt_route = False
    try:
        result = invoker(str(record["text"]), str(record["label"]))
        raw_response = result.raw_response
        telemetry = dict(result.telemetry)
        verification = verify_output(str(record["text"]), raw_response)
    except Exception as exc:
        error_type = type(exc).__name__
        error = f"{error_type}: {exc}"
        halt_route = error_type in HALT_PROVIDER_ERROR_TYPES
        verification = verify_output(str(record["text"]), None)
    row = build_output_row(
        {"id": str(record["id"]), "text": str(record["text"]), "label": str(record["label"])},
        spec.provider,
        spec.model,
        spec.quantization,
        raw_response,
        verification,
        error,
        annotator_id=spec.annotator_id,
        prompt_version=ANNOTATION_PROMPT_VERSION,
        constrain_to_gold=True,
    )
    telemetry = {
        "manifest_id": manifest_id,
        "attempt_id": attempt_id,
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "latency_seconds": time.monotonic() - started,
        **telemetry,
    }
    return {
        "state": "finished",
        "id": str(record["id"]),
        "row": row,
        "telemetry": telemetry,
        "halt_route": halt_route,
    }


def _materialize_events(
    events: list[dict[str, Any]],
    sample: pd.DataFrame,
    output_path: Path,
) -> pd.DataFrame:
    by_id = {str(event["id"]): event for event in events if event.get("state") == "finished"}
    rows: list[dict[str, Any]] = []
    for example_id in sample["id"].astype(str):
        event = by_id.get(example_id)
        if event is None:
            continue
        row = dict(event["row"])
        row.update({field: event["telemetry"].get(field, "") for field in TELEMETRY_FIELDS})
        rows.append(row)
    result = pd.DataFrame.from_records(rows, columns=[*OUTPUT_FIELDS, *TELEMETRY_FIELDS])
    _atomic_write_csv(result, output_path)
    return result


def _schedule_allowed(
    *,
    spent: float,
    active: int,
    max_cost_usd: float | None,
    cost_reserve_per_call_usd: float | None,
) -> bool:
    if max_cost_usd is None:
        return True
    if cost_reserve_per_call_usd is None or cost_reserve_per_call_usd <= 0:
        raise ValueError("teto de custo exige cost_reserve_per_call_usd positivo")
    return spent + (active + 1) * cost_reserve_per_call_usd <= max_cost_usd


def run_annotation_route(
    sample_path: Path,
    manifest_path: Path,
    output_dir: Path,
    spec: ModelSpec,
    invoker: Invoker,
    *,
    max_cost_usd: float | None = None,
    cost_reserve_per_call_usd: float | None = None,
    resume_after_halt: bool = False,
) -> RouteSummary:
    """Run missing model/ID pairs and persist each completed attempt immediately."""

    started = time.monotonic()
    sample = pd.read_csv(sample_path, dtype={"id": "string"}, keep_default_na=False)
    required = {"id", "text", "label"}
    if missing := required - set(sample.columns):
        raise ValueError(f"amostra sem colunas obrigatórias: {sorted(missing)}")
    if sample["id"].duplicated().any():
        raise ValueError("amostra contém IDs duplicados")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = _route_spec_from_manifest(manifest, spec.annotator_id)
    if expected != asdict(spec):
        raise ValueError("ModelSpec diverge do manifesto imutável")
    if manifest["contract"]["sample"]["sha256"] != sha256_file(sample_path):
        raise ValueError("amostra diverge do hash registrado no manifesto")

    output_dir.mkdir(parents=True, exist_ok=True)
    event_path = output_dir / f"{spec.annotator_id}_attempts.jsonl"
    csv_path = output_dir / f"{spec.annotator_id}_annotations.csv"
    lock_path = output_dir / f".{spec.annotator_id}.lock"
    append_mutex = threading.Lock()

    with _ExclusiveFileLock(lock_path):
        events = _read_events(event_path)
        started_by_id: dict[str, dict[str, Any]] = {}
        finished_by_id: dict[str, dict[str, Any]] = {}
        for event in events:
            state = event.get("state")
            example_id = str(event.get("id", ""))
            if state == "started":
                if example_id in started_by_id:
                    raise ValueError(f"início duplicado para ID {example_id}")
                started_by_id[example_id] = event
            elif state == "finished":
                if example_id in finished_by_id:
                    raise ValueError(f"finalização duplicada para ID {example_id}")
                finished_by_id[example_id] = event
            else:
                raise ValueError(f"estado de evento inválido: {state!r}")
        claimed_ids = set(started_by_id)
        completed_ids = set(finished_by_id)
        if completed_ids - claimed_ids:
            raise ValueError("há finalização sem evento started correspondente")
        for example_id, finished in finished_by_id.items():
            started_attempt = started_by_id[example_id]["telemetry"].get("attempt_id")
            finished_attempt = finished["telemetry"].get("attempt_id")
            if started_attempt != finished_attempt:
                raise ValueError(f"attempt_id divergente para ID {example_id}")
        sample_ids = set(sample["id"].astype(str))
        if extras := claimed_ids - sample_ids:
            raise ValueError(f"eventos fora da amostra: {sorted(extras)}")
        for event in events:
            if event["telemetry"].get("manifest_id") != manifest["manifest_id"]:
                raise ValueError("evento pertence a outro manifesto")

        pending_records = [
            record
            for record in sample.to_dict(orient="records")
            if str(record["id"]) not in claimed_ids
        ]
        finished_events = list(finished_by_id.values())
        spent = sum(float(event["telemetry"].get("cost_usd", 0) or 0) for event in finished_events)
        error_count = sum(bool(event["row"].get("error")) for event in finished_events)
        ambiguous_count = len(claimed_ids - completed_ids)
        halt_reasons = [
            str(event["row"].get("error", ""))
            for event in finished_events
            if event.get("halt_route")
        ]
        halted = bool(halt_reasons)
        halt_reason = halt_reasons[0] if halt_reasons else ""
        progress = tqdm(
            total=len(sample),
            initial=len(finished_events),
            desc=f"{spec.annotator_id}:{spec.model}",
            unit="id",
            dynamic_ncols=True,
        )
        pending_iter = iter(pending_records)
        active: dict[Future[dict[str, Any]], dict[str, Any]] = {}
        exhausted = halted and not resume_after_halt

        def submit_available(executor: ThreadPoolExecutor) -> None:
            nonlocal exhausted
            while not exhausted and len(active) < spec.max_workers:
                if not _schedule_allowed(
                    spent=spent,
                    active=len(active),
                    max_cost_usd=max_cost_usd,
                    cost_reserve_per_call_usd=cost_reserve_per_call_usd,
                ):
                    exhausted = True
                    return
                try:
                    record = next(pending_iter)
                except StopIteration:
                    exhausted = True
                    return
                attempt_id = str(uuid.uuid4())
                started_event = {
                    "state": "started",
                    "id": str(record["id"]),
                    "telemetry": {
                        "manifest_id": manifest["manifest_id"],
                        "attempt_id": attempt_id,
                        "recorded_at_utc": datetime.now(UTC).isoformat(),
                    },
                }
                _append_event(event_path, started_event, append_mutex)
                events.append(started_event)
                started_by_id[str(record["id"])] = started_event
                future = executor.submit(
                    _execute_one,
                    record,
                    spec,
                    manifest["manifest_id"],
                    attempt_id,
                    invoker,
                )
                active[future] = record

        with ThreadPoolExecutor(max_workers=spec.max_workers) as executor:
            submit_available(executor)
            while active:
                done, _ = wait(active, return_when="FIRST_COMPLETED")
                for future in done:
                    active.pop(future)
                    event = future.result()
                    _append_event(event_path, event, append_mutex)
                    events.append(event)
                    finished_events.append(event)
                    finished_by_id[str(event["id"])] = event
                    spent += float(event["telemetry"].get("cost_usd", 0) or 0)
                    error_count += bool(event["row"].get("error"))
                    if event.get("halt_route"):
                        halted = True
                        exhausted = True
                        if not halt_reason:
                            halt_reason = str(event["row"].get("error", ""))
                    progress.update(1)
                    completed = len(finished_events)
                    projected = spent / completed * len(sample) if completed else 0.0
                    progress.set_postfix(
                        pending=len(sample) - completed,
                        ambiguous=ambiguous_count,
                        errors=error_count,
                        cost=f"${spent:.4f}",
                        projected=f"${projected:.2f}",
                    )
                submit_available(executor)
        progress.close()

        result = _materialize_events(finished_events, sample, csv_path)

    valid_schema = int(result["valid_schema"].eq("true").sum()) if not result.empty else 0
    constraints = int(result["all_constraints_pass"].eq("true").sum()) if not result.empty else 0
    return RouteSummary(
        annotator_id=spec.annotator_id,
        model=spec.model,
        total=len(sample),
        completed=len(result),
        pending=len(sample) - len(started_by_id),
        ambiguous=len(started_by_id) - len(result),
        errors=int(result["error"].ne("").sum()) if not result.empty else 0,
        valid_schema=valid_schema,
        all_constraints_pass=constraints,
        cost_usd=float(pd.to_numeric(result["cost_usd"], errors="coerce").fillna(0).sum()),
        elapsed_seconds=time.monotonic() - started,
        output_csv=str(csv_path),
        halted=halted,
        halt_reason=halt_reason,
    )


def summarize_routes(output_dir: Path, specs: Iterable[ModelSpec]) -> pd.DataFrame:
    """Return a compact, non-sensitive summary of materialized route CSVs."""

    manifest_path = output_dir / "annotation_run_manifest.json"
    total = 0
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        total = int(manifest["contract"]["sample"]["rows"])
    rows: list[dict[str, Any]] = []
    for spec in specs:
        path = output_dir / f"{spec.annotator_id}_annotations.csv"
        event_path = output_dir / f"{spec.annotator_id}_attempts.jsonl"
        events = _read_events(event_path)
        started_ids = {str(event["id"]) for event in events if event.get("state") == "started"}
        finished_ids = {str(event["id"]) for event in events if event.get("state") == "finished"}
        halt_reasons = [
            str(event.get("row", {}).get("error", ""))
            for event in events
            if event.get("state") == "finished" and event.get("halt_route")
        ]
        if not path.exists():
            rows.append(
                {
                    "annotator_id": spec.annotator_id,
                    "model": spec.model,
                    "rows": 0,
                    "started": len(started_ids),
                    "pending": max(total - len(started_ids), 0),
                    "ambiguous": len(started_ids - finished_ids),
                    "errors": 0,
                    "valid_schema": 0,
                    "all_constraints_pass": 0,
                    "cost_usd": 0.0,
                    "mean_latency_seconds": 0.0,
                    "halted": bool(halt_reasons),
                    "halt_reason": halt_reasons[0] if halt_reasons else "",
                }
            )
            continue
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        rows.append(
            {
                "annotator_id": spec.annotator_id,
                "model": spec.model,
                "rows": len(frame),
                "started": len(started_ids),
                "pending": max(total - len(started_ids), 0),
                "ambiguous": len(started_ids - finished_ids),
                "errors": int(frame["error"].ne("").sum()),
                "valid_schema": int(frame["valid_schema"].eq("true").sum()),
                "all_constraints_pass": int(frame["all_constraints_pass"].eq("true").sum()),
                "cost_usd": float(
                    pd.to_numeric(frame["cost_usd"], errors="coerce").fillna(0).sum()
                ),
                "mean_latency_seconds": float(
                    pd.to_numeric(frame["latency_seconds"], errors="coerce").mean()
                ),
                "halted": bool(halt_reasons),
                "halt_reason": halt_reasons[0] if halt_reasons else "",
            }
        )
    return pd.DataFrame.from_records(rows)
