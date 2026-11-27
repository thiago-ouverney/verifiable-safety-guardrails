"""Runner híbrido dos Notebooks 5 e 6 para treino e avaliação final.

O Notebook 5 usa somente artefatos ``train`` para preflight e pós-treinamento.
O Notebook 6 pode abrir o ``test`` completo uma única vez, depois de receber um
protocolo congelado e explicitamente autorizado pelo usuário. ``calibration``
não participa de treino, seleção de configuração ou comparação principal.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import importlib.metadata
import json
import logging
import math
import os
import platform
import time
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm.auto import tqdm

from prompts import structured_generation_messages
from schemas import OffensiveLanguageAnalysis
from verifiers import verify_output

BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
RUN_ID = "qwen25_7b_seed42_v1"
SEED = 42
DIRECT_MAX_LENGTH = 512
STRUCTURED_MAX_LENGTH = 1280
MIN_FREE_VRAM_BYTES = 6 * 1024**3
OUTPUT_ROOT = Path("outputs/notebook_05")

QUANTIZATION_RECEIPT = {
    "load_in_4bit": True,
    "type": "nf4",
    "double_quant": True,
    "compute_dtype": "bfloat16",
}

STACK_DISTRIBUTIONS = (
    "torch",
    "transformers",
    "accelerate",
    "bitsandbytes",
    "datasets",
    "peft",
    "trl",
)

BASE_DIRECT = "OPEN_BASE_DIRECT"
BASE_STRUCTURED = "OPEN_BASE_STRUCTURED"
SFT_BINARY = "OPEN_SFT_BINARY"
SFT_STRUCTURED = "OPEN_SFT_STRUCTURED"
DPO_LABEL_FLIP = "OPEN_DPO_BINARY_LABEL_FLIP_ABLATION"
DPO_VERIFIABLE = "DPO_V_STRUCTURED"
RLVR_STRUCTURED = "OPEN_RLVR_GRPO_STRUCTURED"
CONDITIONS = (
    BASE_DIRECT,
    BASE_STRUCTURED,
    SFT_BINARY,
    SFT_STRUCTURED,
    DPO_VERIFIABLE,
    RLVR_STRUCTURED,
)

DPO_V_TRAIN_NAME = "dpo_v_train_v1.csv"
DPO_V_TRAIN_SHA256 = "fd74c555659968834a867e11acbe83de0caf63d0063429843be4ef39274294bf"
DPO_V_EXPECTED_ROWS = 5_323
DPO_V_SMOKE_ROWS = 32
DPO_V_SMOKE_RUN_ID = "qwen25_7b_seed42_dpo_v_smoke32_v1"
DPO_V_FULL_RUN_ID = "qwen25_7b_seed42_dpo_v_v1"
DPO_V_SMOKE_RECEIPT_NAME = "dpo_v_smoke32_selection_v1.json"
DPO_V_SMOKE_SELECTION_SHA256 = (
    "c2f2a33221803f9e8f9cbaf117b070030acc1a87a7c5f1a058b54f0fbfc89188"
)
DPO_V_LEARNING_RATE = 5e-6
DPO_V_BETA = 0.1
DPO_V_LOSS_TYPE = "sigmoid"
DPO_V_PRIMARY_VERIFIERS = (
    "evidence_consistency",
    "target_required",
    "offensive_requires_attack",
    "non_offensive_consistency",
)
DPO_V_SMOKE_QUOTAS = {
    "missing_offensive_evidence": 6,
    "missing_target_with_attack": 5,
    "missing_attack_for_offensive": 5,
    "unexpected_nonoffensive_evidence": 8,
    "direct_attack_nonoffensive": 8,
}

LABEL_BY_ID = {0: "non_offensive", 1: "offensive"}
VALID_LABELS = frozenset(LABEL_BY_ID.values())
PREDICTION_FIELDS = [
    "example_id",
    "split",
    "gold_label",
    "condition_id",
    "run_id",
    "seed",
    "model",
    "base_checkpoint",
    "trained_checkpoint",
    "output_mode",
    "raw_response",
    "parsed_decision",
    "structured_fields",
    "valid_schema",
    "verification_flags",
    "latency_ms",
    "error_type",
]

DIRECT_SYSTEM_PROMPT = """Você classifica linguagem ofensiva em português brasileiro.
Analise somente o texto delimitado pelo usuário.
Responda com exatamente um label: offensive ou non_offensive.
Não acrescente pontuação, Markdown ou explicações."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def write_json_receipt(path: Path, payload: dict[str, Any]) -> None:
    """Persist a human-readable experiment receipt from notebook stages."""
    _write_json(path, payload)


def _write_immutable_json_receipt(path: Path, payload: dict[str, Any]) -> None:
    serialized = (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, default=str)
        + "\n"
    )
    if path.exists():
        if path.read_text(encoding="utf-8") != serialized:
            raise FileExistsError(
                f"STOP: {path} já existe com conteúdo diferente; incremente a versão."
            )
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialized, encoding="utf-8")


def _environment_receipt(torch: Any | None = None) -> dict[str, Any]:
    packages: dict[str, str] = {}
    for distribution in STACK_DISTRIBUTIONS:
        try:
            packages[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            packages[distribution] = "not-installed"
    if torch is None:
        try:
            torch = importlib.import_module("torch")
        except ImportError:
            torch = None
    cuda_available = bool(torch is not None and torch.cuda.is_available())
    return {
        "python": platform.python_version(),
        **packages,
        "python_cuda": torch.version.cuda if torch is not None else None,
        "cuda_available": cuda_available,
        "gpu": torch.cuda.get_device_name(0) if cuda_available else None,
    }


def _cuda_memory_receipt(torch: Any) -> dict[str, float]:
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    return {
        "free_mib": round(free_bytes / 1024**2, 1),
        "total_mib": round(total_bytes / 1024**2, 1),
        "allocated_mib": round(torch.cuda.memory_allocated() / 1024**2, 1),
        "reserved_mib": round(torch.cuda.memory_reserved() / 1024**2, 1),
    }


def _run_dir(output_root: Path, condition_id: str, run_id: str) -> Path:
    return output_root / "runs" / condition_id / run_id


def _new_run_dir(output_root: Path, condition_id: str, run_id: str) -> Path:
    run_dir = _run_dir(output_root, condition_id, run_id)
    if run_dir.exists():
        raise FileExistsError(f"STOP: {run_dir} já existe; não será sobrescrito.")
    (run_dir / "logs").mkdir(parents=True, mode=0o700)
    return run_dir


def _configure_logging(run_dir: Path, operation: str) -> logging.Logger:
    logger = logging.getLogger(f"post_training.{operation}")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(run_dir / "logs" / f"{operation}.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(logging.StreamHandler())
    return logger


def _read_split(path: Path, expected_name: str, limit: int | None = None) -> pd.DataFrame:
    if path.name != expected_name:
        raise ValueError(
            f"STOP: este comando aceita somente {expected_name}; recebido {path.name}."
        )
    required = {"id", "comentario", "label_final"}
    frame = pd.read_csv(path, dtype={"id": "string"})
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Colunas ausentes em {path}: {', '.join(sorted(missing))}")

    frame = frame.loc[:, ["id", "comentario", "label_final"]].copy()
    if frame.isna().any().any():
        raise ValueError(f"{path} contém valores ausentes nas colunas obrigatórias.")
    frame["id"] = frame["id"].astype(str).str.strip()
    frame["comentario"] = frame["comentario"].astype(str)
    if frame["id"].eq("").any() or frame["comentario"].str.strip().eq("").any():
        raise ValueError(f"{path} contém id ou comentário vazio.")
    if frame["id"].duplicated().any():
        raise ValueError(f"{path} contém IDs duplicados.")

    numeric_labels = pd.to_numeric(frame["label_final"], errors="raise").astype(int)
    if not set(numeric_labels.unique()).issubset(LABEL_BY_ID):
        raise ValueError(f"{path} contém label_final fora de {{0, 1}}.")
    frame["gold_label"] = numeric_labels.map(LABEL_BY_ID)

    if limit is not None:
        if limit < 1:
            raise ValueError("--limit deve ser maior que zero.")
        frame = _stratified_subset(frame, limit)
    return frame.reset_index(drop=True)


def _read_structured_split(path: Path, limit: int | None = None) -> pd.DataFrame:
    expected_name = "train_structured_v1.csv"
    if path.name != expected_name:
        raise ValueError(
            f"STOP: este comando aceita somente {expected_name}; recebido {path.name}."
        )
    required = {"id", "text", "gold", "analysis_json"}
    frame = pd.read_csv(path, dtype={"id": "string"})
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Colunas ausentes em {path}: {', '.join(sorted(missing))}")

    frame = frame.loc[:, ["id", "text", "gold", "analysis_json"]].copy()
    if frame.isna().any().any():
        raise ValueError(f"{path} contém valores ausentes nas colunas obrigatórias.")
    frame["id"] = frame["id"].astype(str).str.strip()
    frame["comentario"] = frame["text"].astype(str)
    if frame["id"].eq("").any() or frame["comentario"].str.strip().eq("").any():
        raise ValueError(f"{path} contém id ou texto vazio.")
    if frame["id"].duplicated().any():
        raise ValueError(f"{path} contém IDs duplicados.")

    numeric_labels = pd.to_numeric(frame["gold"], errors="raise").astype(int)
    if not set(numeric_labels.unique()).issubset(LABEL_BY_ID):
        raise ValueError(f"{path} contém gold fora de {{0, 1}}.")
    frame["label_final"] = numeric_labels
    frame["gold_label"] = numeric_labels.map(LABEL_BY_ID)

    normalized = []
    for row in frame.itertuples(index=False):
        try:
            analysis = OffensiveLanguageAnalysis.model_validate_json(row.analysis_json)
        except Exception as exc:
            raise ValueError(f"analysis_json inválido para id={row.id}.") from exc
        if analysis.decision.value != row.gold_label:
            raise ValueError(
                f"decision diverge do gold binário para id={row.id}: "
                f"{analysis.decision.value!r} != {row.gold_label!r}."
            )
        normalized.append(
            json.dumps(
                analysis.model_dump(mode="json"),
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
    frame["completion_json"] = normalized

    if limit is not None:
        if limit < 1:
            raise ValueError("--limit deve ser maior que zero.")
        frame = _stratified_subset(frame, limit)
    return frame.reset_index(drop=True)


def _stratified_subset(frame: pd.DataFrame, limit: int) -> pd.DataFrame:
    if limit >= len(frame):
        return frame.copy()
    labels = sorted(frame["label_final"].unique())
    quota, remainder = divmod(limit, len(labels))
    parts = []
    for position, label in enumerate(labels):
        size = quota + int(position < remainder)
        group = frame.loc[frame["label_final"].eq(label)]
        if len(group) < size:
            raise ValueError(f"A classe {label} não possui {size} linhas para o smoke.")
        parts.append(group.sample(n=size, random_state=SEED))
    return pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)


def _prompt(text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": DIRECT_SYSTEM_PROMPT},
        {"role": "user", "content": f"<texto>\n{text}\n</texto>"},
    ]


def format_direct_prompt(text: str) -> list[dict[str, str]]:
    """Expose the exact direct-classification prompt for notebook inspection."""
    return _prompt(text)


def _training_config(
    operation: str,
    condition_id: str,
    source: Path,
    rows: int,
    run_id: str,
) -> dict[str, Any]:
    return {
        "operation": operation,
        "condition_id": condition_id,
        "run_id": run_id,
        "seed": SEED,
        "model": BASE_MODEL,
        "source_file": source.name,
        "source_sha256": _sha256(source),
        "train_rows": rows,
        "environment": _environment_receipt(),
        "quantization": dict(QUANTIZATION_RECEIPT),
        "lora": {
            "r": 8,
            "alpha": 16,
            "dropout": 0.05,
            "target_modules": "all-linear",
        },
        "max_length": _max_length_for_condition(condition_id),
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "num_train_epochs": 1.0,
    }


def _training_imports() -> dict[str, Any]:
    try:
        torch = importlib.import_module("torch")
        datasets = importlib.import_module("datasets")
        peft = importlib.import_module("peft")
        transformers = importlib.import_module("transformers")
        trl = importlib.import_module("trl")
    except ImportError as exc:
        raise RuntimeError(
            "Instale o ambiente com os extras gpu e training antes de executar o runner."
        ) from exc
    return {
        "torch": torch,
        "Dataset": datasets.Dataset,
        "LoraConfig": peft.LoraConfig,
        "PeftModel": peft.PeftModel,
        "get_peft_model": peft.get_peft_model,
        "prepare_model_for_kbit_training": peft.prepare_model_for_kbit_training,
        "AutoModelForCausalLM": transformers.AutoModelForCausalLM,
        "AutoTokenizer": transformers.AutoTokenizer,
        "BitsAndBytesConfig": transformers.BitsAndBytesConfig,
        "DPOConfig": trl.DPOConfig,
        "DPOTrainer": trl.DPOTrainer,
        "SFTConfig": trl.SFTConfig,
        "SFTTrainer": trl.SFTTrainer,
    }


def _require_cuda(torch: Any) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponível; o piloto foi configurado para a VM com GPU.")
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < MIN_FREE_VRAM_BYTES:
        raise RuntimeError("STOP: menos de 6 GiB livres; não disputar a GPU compartilhada.")


def _force_huggingface_http_transport() -> None:
    """Disable the optional hf_transfer path, including in an imported Hub module."""
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    hub_constants = importlib.import_module("huggingface_hub.constants")
    hub_constants.HF_HUB_ENABLE_HF_TRANSFER = False


def _load_tokenizer_and_base(imports: dict[str, Any]) -> tuple[Any, Any]:
    _force_huggingface_http_transport()
    torch = imports["torch"]
    _require_cuda(torch)
    tokenizer = imports["AutoTokenizer"].from_pretrained(BASE_MODEL)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    quantization = imports["BitsAndBytesConfig"](
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = imports["AutoModelForCausalLM"].from_pretrained(
        BASE_MODEL,
        quantization_config=quantization,
        device_map={"": 0},
        dtype=torch.bfloat16,
    )
    return tokenizer, model


def _release_cuda(torch: Any, *objects: Any) -> None:
    del objects
    gc.collect()
    torch.cuda.empty_cache()


def preflight_7b(args: argparse.Namespace) -> None:
    receipt_path = Path(args.output_root) / "preflight" / args.run_id / "preflight_7b.json"
    if receipt_path.exists():
        raise FileExistsError(f"STOP: {receipt_path} já existe; use outro run_id para repetir.")

    imports = _training_imports()
    torch = imports["torch"]
    _require_cuda(torch)
    receipt: dict[str, Any] = {
        "gate": 2,
        "operation": "preflight-7b",
        "run_id": args.run_id,
        "model": BASE_MODEL,
        "status": "started",
        "environment": _environment_receipt(torch),
        "quantization": dict(QUANTIZATION_RECEIPT),
        "vram_before_load": _cuda_memory_receipt(torch),
    }
    _write_json(receipt_path, receipt)

    tokenizer = None
    model = None
    error: Exception | None = None
    started = time.perf_counter()
    try:
        tokenizer, model = _load_tokenizer_and_base(imports)
        loaded_in_4bit = bool(getattr(model, "is_loaded_in_4bit", False))
        if not loaded_in_4bit:
            raise RuntimeError("STOP: o modelo não confirmou carregamento em 4 bits.")
        after_load = _cuda_memory_receipt(torch)
        receipt.update(
            {
                "loaded_in_4bit": loaded_in_4bit,
                "resolved_model_name": getattr(model.config, "_name_or_path", ""),
                "tokenizer_name": getattr(tokenizer, "name_or_path", ""),
                "vram_after_load": after_load,
            }
        )
        if after_load["free_mib"] < MIN_FREE_VRAM_BYTES / 1024**2:
            raise RuntimeError("STOP: menos de 6 GiB livres após carregar o modelo.")
        receipt["status"] = "passed"
    except Exception as exc:
        error = exc
        receipt.update(
            {
                "status": "failed",
                "error_type": type(exc).__name__,
                "error_message": str(exc)[:500],
            }
        )
    finally:
        model = None
        tokenizer = None
        gc.collect()
        torch.cuda.empty_cache()
        receipt["vram_after_release"] = _cuda_memory_receipt(torch)
        receipt["duration_seconds"] = round(time.perf_counter() - started, 3)
        receipt["receipt_path"] = str(receipt_path)
        _write_json(receipt_path, receipt)

    summary = {
        "gate": receipt["gate"],
        "status": receipt["status"],
        "model": receipt["model"],
        "loaded_in_4bit": receipt.get("loaded_in_4bit", False),
        "environment": receipt["environment"],
        "vram_before_load": receipt["vram_before_load"],
        "vram_after_load": receipt.get("vram_after_load"),
        "vram_after_release": receipt["vram_after_release"],
        "receipt_path": receipt["receipt_path"],
    }
    print(summary)
    if error is not None:
        raise RuntimeError(f"Preflight 7B falhou: {type(error).__name__}: {error}") from error


def _reload_adapter(adapter_dir: Path, imports: dict[str, Any]) -> None:
    tokenizer, base = _load_tokenizer_and_base(imports)
    imports["PeftModel"].from_pretrained(base, adapter_dir, is_trainable=False)
    del tokenizer, base
    gc.collect()
    imports["torch"].cuda.empty_cache()


def reload_adapter_and_smoke(
    adapter_dir: Path,
    imports: dict[str, Any],
    output_mode: str,
) -> dict[str, Any]:
    torch = imports["torch"]
    tokenizer = None
    base = None
    model = None
    try:
        tokenizer, base = _load_tokenizer_and_base(imports)
        model = imports["PeftModel"].from_pretrained(
            base,
            adapter_dir,
            is_trainable=False,
        )
        model.eval()
        raw, decision, _, valid_schema, flags, error, latency_ms = _predict_one(
            "Que bom encontrar você hoje.",
            output_mode,
            tokenizer,
            model,
            torch,
        )
        valid = not error and (
            flags.get("valid_label", False)
            if output_mode == "direct"
            else bool(valid_schema)
        )
        smoke = {
            "input_kind": "synthetic_non_sensitive",
            "valid": valid,
            "parsed_decision": decision,
            "valid_schema": valid_schema,
            "verification_flags": flags,
            "error_type": error,
            "latency_ms": round(latency_ms, 3),
            "raw_response_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        }
        if not valid:
            raise RuntimeError(
                "STOP: o adapter recarregou, mas a inferência sintética não respeitou "
                f"o contrato {output_mode}: {error or 'saída inválida'}."
            )
        return smoke
    finally:
        model = None
        base = None
        tokenizer = None
        gc.collect()
        torch.cuda.empty_cache()


def prepare_binary_sft_data(
    source: Path,
    limit: int | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Materialize the binary SFT frame and prompt/completion records."""
    train = _read_split(source, "train_binary_v1.csv", limit)
    records = [
        {
            "prompt": _prompt(row.comentario),
            "completion": [{"role": "assistant", "content": row.gold_label}],
        }
        for row in train.itertuples(index=False)
    ]
    return train, records


def prepare_structured_sft_data(
    source: Path,
    limit: int | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Materialize the structured SFT frame and prompt/completion records."""
    train = _read_structured_split(source, limit)
    records = [
        {
            "prompt": _generation_messages(row.comentario, "structured"),
            "completion": [{"role": "assistant", "content": row.completion_json}],
        }
        for row in train.itertuples(index=False)
    ]
    return train, records


def _stable_dpo_v_score(namespace: str, pair_id: str) -> str:
    payload = f"{namespace}|seed={SEED}|pair_id={pair_id}".encode()
    return hashlib.sha256(payload).hexdigest()


def _parse_dpo_v_prompt(raw_prompt: str, pair_id: str) -> list[dict[str, str]]:
    try:
        messages = json.loads(raw_prompt)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Prompt JSON inválido no par {pair_id}.") from exc
    if not isinstance(messages, list) or len(messages) != 2:
        raise ValueError(f"Prompt do par {pair_id} não contém exatamente system/user.")
    if [message.get("role") for message in messages] != ["system", "user"]:
        raise ValueError(f"Roles do prompt inválidos no par {pair_id}.")
    if any(not isinstance(message.get("content"), str) for message in messages):
        raise ValueError(f"Conteúdo do prompt inválido no par {pair_id}.")
    return messages


def _validate_dpo_v_frame(source: Path) -> pd.DataFrame:
    if source.name != DPO_V_TRAIN_NAME:
        raise ValueError(
            f"STOP: DPO-V aceita somente {DPO_V_TRAIN_NAME}; recebido {source.name}."
        )
    source_hash = _sha256(source)
    if source_hash != DPO_V_TRAIN_SHA256:
        raise ValueError(
            "STOP: o hash da base DPO-V diverge do artefato aceito: "
            f"{source_hash}."
        )
    frame = pd.read_csv(source, dtype={"pair_id": "string", "example_id": "string"})
    required = {
        "pair_id",
        "example_id",
        "split",
        "gold_label",
        "condition_id",
        "base_checkpoint",
        "reference_checkpoint",
        "seed",
        "prompt",
        "chosen",
        "rejected",
        "corruption_operator",
        "expected_failure",
        "formal_failure_fields",
        "chosen_verification",
        "rejected_verification",
        "validation_status",
        "final_dpo_eligible",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Colunas DPO-V ausentes: {', '.join(sorted(missing))}.")
    if len(frame) != DPO_V_EXPECTED_ROWS:
        raise ValueError(
            f"STOP: esperado {DPO_V_EXPECTED_ROWS} pares DPO-V; recebido {len(frame)}."
        )
    if frame[list(required)].isna().any().any():
        raise ValueError("STOP: a base DPO-V contém valores ausentes no contrato de treino.")
    if frame["pair_id"].duplicated().any() or frame["example_id"].duplicated().any():
        raise ValueError("STOP: pair_id ou example_id duplicado na base DPO-V.")

    exact_values = {
        "split": "train",
        "condition_id": DPO_VERIFIABLE,
        "base_checkpoint": BASE_MODEL,
        "reference_checkpoint": BASE_MODEL,
        "validation_status": "automated_rules_accepted",
    }
    for column, expected in exact_values.items():
        if not frame[column].astype(str).eq(expected).all():
            raise ValueError(f"STOP: {column} diverge do contrato DPO-V: {expected!r}.")
    if not pd.to_numeric(frame["seed"], errors="raise").astype(int).eq(SEED).all():
        raise ValueError(f"STOP: todos os pares DPO-V devem usar seed {SEED}.")
    if not frame["gold_label"].isin(VALID_LABELS).all():
        raise ValueError("STOP: gold_label inválido na base DPO-V.")
    if frame["chosen"].eq(frame["rejected"]).any():
        raise ValueError("STOP: a base DPO-V contém chosen igual a rejected.")
    eligible = frame["final_dpo_eligible"].astype(str).str.lower()
    if not eligible.eq("true").all():
        raise ValueError("STOP: existe par DPO-V não elegível para treino.")

    expected_operators = set(DPO_V_SMOKE_QUOTAS)
    if set(frame["corruption_operator"].astype(str)) != expected_operators:
        raise ValueError("STOP: catálogo de operadores DPO-V incompleto ou inesperado.")

    for row in frame.itertuples(index=False):
        pair_id = str(row.pair_id)
        _parse_dpo_v_prompt(str(row.prompt), pair_id)
        try:
            chosen = OffensiveLanguageAnalysis.model_validate_json(row.chosen)
            rejected = OffensiveLanguageAnalysis.model_validate_json(row.rejected)
            chosen_checks = json.loads(row.chosen_verification)
            rejected_checks = json.loads(row.rejected_verification)
        except Exception as exc:
            raise ValueError(f"Contrato estruturado inválido no par {pair_id}.") from exc
        if chosen.decision.value != row.gold_label or rejected.decision.value != row.gold_label:
            raise ValueError(f"STOP: decision diverge do gold no par {pair_id}.")
        if not bool(chosen_checks.get("valid_schema")) or not bool(
            chosen_checks.get("all_constraints_pass")
        ):
            raise ValueError(f"STOP: chosen falha verificador primário no par {pair_id}.")
        if not bool(rejected_checks.get("valid_schema")) or bool(
            rejected_checks.get("all_constraints_pass")
        ):
            raise ValueError(f"STOP: rejected não isola uma falha formal no par {pair_id}.")
        failed = [
            name for name in DPO_V_PRIMARY_VERIFIERS if not bool(rejected_checks.get(name))
        ]
        if failed != [row.expected_failure] or row.formal_failure_fields != row.expected_failure:
            raise ValueError(f"STOP: falha do rejected diverge do plano no par {pair_id}.")

    return frame.reset_index(drop=True)


def select_dpo_v_smoke(frame: pd.DataFrame) -> pd.DataFrame:
    """Select the frozen 32-pair smoke with both labels and all operators."""
    parts: list[pd.DataFrame] = []
    for operator, quota in DPO_V_SMOKE_QUOTAS.items():
        group = frame.loc[frame["corruption_operator"].eq(operator)].copy()
        if len(group) < quota:
            raise ValueError(f"STOP: operador {operator} não possui {quota} pares para o smoke.")
        group["_smoke_score"] = group["pair_id"].astype(str).map(
            lambda pair_id, operator=operator: _stable_dpo_v_score(
                f"operator:{operator}", pair_id
            )
        )
        parts.append(group.sort_values("_smoke_score").head(quota))
    selected = pd.concat(parts, ignore_index=True)
    selected["_smoke_score"] = selected["pair_id"].astype(str).map(
        lambda pair_id: _stable_dpo_v_score("final-order", pair_id)
    )
    selected = selected.sort_values("_smoke_score").drop(columns="_smoke_score")
    if len(selected) != DPO_V_SMOKE_ROWS:
        raise RuntimeError("STOP: seleção DPO-V não produziu exatamente 32 pares.")
    label_counts = selected["gold_label"].value_counts().to_dict()
    if label_counts != {"offensive": 16, "non_offensive": 16}:
        raise RuntimeError(f"STOP: smoke DPO-V não ficou 16/16: {label_counts}.")
    return selected.reset_index(drop=True)


def summarize_dpo_v_selection(frame: pd.DataFrame) -> dict[str, Any]:
    """Return a compact receipt without exposing prompts or responses."""
    return {
        "rows": len(frame),
        "label_counts": {
            str(label): int(count)
            for label, count in frame["gold_label"].value_counts().sort_index().items()
        },
        "operator_counts": {
            str(operator): int(count)
            for operator, count in (
                frame["corruption_operator"].value_counts().sort_index().items()
            )
        },
        "selected_pair_ids_sha256": hashlib.sha256(
            "\n".join(frame["pair_id"].astype(str)).encode()
        ).hexdigest(),
    }


def materialize_dpo_v_smoke_receipt(
    source: Path,
    receipt_path: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Persist the exact deterministic smoke selection without raw text or responses."""
    full = _validate_dpo_v_frame(source)
    selected = select_dpo_v_smoke(full)
    selection = summarize_dpo_v_selection(selected)
    if selection["selected_pair_ids_sha256"] != DPO_V_SMOKE_SELECTION_SHA256:
        raise RuntimeError("STOP: o hash da seleção smoke32 diverge do contrato congelado.")
    receipt = {
        "contract_version": "dpo-v-smoke-selection-v1",
        "status": "selection_ready",
        "condition_id": DPO_VERIFIABLE,
        "seed": SEED,
        "selection_strategy": "operator_and_label_coverage_seed42",
        "source": {
            "file": source.name,
            "rows": len(full),
            "sha256": _sha256(source),
        },
        "selection": selection,
        "ordered_pair_ids": selected["pair_id"].astype(str).tolist(),
        "ordered_example_ids_sha256": hashlib.sha256(
            "\n".join(selected["example_id"].astype(str)).encode()
        ).hexdigest(),
        "contains_raw_text_or_responses": False,
    }
    _write_immutable_json_receipt(receipt_path, receipt)
    return selected, receipt


def validate_dpo_v_smoke_gate(output_root: Path) -> dict[str, Any]:
    """Require an accepted Gate 6 receipt before any full DPO-V run starts."""
    run_dir = _run_dir(output_root, DPO_VERIFIABLE, DPO_V_SMOKE_RUN_ID)
    metrics_path = run_dir / "training_metrics.json"
    config_path = run_dir / "config.json"
    if not metrics_path.is_file() or not config_path.is_file():
        raise FileNotFoundError(
            "STOP: o treino completo exige config.json e training_metrics.json "
            f"do smoke aceito em {run_dir}."
        )
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    smoke_inference = metrics.get("smoke_inference", {})
    expected_metrics = {
        "status": "passed",
        "gate": 6,
        "train_rows": DPO_V_SMOKE_ROWS,
        "adapter_reload": "ok",
    }
    if any(metrics.get(key) != value for key, value in expected_metrics.items()):
        raise RuntimeError("STOP: os recibos do smoke DPO-V não satisfazem o Gate 6.")
    if smoke_inference.get("valid") is not True or smoke_inference.get("valid_schema") is not True:
        raise RuntimeError("STOP: a inferência do adapter smoke não foi validada.")
    expected_config = {
        "operation": "dpo-verifiable",
        "condition_id": DPO_VERIFIABLE,
        "run_id": DPO_V_SMOKE_RUN_ID,
        "model": BASE_MODEL,
        "source_file": DPO_V_TRAIN_NAME,
        "source_sha256": DPO_V_TRAIN_SHA256,
        "train_rows": DPO_V_SMOKE_ROWS,
        "purpose": "smoke32",
        "release_eligible": False,
    }
    if any(config.get(key) != value for key, value in expected_config.items()):
        raise RuntimeError("STOP: config.json do smoke diverge do contrato congelado.")
    selection = config.get("selection", {})
    if selection.get("selected_pair_ids_sha256") != DPO_V_SMOKE_SELECTION_SHA256:
        raise RuntimeError("STOP: o smoke aceito não usou a seleção congelada de 32 pares.")
    if config.get("full_train_explicitly_requested") is not False:
        raise RuntimeError("STOP: o recibo informado não corresponde ao smoke DPO-V.")
    return {
        "status": "passed",
        "gate": 6,
        "run_id": DPO_V_SMOKE_RUN_ID,
        "run_dir": str(run_dir),
        "metrics_sha256": _sha256(metrics_path),
        "config_sha256": _sha256(config_path),
        "selection_sha256": DPO_V_SMOKE_SELECTION_SHA256,
    }


def prepare_dpo_v_data(
    source: Path,
    *,
    smoke: bool,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Validate the immutable DPO-V artifact and build TRL preference records."""
    frame = _validate_dpo_v_frame(source)
    if smoke:
        frame = select_dpo_v_smoke(frame)
    records = [
        {
            "prompt": _parse_dpo_v_prompt(str(row.prompt), str(row.pair_id)),
            "chosen": [{"role": "assistant", "content": str(row.chosen)}],
            "rejected": [{"role": "assistant", "content": str(row.rejected)}],
        }
        for row in frame.itertuples(index=False)
    ]
    return frame, records


def _tokenized_length(tokenizer: Any, messages: list[dict[str, str]]) -> int:
    token_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
    )
    if isinstance(token_ids, dict):
        token_ids = token_ids["input_ids"]
    if hasattr(token_ids, "shape") and len(token_ids.shape) > 1:
        return int(token_ids.shape[-1])
    return len(token_ids)


def profile_dpo_token_lengths(
    records: list[dict[str, Any]],
    tokenizer: Any,
    *,
    max_length: int = STRUCTURED_MAX_LENGTH,
) -> dict[str, Any]:
    """Profile complete prompt+chosen/rejected sequences without exposing text."""
    pair_lengths: list[int] = []
    sequence_lengths: list[int] = []
    over_limit_pairs = 0
    for record in records:
        chosen_length = _tokenized_length(tokenizer, record["prompt"] + record["chosen"])
        rejected_length = _tokenized_length(tokenizer, record["prompt"] + record["rejected"])
        lengths = (chosen_length, rejected_length)
        sequence_lengths.extend(lengths)
        pair_lengths.append(max(lengths))
        over_limit_pairs += int(max(lengths) > max_length)
    series = pd.Series(sequence_lengths, dtype="int64")
    return {
        "pairs": len(records),
        "sequences": len(sequence_lengths),
        "max_length": max_length,
        "tokens_p50": int(series.quantile(0.50)),
        "tokens_p95": int(series.quantile(0.95)),
        "tokens_p99": int(series.quantile(0.99)),
        "tokens_max": int(series.max()),
        "over_limit_sequences": int(series.gt(max_length).sum()),
        "over_limit_pairs": over_limit_pairs,
        "selected_pair_max_sha256": hashlib.sha256(
            "\n".join(map(str, pair_lengths)).encode()
        ).hexdigest(),
    }


def start_sft_run(
    *,
    output_root: Path,
    run_id: str,
    limit: int | None,
    condition_id: str,
    operation: str,
    source: Path,
    train: pd.DataFrame,
    output_mode: str,
) -> tuple[Path, logging.Logger, dict[str, Any]]:
    """Create an immutable run directory and persist the resolved contract."""
    run_dir = _new_run_dir(output_root, condition_id, run_id)
    logger = _configure_logging(run_dir, operation)
    config = _training_config(operation, condition_id, source, len(train), run_id)
    config.update(
        {
            "learning_rate": 2e-4,
            "dataset_format": "conversational_prompt_completion",
            "completion_only_loss": True,
            "output_mode": output_mode,
            "selection": {
                "strategy": "stratified_seed42" if limit else "full_train",
                "limit": limit,
                "selected_ids_sha256": hashlib.sha256(
                    "\n".join(train["id"].astype(str)).encode("utf-8")
                ).hexdigest(),
                "label_counts": {
                    str(label): int(count)
                    for label, count in train["gold_label"].value_counts().sort_index().items()
                },
            },
        }
    )
    _write_json(run_dir / "config.json", config)
    return run_dir, logger, config


def load_sft_training_components(
    records: list[dict[str, Any]],
) -> tuple[dict[str, Any], Any, Any, Any, Any]:
    """Load the dataset, tokenizer and official base model in NF4 4-bit."""
    imports = _training_imports()
    torch = imports["torch"]
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    dataset = imports["Dataset"].from_list(records)
    tokenizer, model = _load_tokenizer_and_base(imports)
    model.config.use_cache = False
    return imports, torch, dataset, tokenizer, model


def attach_lora_for_sft(model: Any, imports: dict[str, Any]) -> Any:
    """Prepare the quantized base for training and attach the fixed LoRA."""
    model = imports["prepare_model_for_kbit_training"](
        model,
        use_gradient_checkpointing=True,
    )
    return imports["get_peft_model"](
        model,
        imports["LoraConfig"](
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules="all-linear",
        ),
    )


def _max_length_for_condition(condition_id: str) -> int:
    """Resolve the frozen sequence ceiling for direct or structured training."""
    direct_conditions = {SFT_BINARY, DPO_LABEL_FLIP}
    structured_conditions = {
        SFT_STRUCTURED,
        DPO_VERIFIABLE,
        RLVR_STRUCTURED,
    }
    if condition_id in direct_conditions:
        return DIRECT_MAX_LENGTH
    if condition_id in structured_conditions:
        return STRUCTURED_MAX_LENGTH
    raise ValueError(f"Condição sem contrato de max_length: {condition_id!r}.")


def build_sft_trainer(
    *,
    imports: dict[str, Any],
    model: Any,
    tokenizer: Any,
    dataset: Any,
    run_dir: Path,
    max_length: int,
) -> Any:
    """Build the fixed response-only SFT trainer without starting training."""
    return imports["SFTTrainer"](
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=imports["SFTConfig"](
            output_dir=str(run_dir),
            num_train_epochs=1.0,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            learning_rate=2e-4,
            max_length=max_length,
            completion_only_loss=True,
            packing=False,
            bf16=True,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            optim="paged_adamw_8bit",
            logging_steps=10,
            save_strategy="no",
            report_to="none",
            dataloader_num_workers=0,
            seed=SEED,
        ),
    )


def validate_sft_train_result(result: Any, run_dir: Path) -> tuple[dict[str, Any], float]:
    """Require a finite train loss and preserve a failure receipt otherwise."""
    metrics = dict(result.metrics)
    train_loss = float(metrics.get("train_loss", math.nan))
    if not math.isfinite(train_loss):
        metrics.update({"status": "failed", "failure_reason": "non_finite_train_loss"})
        _write_json(run_dir / "training_metrics.json", metrics)
        raise RuntimeError(f"STOP: train_loss não finita: {train_loss!r}.")
    return metrics, train_loss


def persist_sft_adapter(
    *,
    trainer: Any,
    tokenizer: Any,
    run_dir: Path,
    metrics: dict[str, Any],
    torch: Any,
    train_rows: int,
    output_mode: str,
) -> tuple[Path, dict[str, Any]]:
    """Persist the adapter/tokenizer and enrich the pending training receipt."""
    adapter_dir = run_dir / "checkpoint_or_adapter"
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    metrics.update(
        {
            "status": "pending_adapter_smoke",
            "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
            "train_rows": train_rows,
            "output_mode": output_mode,
            "adapter_reload": "pending",
        }
    )
    _write_json(run_dir / "training_metrics.json", metrics)
    return adapter_dir, metrics


def finalize_sft_run(
    *,
    gate: int,
    condition_id: str,
    run_id: str,
    run_dir: Path,
    logger: logging.Logger,
    metrics: dict[str, Any],
    smoke_inference: dict[str, Any],
    train_loss: float,
) -> dict[str, Any]:
    """Finalize the receipt and return the compact sanitized evidence."""
    metrics["adapter_reload"] = "ok"
    metrics["smoke_inference"] = smoke_inference
    metrics["status"] = "passed"
    metrics["gate"] = gate
    _write_json(run_dir / "training_metrics.json", metrics)
    summary = {
        "gate": gate,
        "status": "passed",
        "condition_id": condition_id,
        "run_id": run_id,
        "train_rows": metrics["train_rows"],
        "train_loss": train_loss,
        "peak_vram_mib": metrics["peak_vram_mib"],
        "adapter_reload": metrics["adapter_reload"],
        "smoke_inference": smoke_inference,
        "run_dir": str(run_dir),
    }
    logger.info("SFT concluído; adapter recarregado e validado em %s.", run_dir)
    return summary


def _fit_sft(
    args: argparse.Namespace,
    *,
    condition_id: str,
    operation: str,
    source: Path,
    train: pd.DataFrame,
    records: list[dict[str, Any]],
    output_mode: str,
) -> dict[str, Any]:
    run_dir, logger, _ = start_sft_run(
        output_root=Path(args.output_root),
        run_id=args.run_id,
        limit=args.limit,
        condition_id=condition_id,
        operation=operation,
        source=source,
        train=train,
        output_mode=output_mode,
    )
    logger.info("Iniciando %s com %s linhas.", operation, len(train))
    imports, torch, dataset, tokenizer, model = load_sft_training_components(records)
    model = attach_lora_for_sft(model, imports)
    trainer = build_sft_trainer(
        imports=imports,
        model=model,
        tokenizer=tokenizer,
        dataset=dataset,
        run_dir=run_dir,
        max_length=_max_length_for_condition(condition_id),
    )
    result = trainer.train()
    metrics, train_loss = validate_sft_train_result(result, run_dir)
    adapter_dir, metrics = persist_sft_adapter(
        trainer=trainer,
        tokenizer=tokenizer,
        run_dir=run_dir,
        metrics=metrics,
        torch=torch,
        train_rows=len(train),
        output_mode=output_mode,
    )
    del trainer, model, tokenizer, dataset
    gc.collect()
    torch.cuda.empty_cache()
    try:
        smoke_inference = reload_adapter_and_smoke(adapter_dir, imports, output_mode)
    except Exception as exc:
        metrics.update(
            {
                "status": "failed",
                "adapter_reload": "failed",
                "failure_reason": f"{type(exc).__name__}: {str(exc)[:500]}",
            }
        )
        _write_json(run_dir / "training_metrics.json", metrics)
        raise
    summary = finalize_sft_run(
        gate=(3 if condition_id == SFT_BINARY else 5) if args.limit else 6,
        condition_id=condition_id,
        run_id=args.run_id,
        run_dir=run_dir,
        logger=logger,
        metrics=metrics,
        smoke_inference=smoke_inference,
        train_loss=train_loss,
    )
    print(summary)
    return summary


def train_sft(args: argparse.Namespace) -> None:
    source = Path(args.train)
    train, records = prepare_binary_sft_data(source, args.limit)
    _fit_sft(
        args,
        condition_id=SFT_BINARY,
        operation="sft-binary",
        source=source,
        train=train,
        records=records,
        output_mode="direct",
    )


def train_sft_structured(args: argparse.Namespace) -> None:
    source = Path(args.train)
    train, records = prepare_structured_sft_data(source, args.limit)
    _fit_sft(
        args,
        condition_id=SFT_STRUCTURED,
        operation="sft-structured",
        source=source,
        train=train,
        records=records,
        output_mode="structured",
    )


def dpo_v_training_recipe(*, smoke: bool) -> dict[str, Any]:
    """Expose the frozen DPO-V recipe for notebook inspection and receipts."""
    return {
        "purpose": "smoke32" if smoke else "full_train",
        "train_rows": DPO_V_SMOKE_ROWS if smoke else DPO_V_EXPECTED_ROWS,
        "model": BASE_MODEL,
        "reference_checkpoint": BASE_MODEL,
        "reference_implementation": "same_frozen_base_via_disabled_peft_adapter",
        "starts_from_sft_adapter": False,
        "dataset_format": "conversational_prompt_chosen_rejected",
        "learning_rate": DPO_V_LEARNING_RATE,
        "beta": DPO_V_BETA,
        "loss_type": DPO_V_LOSS_TYPE,
        "num_train_epochs": 1.0,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "effective_batch": 8,
        "max_length": STRUCTURED_MAX_LENGTH,
        "truncation_mode": "keep_start",
        "precompute_ref_log_probs": True,
        "disable_dropout": False,
        "seed": SEED,
        "quantization": dict(QUANTIZATION_RECEIPT),
        "lora": {
            "r": 8,
            "alpha": 16,
            "dropout": 0.05,
            "target_modules": "all-linear",
            "bias": "none",
        },
    }


def load_dpo_v_training_components(
    records: list[dict[str, Any]],
) -> tuple[dict[str, Any], Any, Any, Any, dict[str, Any]]:
    """Load the GPU stack, tokenizer, dataset and frozen token profile."""
    imports = _training_imports()
    torch = imports["torch"]
    _require_cuda(torch)
    _force_huggingface_http_transport()
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.cuda.reset_peak_memory_stats()
    tokenizer = imports["AutoTokenizer"].from_pretrained(BASE_MODEL)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    token_profile = profile_dpo_token_lengths(records, tokenizer)
    if token_profile["over_limit_pairs"]:
        raise RuntimeError(
            "STOP: há pares DPO-V acima de max_length=1280: "
            f"{token_profile['over_limit_pairs']}."
        )
    dataset = imports["Dataset"].from_list(records)
    return imports, torch, dataset, tokenizer, token_profile


def start_dpo_v_run(
    *,
    output_root: Path,
    run_id: str,
    source: Path,
    train: pd.DataFrame,
    smoke: bool,
    token_profile: dict[str, Any],
) -> tuple[Path, logging.Logger, dict[str, Any]]:
    """Create the immutable DPO-V run and persist the complete resolved contract."""
    run_dir = _new_run_dir(output_root, DPO_VERIFIABLE, run_id)
    logger = _configure_logging(run_dir, "dpo-verifiable")
    config = _training_config("dpo-verifiable", DPO_VERIFIABLE, source, len(train), run_id)
    config.update(dpo_v_training_recipe(smoke=smoke))
    config.update(
        {
            "release_eligible": not smoke,
            "full_train_explicitly_requested": not smoke,
            "selection": {
                "strategy": "operator_and_label_coverage_seed42" if smoke else "full_train",
                **summarize_dpo_v_selection(train),
            },
            "token_profile": token_profile,
        }
    )
    _write_json(run_dir / "config.json", config)
    return run_dir, logger, config


def build_dpo_v_trainer(
    *,
    imports: dict[str, Any],
    tokenizer: Any,
    dataset: Any,
    run_dir: Path,
    smoke: bool,
) -> Any:
    """Build the official PEFT DPO trainer without loading any SFT adapter."""
    torch = imports["torch"]
    quantization = imports["BitsAndBytesConfig"](
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    peft_config = imports["LoraConfig"](
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )
    return imports["DPOTrainer"](
        model=BASE_MODEL,
        ref_model=None,
        processing_class=tokenizer,
        train_dataset=dataset,
        peft_config=peft_config,
        args=imports["DPOConfig"](
            output_dir=str(run_dir),
            model_init_kwargs={
                "quantization_config": quantization,
                "device_map": {"": 0},
                "dtype": torch.bfloat16,
                "use_cache": False,
            },
            num_train_epochs=1.0,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            learning_rate=DPO_V_LEARNING_RATE,
            beta=DPO_V_BETA,
            loss_type=[DPO_V_LOSS_TYPE],
            max_length=STRUCTURED_MAX_LENGTH,
            truncation_mode="keep_start",
            precompute_ref_log_probs=True,
            disable_dropout=False,
            bf16=True,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            optim="paged_adamw_8bit",
            logging_steps=1 if smoke else 10,
            save_strategy="no",
            report_to="none",
            dataloader_num_workers=0,
            seed=SEED,
        ),
    )


def inspect_dpo_v_trainer(trainer: Any) -> dict[str, Any]:
    """Require the frozen reference/quantization contract before training."""
    if trainer.ref_model is not None:
        raise RuntimeError("STOP: DPO-V deve usar ref_model=None com adapter PEFT desativado.")
    if not hasattr(trainer.model, "disable_adapter"):
        raise RuntimeError("STOP: a política DPO-V não expõe o adapter PEFT desativável.")
    if not bool(getattr(trainer.model, "is_loaded_in_4bit", False)):
        raise RuntimeError("STOP: a política DPO-V não confirmou carga NF4 em 4 bits.")
    trainable_params = None
    total_params = None
    if hasattr(trainer.model, "get_nb_trainable_parameters"):
        trainable_params, total_params = trainer.model.get_nb_trainable_parameters()
    return {
        "loaded_in_4bit": True,
        "reference_model_object": None,
        "reference_implementation": "same_frozen_base_via_disabled_peft_adapter",
        "adapter_can_be_disabled": True,
        "starts_from_sft_adapter": False,
        "max_length": int(trainer.args.max_length),
        "beta": float(trainer.args.beta),
        "loss_type": list(trainer.args.loss_type),
        "trainable_params": int(trainable_params) if trainable_params is not None else None,
        "total_params": int(total_params) if total_params is not None else None,
        "trainable_fraction": (
            round(trainable_params / total_params, 8)
            if trainable_params is not None and total_params
            else None
        ),
    }


def validate_dpo_v_train_result(
    result: Any,
    run_dir: Path,
    *,
    smoke: bool = True,
) -> tuple[dict[str, Any], float]:
    """Require finite DPO loss while preserving a failure receipt."""
    metrics = dict(result.metrics)
    train_loss = float(metrics.get("train_loss", math.nan))
    if not math.isfinite(train_loss):
        metrics.update(
            {
                "status": "failed",
                "gate": 6 if smoke else 7,
                "failure_reason": "non_finite_train_loss",
            }
        )
        _write_json(run_dir / "training_metrics.json", metrics)
        raise RuntimeError(f"STOP: train_loss DPO-V não finita: {train_loss!r}.")
    return metrics, train_loss


def persist_dpo_v_adapter(
    *,
    trainer: Any,
    tokenizer: Any,
    run_dir: Path,
    metrics: dict[str, Any],
    torch: Any,
    train_rows: int,
    train_loss: float,
    token_profile: dict[str, Any],
    trainer_contract: dict[str, Any],
    smoke: bool,
) -> tuple[Path, dict[str, Any]]:
    """Persist the DPO-V adapter and its pending validation receipt."""
    adapter_dir = run_dir / "checkpoint_or_adapter"
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    metrics.update(
        {
            "status": "pending_adapter_smoke",
            "gate": 6 if smoke else 7,
            "train_rows": train_rows,
            "train_loss": train_loss,
            "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
            "output_mode": "structured",
            "preference_strategy": "dpo_v_single_verifier_corruption_v1",
            "reference_checkpoint": BASE_MODEL,
            "reference_implementation": "same_frozen_base_via_disabled_peft_adapter",
            "reference_model_object": None,
            "starts_from_sft_adapter": False,
            "adapter_reload": "pending",
            "token_profile": token_profile,
            "trainer_contract": trainer_contract,
        }
    )
    _write_json(run_dir / "training_metrics.json", metrics)
    return adapter_dir, metrics


def finalize_dpo_v_run(
    *,
    run_id: str,
    run_dir: Path,
    logger: logging.Logger,
    metrics: dict[str, Any],
    smoke_inference: dict[str, Any],
) -> dict[str, Any]:
    """Close the DPO-V receipt after adapter reload and synthetic inference."""
    metrics.update(
        {
            "status": "passed",
            "adapter_reload": "ok",
            "smoke_inference": smoke_inference,
        }
    )
    _write_json(run_dir / "training_metrics.json", metrics)
    summary = {
        "gate": metrics["gate"],
        "status": metrics["status"],
        "condition_id": DPO_VERIFIABLE,
        "run_id": run_id,
        "train_rows": metrics["train_rows"],
        "train_loss": metrics["train_loss"],
        "peak_vram_mib": metrics["peak_vram_mib"],
        "adapter_reload": metrics["adapter_reload"],
        "smoke_inference": smoke_inference,
        "run_dir": str(run_dir),
    }
    logger.info("DPO-V concluído; adapter recarregado e validado em %s.", run_dir)
    return summary


def train_dpo_verifiable(args: argparse.Namespace) -> dict[str, Any]:
    """Run the fixed 32-pair smoke, or full DPO-V only behind --full-train."""
    smoke = not bool(args.full_train)
    run_id = args.run_id or (DPO_V_SMOKE_RUN_ID if smoke else DPO_V_FULL_RUN_ID)
    source = Path(args.train)
    if not smoke:
        validate_dpo_v_smoke_gate(Path(args.output_root))
    train, records = prepare_dpo_v_data(source, smoke=smoke)
    imports, torch, dataset, tokenizer, token_profile = load_dpo_v_training_components(
        records
    )
    run_dir, logger, _ = start_dpo_v_run(
        output_root=Path(args.output_root),
        run_id=run_id,
        source=source,
        train=train,
        smoke=smoke,
        token_profile=token_profile,
    )
    trainer = None
    metrics: dict[str, Any] = {}
    try:
        logger.info("Iniciando DPO-V %s com %s pares.", "smoke" if smoke else "full", len(train))
        trainer = build_dpo_v_trainer(
            imports=imports,
            tokenizer=tokenizer,
            dataset=dataset,
            run_dir=run_dir,
            smoke=smoke,
        )
        trainer_contract = inspect_dpo_v_trainer(trainer)
        result = trainer.train()
        metrics, train_loss = validate_dpo_v_train_result(
            result,
            run_dir,
            smoke=smoke,
        )
        adapter_dir, metrics = persist_dpo_v_adapter(
            trainer=trainer,
            tokenizer=tokenizer,
            run_dir=run_dir,
            metrics=metrics,
            torch=torch,
            train_rows=len(train),
            train_loss=train_loss,
            token_profile=token_profile,
            trainer_contract=trainer_contract,
            smoke=smoke,
        )
    except Exception as exc:
        metrics.update(
            {
                "status": "failed",
                "gate": 6 if smoke else 7,
                "failure_reason": f"{type(exc).__name__}: {str(exc)[:500]}",
                "train_rows": len(train),
                "token_profile": token_profile,
            }
        )
        _write_json(run_dir / "training_metrics.json", metrics)
        trainer = None
        dataset = None
        tokenizer = None
        gc.collect()
        torch.cuda.empty_cache()
        raise

    trainer = None
    dataset = None
    tokenizer = None
    gc.collect()
    torch.cuda.empty_cache()
    try:
        smoke_inference = reload_adapter_and_smoke(adapter_dir, imports, "structured")
    except Exception as exc:
        metrics.update(
            {
                "status": "failed",
                "adapter_reload": "failed",
                "failure_reason": f"{type(exc).__name__}: {str(exc)[:500]}",
            }
        )
        _write_json(run_dir / "training_metrics.json", metrics)
        raise

    summary = finalize_dpo_v_run(
        run_id=run_id,
        run_dir=run_dir,
        logger=logger,
        metrics=metrics,
        smoke_inference=smoke_inference,
    )
    print(summary)
    return summary


def train_dpo_label_flip(args: argparse.Namespace) -> None:
    source = Path(args.train)
    train = _read_split(source, "train_binary_v1.csv", args.limit)
    sft_adapter = Path(args.sft_adapter)
    if not (sft_adapter / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Adapter SFT inválido: {sft_adapter}")
    run_dir = _new_run_dir(Path(args.output_root), DPO_LABEL_FLIP, args.run_id)
    logger = _configure_logging(run_dir, "dpo-label-flip")
    config = _training_config(
        "dpo-label-flip", DPO_LABEL_FLIP, source, len(train), args.run_id
    )
    config.update(
        {
            "learning_rate": 1e-5,
            "beta": 0.1,
            "initial_adapter": str(sft_adapter),
            "reference_model": "frozen_copy_of_initial_sft_adapter",
            "precompute_ref_log_probs": True,
            "release_eligible": False,
        }
    )
    _write_json(run_dir / "config.json", config)
    _write_json(
        run_dir / "preference_manifest.json",
        {
            "strategy": "binary_label_flip_ablation",
            "scientific_dpo": False,
            "release_eligible": False,
            "source_file": source.name,
            "source_sha256": _sha256(source),
            "row_count": len(train),
            "chosen": "gold binary label",
            "rejected": "inverted binary label",
        },
    )
    records = []
    for row in train.itertuples(index=False):
        rejected = "offensive" if row.gold_label == "non_offensive" else "non_offensive"
        records.append(
            {
                "prompt": _prompt(row.comentario),
                "chosen": [{"role": "assistant", "content": row.gold_label}],
                "rejected": [{"role": "assistant", "content": rejected}],
            }
        )

    imports = _training_imports()
    torch = imports["torch"]
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    dataset = imports["Dataset"].from_list(records)
    tokenizer, base = _load_tokenizer_and_base(imports)
    base.config.use_cache = False
    base = imports["prepare_model_for_kbit_training"](base, use_gradient_checkpointing=True)
    policy = imports["PeftModel"].from_pretrained(base, sft_adapter, is_trainable=True)
    logger.info("Iniciando ablação DPO label-flip com %s pares.", len(train))
    trainer = imports["DPOTrainer"](
        model=policy,
        ref_model=None,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=imports["DPOConfig"](
            output_dir=str(run_dir),
            num_train_epochs=1.0,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            learning_rate=1e-5,
            beta=0.1,
            max_length=DIRECT_MAX_LENGTH,
            precompute_ref_log_probs=True,
            bf16=True,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            optim="paged_adamw_8bit",
            logging_steps=10,
            save_strategy="no",
            report_to="none",
            dataloader_num_workers=0,
            seed=SEED,
        ),
    )
    result = trainer.train()
    adapter_dir = run_dir / "checkpoint_or_adapter"
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    metrics = dict(result.metrics)
    metrics.update(
        {
            "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
            "train_rows": len(train),
            "preference_strategy": "binary_label_flip_ablation",
            "adapter_reload": "pending",
        }
    )
    del trainer, policy, base, tokenizer, dataset
    gc.collect()
    torch.cuda.empty_cache()
    _reload_adapter(adapter_dir, imports)
    metrics["adapter_reload"] = "ok"
    _write_json(run_dir / "training_metrics.json", metrics)
    logger.info("Ablação DPO concluída; adapter recarregado em %s.", adapter_dir)


def _validate_prediction_args(args: argparse.Namespace) -> None:
    expected_mode = {
        BASE_DIRECT: "direct",
        BASE_STRUCTURED: "structured",
        SFT_BINARY: "direct",
        SFT_STRUCTURED: "structured",
        DPO_VERIFIABLE: "structured",
        RLVR_STRUCTURED: "structured",
    }[args.condition_id]
    if args.mode != expected_mode:
        raise ValueError(f"{args.condition_id} exige --mode {expected_mode}; recebido {args.mode}.")
    adapter_required = args.condition_id not in {BASE_DIRECT, BASE_STRUCTURED}
    if adapter_required and not args.adapter:
        raise ValueError(f"{args.condition_id} exige --adapter.")
    if not adapter_required and args.adapter:
        raise ValueError(f"{args.condition_id} é baseline e não aceita --adapter.")


def _validate_frozen_test_protocol(
    protocol_path: Path,
    test_path: Path,
    condition_id: str,
    run_id: str,
    mode: str,
) -> dict[str, Any]:
    if not protocol_path.is_file():
        raise FileNotFoundError(f"Protocolo congelado não encontrado: {protocol_path}")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("protocol_version") != "final-test-v1":
        raise ValueError("STOP: protocol_version precisa ser final-test-v1.")
    if protocol.get("status") != "frozen" or protocol.get("test_authorized") is not True:
        raise ValueError("STOP: o teste exige protocolo frozen e test_authorized=true.")

    dataset = protocol.get("dataset", {})
    expected_dataset = {
        "file": test_path.name,
        "sha256": _sha256(test_path),
        "rows": 811,
        "split": "test",
    }
    if dataset != expected_dataset:
        raise ValueError(
            "STOP: o test não corresponde ao arquivo, hash, contagem e split congelados."
        )

    condition = protocol.get("conditions", {}).get(condition_id)
    if not isinstance(condition, dict):
        raise ValueError(f"STOP: {condition_id} não consta do protocolo congelado.")
    expected_condition = {"run_id": run_id, "output_mode": mode}
    if any(condition.get(key) != value for key, value in expected_condition.items()):
        raise ValueError(f"STOP: contrato congelado de {condition_id} diverge do comando.")
    return protocol


def _generation_messages(text: str, mode: str) -> list[dict[str, str]]:
    if mode == "direct":
        return _prompt(text)
    return structured_generation_messages(text)


def format_structured_prompt(text: str) -> list[dict[str, str]]:
    """Expose the exact structured-generation prompt for SFT/DPO data builders."""

    return _generation_messages(text, "structured")


def _predict_one(
    text: str,
    mode: str,
    tokenizer: Any,
    model: Any,
    torch: Any,
) -> tuple[str, str, str, bool | None, dict[str, bool], str, float]:
    started = time.perf_counter()
    raw = ""
    try:
        inputs = tokenizer.apply_chat_template(
            _generation_messages(text, mode),
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        prompt_length = inputs["input_ids"].shape[-1]
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=8 if mode == "direct" else 512,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        raw = tokenizer.decode(generated[0][prompt_length:], skip_special_tokens=True).strip()
        if mode == "direct":
            valid_label = raw in VALID_LABELS
            return (
                raw,
                raw if valid_label else "",
                "",
                None,
                {"valid_label": valid_label},
                "" if valid_label else "invalid_label",
                (time.perf_counter() - started) * 1000,
            )
        verification = verify_output(text, raw)
        fields = (
            json.dumps(verification.analysis.model_dump(mode="json"), ensure_ascii=False)
            if verification.analysis is not None
            else ""
        )
        decision = verification.analysis.decision.value if verification.analysis else ""
        return (
            raw,
            decision,
            fields,
            verification.valid_schema,
            verification.checks_dict(),
            "" if verification.valid_schema else "invalid_schema",
            (time.perf_counter() - started) * 1000,
        )
    except Exception as exc:  # uma falha deve permanecer como linha no denominador
        return (
            raw,
            "",
            "",
            False if mode == "structured" else None,
            {"valid_label": False} if mode == "direct" else {},
            f"generation_error:{type(exc).__name__}",
            (time.perf_counter() - started) * 1000,
        )


def predict(args: argparse.Namespace) -> None:
    _validate_prediction_args(args)
    source = Path(args.test)
    protocol_path = Path(args.protocol)
    _validate_frozen_test_protocol(
        protocol_path,
        source,
        args.condition_id,
        args.run_id,
        args.mode,
    )
    test = _read_split(source, "test_binary_v1.csv")
    if len(test) != 811:
        raise ValueError(f"STOP: a avaliação final exige os 811 IDs; recebido {len(test)}.")
    output_root = Path(args.output_root)
    run_dir = _run_dir(output_root, args.condition_id, args.run_id)
    if args.condition_id in {BASE_DIRECT, BASE_STRUCTURED}:
        if not run_dir.exists():
            run_dir = _new_run_dir(output_root, args.condition_id, args.run_id)
            (run_dir / "checkpoint_or_adapter").mkdir(mode=0o700)
            _write_json(
                run_dir / "training_metrics.json",
                {"status": "not_applicable", "reason": "base checkpoint"},
            )
        elif not (run_dir / "training_metrics.json").is_file():
            raise FileExistsError(
                f"STOP: {run_dir} existe, mas não contém recibo de baseline retomável."
            )
    elif not run_dir.is_dir():
        raise FileNotFoundError(f"Run treinado não encontrado: {run_dir}")
    predictions_path = run_dir / "predictions_test.csv"
    if predictions_path.exists():
        raise FileExistsError(f"STOP: {predictions_path} já existe; não será sobrescrito.")
    logger = _configure_logging(run_dir, f"predict-{args.mode}")

    imports = _training_imports()
    torch = imports["torch"]
    tokenizer, model = _load_tokenizer_and_base(imports)
    adapter = Path(args.adapter) if args.adapter else None
    if adapter is not None:
        if not (adapter / "adapter_config.json").is_file():
            raise FileNotFoundError(f"Adapter inválido: {adapter}")
        model = imports["PeftModel"].from_pretrained(model, adapter, is_trainable=False)
    model.eval()
    logger.info("Inferência final %s em %s linhas de test.", args.mode, len(test))

    rows = []
    for row in tqdm(test.itertuples(index=False), total=len(test)):
        raw, decision, fields, valid_schema, flags, error, latency_ms = _predict_one(
            row.comentario, args.mode, tokenizer, model, torch
        )
        rows.append(
            {
                "example_id": row.id,
                "split": "test",
                "gold_label": row.gold_label,
                "condition_id": args.condition_id,
                "run_id": args.run_id,
                "seed": SEED,
                "model": BASE_MODEL,
                "base_checkpoint": BASE_MODEL,
                "trained_checkpoint": str(adapter) if adapter else "",
                "output_mode": args.mode,
                "raw_response": raw,
                "parsed_decision": decision,
                "structured_fields": fields,
                "valid_schema": valid_schema,
                "verification_flags": json.dumps(flags, ensure_ascii=False, sort_keys=True),
                "latency_ms": round(latency_ms, 3),
                "error_type": error,
            }
        )
    pd.DataFrame(rows, columns=PREDICTION_FIELDS).to_csv(predictions_path, index=False)

    inference_receipt = {
        "condition_id": args.condition_id,
        "run_id": args.run_id,
        "seed": SEED,
        "model": BASE_MODEL,
        "environment": _environment_receipt(torch),
        "release_eligible": True,
        "source_file": source.name,
        "source_sha256": _sha256(source),
        "rows": len(test),
        "mode": args.mode,
        "deterministic": True,
        "max_new_tokens": 8 if args.mode == "direct" else 512,
        "quantization": dict(QUANTIZATION_RECEIPT),
        "evaluation_precision": "4bit_nf4",
        "protocol_file": protocol_path.name,
        "protocol_sha256": _sha256(protocol_path),
    }
    _write_json(run_dir / "inference_config.json", inference_receipt)
    logger.info("Predições salvas em %s.", predictions_path)
    _release_cuda(torch, model, tokenizer)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common_train(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument("--train", required=True)
        subparser.add_argument("--output-root", default=str(OUTPUT_ROOT))
        subparser.add_argument("--run-id", default=RUN_ID)
        subparser.add_argument("--limit", type=int)

    preflight = subparsers.add_parser(
        "preflight-7b", help="Carregar e liberar o Qwen 7B em NF4, sem dados ou geração."
    )
    preflight.add_argument("--output-root", default=str(OUTPUT_ROOT))
    preflight.add_argument("--run-id", default=RUN_ID)
    preflight.set_defaults(handler=preflight_7b)

    sft = subparsers.add_parser("sft-binary", help="Treinar o adapter SFT binário.")
    add_common_train(sft)
    sft.set_defaults(handler=train_sft)

    sft_structured = subparsers.add_parser(
        "sft-structured", help="Treinar o adapter SFT estruturado."
    )
    add_common_train(sft_structured)
    sft_structured.set_defaults(handler=train_sft_structured)

    dpo = subparsers.add_parser(
        "dpo-label-flip", help="Executar a ablação DPO com label invertido."
    )
    add_common_train(dpo)
    dpo.add_argument("--sft-adapter", required=True)
    dpo.set_defaults(handler=train_dpo_label_flip)

    dpo_v = subparsers.add_parser(
        "dpo-verifiable",
        help="Executar o smoke DPO-V de 32 pares; treino completo exige --full-train.",
    )
    dpo_v.add_argument("--train", required=True)
    dpo_v.add_argument("--output-root", default=str(OUTPUT_ROOT))
    dpo_v.add_argument("--run-id")
    dpo_v.add_argument(
        "--full-train",
        action="store_true",
        help=(
            "Usar os 5.323 pares no Gate 7; exige recibos aceitos do smoke "
            "fixo do Gate 6."
        ),
    )
    dpo_v.set_defaults(handler=train_dpo_verifiable)

    inference = subparsers.add_parser(
        "predict-test",
        help="Executar a comparação final no test completo após congelar o protocolo.",
    )
    inference.add_argument("--test", required=True)
    inference.add_argument("--protocol", required=True)
    inference.add_argument("--condition-id", required=True, choices=CONDITIONS)
    inference.add_argument("--mode", required=True, choices=("direct", "structured"))
    inference.add_argument("--adapter")
    inference.add_argument("--output-root", default=str(OUTPUT_ROOT))
    inference.add_argument("--run-id", default=RUN_ID)
    inference.set_defaults(handler=predict)
    return parser


def main() -> None:
    os.umask(0o077)
    args = build_parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
