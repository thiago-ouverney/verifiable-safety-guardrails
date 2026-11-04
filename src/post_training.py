"""Runner híbrido do Notebook 5 para SFT, ablação DPO e inferência.

O módulo é executado fora do notebook, normalmente na VM ``uff-delta``. Ele
aceita somente os artefatos ``train`` e ``calibration`` do Notebook 4 e nunca
carrega o split de teste.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm.auto import tqdm

from classify import SYSTEM_PROMPT
from schemas import OffensiveLanguageAnalysis
from verifiers import verify_output

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
RUN_ID = "qwen25_05b_seed42_v1"
SEED = 42
MAX_LENGTH = 512
MIN_FREE_VRAM_BYTES = 6 * 1024**3
OUTPUT_ROOT = Path("outputs/notebook_05")

BASE_DIRECT = "OPEN_BASE_DIRECT"
BASE_STRUCTURED = "OPEN_BASE_STRUCTURED"
SFT_BINARY = "OPEN_SFT_BINARY"
DPO_LABEL_FLIP = "OPEN_DPO_BINARY_LABEL_FLIP_ABLATION"
CONDITIONS = (BASE_DIRECT, BASE_STRUCTURED, SFT_BINARY, DPO_LABEL_FLIP)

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


def _training_config(operation: str, source: Path, rows: int, run_id: str) -> dict[str, Any]:
    return {
        "operation": operation,
        "condition_id": SFT_BINARY if operation == "sft-binary" else DPO_LABEL_FLIP,
        "run_id": run_id,
        "seed": SEED,
        "model": BASE_MODEL,
        "source_file": source.name,
        "source_sha256": _sha256(source),
        "train_rows": rows,
        "quantization": {
            "load_in_4bit": True,
            "type": "nf4",
            "double_quant": True,
            "compute_dtype": "bfloat16",
        },
        "lora": {
            "r": 8,
            "alpha": 16,
            "dropout": 0.05,
            "target_modules": "all-linear",
        },
        "max_length": MAX_LENGTH,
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


def _load_tokenizer_and_base(imports: dict[str, Any]) -> tuple[Any, Any]:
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


def _reload_adapter(adapter_dir: Path, imports: dict[str, Any]) -> None:
    tokenizer, base = _load_tokenizer_and_base(imports)
    imports["PeftModel"].from_pretrained(base, adapter_dir, is_trainable=False)
    del tokenizer, base
    gc.collect()
    imports["torch"].cuda.empty_cache()


def train_sft(args: argparse.Namespace) -> None:
    source = Path(args.train)
    train = _read_split(source, "train_binary_v1.csv", args.limit)
    run_dir = _new_run_dir(Path(args.output_root), SFT_BINARY, args.run_id)
    logger = _configure_logging(run_dir, "sft-binary")
    config = _training_config("sft-binary", source, len(train), args.run_id)
    config.update(
        {
            "learning_rate": 2e-4,
            "dataset_format": "conversational_prompt_completion",
            "completion_only_loss": True,
        }
    )
    _write_json(run_dir / "config.json", config)
    imports = _training_imports()
    torch = imports["torch"]
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    logger.info("Iniciando SFT com %s linhas.", len(train))

    records = [
        {
            "prompt": _prompt(row.comentario),
            "completion": [{"role": "assistant", "content": row.gold_label}],
        }
        for row in train.itertuples(index=False)
    ]
    dataset = imports["Dataset"].from_list(records)
    tokenizer, model = _load_tokenizer_and_base(imports)
    model.config.use_cache = False
    model = imports["prepare_model_for_kbit_training"](model, use_gradient_checkpointing=True)
    model = imports["get_peft_model"](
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
    trainer = imports["SFTTrainer"](
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=imports["SFTConfig"](
            output_dir=str(run_dir),
            num_train_epochs=1.0,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            learning_rate=2e-4,
            max_length=MAX_LENGTH,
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
    result = trainer.train()
    adapter_dir = run_dir / "checkpoint_or_adapter"
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    metrics = dict(result.metrics)
    metrics.update(
        {
            "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
            "train_rows": len(train),
            "adapter_reload": "pending",
        }
    )
    del trainer, model, tokenizer, dataset
    gc.collect()
    torch.cuda.empty_cache()
    _reload_adapter(adapter_dir, imports)
    metrics["adapter_reload"] = "ok"
    _write_json(run_dir / "training_metrics.json", metrics)
    logger.info("SFT concluído; adapter recarregado em %s.", adapter_dir)


def train_dpo_label_flip(args: argparse.Namespace) -> None:
    source = Path(args.train)
    train = _read_split(source, "train_binary_v1.csv", args.limit)
    sft_adapter = Path(args.sft_adapter)
    if not (sft_adapter / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Adapter SFT inválido: {sft_adapter}")
    run_dir = _new_run_dir(Path(args.output_root), DPO_LABEL_FLIP, args.run_id)
    logger = _configure_logging(run_dir, "dpo-label-flip")
    config = _training_config("dpo-label-flip", source, len(train), args.run_id)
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
            max_length=MAX_LENGTH,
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
        DPO_LABEL_FLIP: "direct",
    }[args.condition_id]
    if args.mode != expected_mode:
        raise ValueError(f"{args.condition_id} exige --mode {expected_mode}; recebido {args.mode}.")
    adapter_required = args.condition_id in {SFT_BINARY, DPO_LABEL_FLIP}
    if adapter_required and not args.adapter:
        raise ValueError(f"{args.condition_id} exige --adapter.")
    if not adapter_required and args.adapter:
        raise ValueError(f"{args.condition_id} é baseline e não aceita --adapter.")


def _generation_messages(text: str, mode: str) -> list[dict[str, str]]:
    if mode == "direct":
        return _prompt(text)
    schema = json.dumps(OffensiveLanguageAnalysis.model_json_schema(), ensure_ascii=False)
    return [
        {
            "role": "system",
            "content": f"{SYSTEM_PROMPT}\nSchema JSON obrigatório:\n{schema}",
        },
        {
            "role": "user",
            "content": (
                f"<texto>\n{text}\n</texto>\n\n"
                "Responda somente com o objeto JSON, sem Markdown ou explicações."
            ),
        },
    ]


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
    source = Path(args.calibration)
    calibration = _read_split(source, "calibration_binary_v1.csv", args.limit)
    output_root = Path(args.output_root)
    run_dir = _run_dir(output_root, args.condition_id, args.run_id)
    if args.condition_id in {BASE_DIRECT, BASE_STRUCTURED}:
        run_dir = _new_run_dir(output_root, args.condition_id, args.run_id)
        (run_dir / "checkpoint_or_adapter").mkdir(mode=0o700)
        _write_json(
            run_dir / "training_metrics.json",
            {"status": "not_applicable", "reason": "base checkpoint"},
        )
    elif not run_dir.is_dir():
        raise FileNotFoundError(f"Run treinado não encontrado: {run_dir}")
    predictions_path = run_dir / "predictions_calibration.csv"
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
    logger.info("Inferência %s em %s linhas.", args.mode, len(calibration))

    rows = []
    for row in tqdm(calibration.itertuples(index=False), total=len(calibration)):
        raw, decision, fields, valid_schema, flags, error, latency_ms = _predict_one(
            row.comentario, args.mode, tokenizer, model, torch
        )
        rows.append(
            {
                "example_id": row.id,
                "split": "calibration",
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

    config_path = run_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    config["inference"] = {
        "source_file": source.name,
        "source_sha256": _sha256(source),
        "rows": len(calibration),
        "mode": args.mode,
        "deterministic": True,
        "max_new_tokens": 8 if args.mode == "direct" else 512,
    }
    config.update(
        {
            "condition_id": args.condition_id,
            "run_id": args.run_id,
            "seed": SEED,
            "model": BASE_MODEL,
            "release_eligible": args.condition_id != DPO_LABEL_FLIP,
        }
    )
    _write_json(config_path, config)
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

    sft = subparsers.add_parser("sft-binary", help="Treinar o adapter SFT binário.")
    add_common_train(sft)
    sft.set_defaults(handler=train_sft)

    dpo = subparsers.add_parser(
        "dpo-label-flip", help="Executar a ablação DPO com label invertido."
    )
    add_common_train(dpo)
    dpo.add_argument("--sft-adapter", required=True)
    dpo.set_defaults(handler=train_dpo_label_flip)

    inference = subparsers.add_parser("predict", help="Inferir somente em calibration.")
    inference.add_argument("--calibration", required=True)
    inference.add_argument("--condition-id", required=True, choices=CONDITIONS)
    inference.add_argument("--mode", required=True, choices=("direct", "structured"))
    inference.add_argument("--adapter")
    inference.add_argument("--output-root", default=str(OUTPUT_ROOT))
    inference.add_argument("--run-id", default=RUN_ID)
    inference.add_argument("--limit", type=int)
    inference.set_defaults(handler=predict)
    return parser


def main() -> None:
    os.umask(0o077)
    args = build_parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
