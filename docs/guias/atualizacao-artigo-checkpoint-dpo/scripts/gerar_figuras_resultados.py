#!/usr/bin/env python3
"""Gera as figuras dos Resultados a partir das rodadas aceitas SFT e DPO-V."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def find_repository_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "PLANO_TECNICO_NOTEBOOKS.md").is_file():
            return parent
    raise RuntimeError("Raiz do repositorio nao encontrada.")


ROOT = find_repository_root()
GUIDE = ROOT / "docs" / "guias" / "atualizacao-artigo-checkpoint-dpo"
FIGURE_OUT = GUIDE / "figures" / "resultados"
SFT_REPORT = ROOT / "outputs" / "notebook_06" / "rounds" / "sft-v1" / "report_v1"
SFT_ROUND = SFT_REPORT.parent
DPO_ROUND = ROOT / "outputs" / "notebook_06" / "rounds" / "dpo-v1"
DPO_REPORT = DPO_ROUND / "report_v1"

TRAINING_HISTORY = SFT_REPORT / "sft_training_history.csv"
TRAINING_SUMMARY = SFT_REPORT / "sft_training_convergence_summary.csv"
SFT_BOOTSTRAP_SUMMARY = SFT_REPORT / "paired_bootstrap_summary.csv"
DPO_PAIRED_DELTAS = DPO_ROUND / "paired_deltas.csv"
SFT_METRICS = SFT_ROUND / "metrics_by_condition.json"
DPO_METRICS = DPO_ROUND / "metrics_by_condition.json"
STRUCTURED_COMPARISON = DPO_REPORT / "structured_method_comparison.csv"
DPO_TRADEOFF_DELTAS = DPO_REPORT / "dpo_tradeoff_deltas.csv"

PREDICTIONS = {
    "OPEN_BASE_DIRECT": ROOT
    / "outputs/notebook_05/runs/OPEN_BASE_DIRECT/"
    "qwen25_7b_seed42_sft_eval_v1/predictions_test.csv",
    "OPEN_SFT_BINARY": ROOT
    / "outputs/notebook_05/runs/OPEN_SFT_BINARY/"
    "qwen25_7b_seed42_v1/predictions_test.csv",
    "OPEN_BASE_STRUCTURED": ROOT
    / "outputs/notebook_05/runs/OPEN_BASE_STRUCTURED/"
    "qwen25_7b_seed42_sft_eval_v1/predictions_test.csv",
    "OPEN_SFT_STRUCTURED": ROOT
    / "outputs/notebook_05/runs/OPEN_SFT_STRUCTURED/"
    "qwen25_7b_seed42_b2b_v1/predictions_test.csv",
    "DPO_V_STRUCTURED": ROOT
    / "outputs/notebook_05/runs/DPO_V_STRUCTURED/"
    "qwen25_7b_seed42_dpo_v_v1/predictions_test.csv",
}

PAIR_SPECS = (
    {
        "baseline": "OPEN_BASE_DIRECT",
        "candidate": "OPEN_SFT_BINARY",
        "label": "B2a - B0 (saída direta)",
        "seed": 42,
        "bootstrap_method": "multinomial",
    },
    {
        "baseline": "OPEN_BASE_STRUCTURED",
        "candidate": "OPEN_SFT_STRUCTURED",
        "label": "B2b - B1 (saída estruturada)",
        "seed": 142,
        "bootstrap_method": "multinomial",
    },
    {
        "baseline": "OPEN_BASE_STRUCTURED",
        "candidate": "DPO_V_STRUCTURED",
        "label": "DPO-V - B1 (preferências)",
        "seed": 42,
        "bootstrap_method": "choice",
    },
)

CONDITION_LABELS = {
    "OPEN_SFT_BINARY": "B2a - SFT binário",
    "OPEN_SFT_STRUCTURED": "B2b - SFT estruturado",
    "OPEN_BASE_DIRECT": "B0 - modelo-base, saída direta",
    "OPEN_BASE_STRUCTURED": "B1 - modelo-base, saída estruturada",
    "DPO_V_STRUCTURED": "DPO-V - preferências verificáveis",
}

LABELS = ("non_offensive", "offensive")
BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_BATCH_SIZE = 1_000


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_figure(figure: Any, stem: str) -> list[Path]:
    paths = [FIGURE_OUT / f"{stem}.pdf", FIGURE_OUT / f"{stem}.png"]
    figure.savefig(paths[0], bbox_inches="tight")
    figure.savefig(paths[1], dpi=300, bbox_inches="tight")
    plt.close(figure)
    return paths


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "figure.titlesize": 13,
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def plot_training_trajectory() -> tuple[list[Path], list[dict[str, Any]]]:
    history = read_csv(TRAINING_HISTORY)
    summary = {row["condition_id"]: row for row in read_csv(TRAINING_SUMMARY)}
    conditions = ("OPEN_SFT_BINARY", "OPEN_SFT_STRUCTURED")
    colors = ("#0072B2", "#D55E00")
    figure, axes = plt.subplots(1, 2, figsize=(11.8, 4.1), sharex=True)
    receipts = []

    for axis, condition, color in zip(axes, conditions, colors, strict=True):
        rows = sorted(
            (row for row in history if row["condition_id"] == condition),
            key=lambda row: int(row["step"]),
        )
        steps = np.array([int(row["step"]) for row in rows])
        losses = np.array([float(row["loss"]) for row in rows])
        rolling = np.array([float(row["rolling_loss"]) for row in rows])
        expected_steps = int(rows[0]["expected_steps"])
        reduction = float(summary[condition]["relative_loss_reduction"])

        axis.plot(
            steps,
            losses,
            marker="o",
            markersize=3,
            linewidth=0.9,
            alpha=0.27,
            color=color,
            label="perda registrada",
        )
        axis.plot(
            steps,
            rolling,
            linewidth=2.2,
            color=color,
            label="média móvel (5 registros)",
        )
        axis.axhline(rolling[-1], color="0.35", linestyle=":", linewidth=1)
        axis.text(
            0.97,
            0.72,
            f"redução entre janelas: {reduction:.1%}",
            transform=axis.transAxes,
            ha="right",
            va="top",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.82},
        )
        axis.set(
            title=CONDITION_LABELS[condition],
            xlabel="Passo do otimizador",
            ylabel="Perda de treinamento",
            xlim=(0, expected_steps),
        )
        axis.grid(alpha=0.2)
        axis.legend(frameon=False, loc="upper right")
        receipts.append(
            {
                "condition_id": condition,
                "logged_points": len(rows),
                "first_step": int(steps[0]),
                "last_step": int(steps[-1]),
                "expected_steps": expected_steps,
                "relative_loss_reduction": reduction,
            }
        )

    figure.suptitle("Trajetória da perda durante o SFT (uma época)", fontweight="bold")
    figure.tight_layout()
    return save_figure(figure, "trajetoria_perda_sft"), receipts


def aligned_prediction_arrays(
    baseline_path: Path,
    candidate_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    baseline = {row["example_id"]: row for row in read_csv(baseline_path)}
    candidate = {row["example_id"]: row for row in read_csv(candidate_path)}
    if set(baseline) != set(candidate):
        raise ValueError("Bootstrap pareado exige exatamente os mesmos IDs.")
    ids = sorted(baseline)
    gold = np.array([baseline[example_id]["gold_label"] for example_id in ids])
    candidate_gold = np.array([candidate[example_id]["gold_label"] for example_id in ids])
    if not np.array_equal(gold, candidate_gold):
        raise ValueError("Rotulos gold divergem entre as condicoes pareadas.")
    baseline_pred = np.array([baseline[example_id]["parsed_decision"] for example_id in ids])
    candidate_pred = np.array([candidate[example_id]["parsed_decision"] for example_id in ids])
    return gold, baseline_pred, candidate_pred


def f1_components(gold: np.ndarray, prediction: np.ndarray) -> np.ndarray:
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


def macro_f1_from_counts(counts: np.ndarray) -> np.ndarray:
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


def paired_bootstrap(
    gold: np.ndarray,
    baseline_pred: np.ndarray,
    candidate_pred: np.ndarray,
    *,
    seed: int,
) -> tuple[np.ndarray, float]:
    baseline_components = f1_components(gold, baseline_pred)
    candidate_components = f1_components(gold, candidate_pred)
    observed = float(
        macro_f1_from_counts(candidate_components.sum(axis=0, keepdims=True))[0]
        - macro_f1_from_counts(baseline_components.sum(axis=0, keepdims=True))[0]
    )
    units = len(gold)
    probabilities = np.full(units, 1 / units)
    rng = np.random.default_rng(seed)
    deltas = np.empty(BOOTSTRAP_SAMPLES, dtype=float)
    for start in range(0, BOOTSTRAP_SAMPLES, BOOTSTRAP_BATCH_SIZE):
        stop = min(start + BOOTSTRAP_BATCH_SIZE, BOOTSTRAP_SAMPLES)
        weights = rng.multinomial(units, probabilities, size=stop - start)
        baseline_counts = weights @ baseline_components
        candidate_counts = weights @ candidate_components
        deltas[start:stop] = macro_f1_from_counts(candidate_counts) - macro_f1_from_counts(
            baseline_counts
        )
    return deltas, observed


def paired_bootstrap_choice(
    gold: np.ndarray,
    baseline_pred: np.ndarray,
    candidate_pred: np.ndarray,
    *,
    seed: int,
) -> tuple[np.ndarray, float]:
    """Reproduz o bootstrap usado por paired_comparison na rodada dpo-v1."""

    baseline_components = f1_components(gold, baseline_pred)
    candidate_components = f1_components(gold, candidate_pred)
    observed = float(
        macro_f1_from_counts(candidate_components.sum(axis=0, keepdims=True))[0]
        - macro_f1_from_counts(baseline_components.sum(axis=0, keepdims=True))[0]
    )
    units = len(gold)
    positions = np.arange(units)
    rng = np.random.default_rng(seed)
    deltas = np.empty(BOOTSTRAP_SAMPLES, dtype=float)
    for index in range(BOOTSTRAP_SAMPLES):
        sampled = rng.choice(positions, size=units, replace=True)
        baseline_counts = baseline_components[sampled].sum(axis=0, keepdims=True)
        candidate_counts = candidate_components[sampled].sum(axis=0, keepdims=True)
        deltas[index] = (
            macro_f1_from_counts(candidate_counts)[0]
            - macro_f1_from_counts(baseline_counts)[0]
        )
    return deltas, observed


def plot_bootstrap_distributions() -> tuple[list[Path], list[dict[str, Any]]]:
    expected = {
        (row["pair_id"], row["sampling_unit"]): row
        for row in read_csv(SFT_BOOTSTRAP_SUMMARY)
    }
    for row in read_csv(DPO_PAIRED_DELTAS):
        expected[(row["pair_id"], "example")] = {
            "observed_delta": row["macro_f1_delta"],
            "ci95_low": row["macro_f1_delta_ci95_low"],
            "ci95_high": row["macro_f1_delta_ci95_high"],
        }
    computed = []
    receipts = []
    for spec in PAIR_SPECS:
        gold, baseline_pred, candidate_pred = aligned_prediction_arrays(
            PREDICTIONS[spec["baseline"]],
            PREDICTIONS[spec["candidate"]],
        )
        bootstrap_fn = (
            paired_bootstrap_choice
            if spec["bootstrap_method"] == "choice"
            else paired_bootstrap
        )
        deltas, observed = bootstrap_fn(
            gold, baseline_pred, candidate_pred, seed=spec["seed"]
        )
        low, high = np.quantile(deltas, [0.025, 0.975])
        pair_id = f"{spec['baseline']}__vs__{spec['candidate']}"
        expected_row = expected[(pair_id, "example")]
        expected_values = np.array(
            [
                float(expected_row["observed_delta"]),
                float(expected_row["ci95_low"]),
                float(expected_row["ci95_high"]),
            ]
        )
        actual_values = np.array([observed, low, high])
        if not np.allclose(actual_values, expected_values, rtol=0, atol=1e-12):
            raise ValueError(
                f"Bootstrap reproduzido diverge do relatorio para {pair_id}: "
                f"{actual_values} != {expected_values}"
            )
        positive_rate = float(np.mean(deltas > 0))
        computed.append((spec, deltas, observed, low, high, positive_rate))
        receipts.append(
            {
                "pair_id": pair_id,
                "sampling_unit": "example",
                "bootstrap_samples": BOOTSTRAP_SAMPLES,
                "seed": spec["seed"],
                "method": spec["bootstrap_method"],
                "observed_delta": observed,
                "ci95_low": float(low),
                "ci95_high": float(high),
                "positive_rate": positive_rate,
            }
        )

    global_min = min(0.0, *(float(item[1].min()) for item in computed))
    global_max = max(float(item[1].max()) for item in computed)
    padding = (global_max - global_min) * 0.04
    figure, axes = plt.subplots(1, 3, figsize=(15.8, 4.2), sharex=True)
    colors = ("#009E73", "#0072B2", "#CC6677")
    for axis, item, color in zip(axes, computed, colors, strict=True):
        spec, deltas, observed, low, high, positive_rate = item
        axis.hist(deltas, bins=40, density=True, alpha=0.78, color=color)
        axis.axvspan(low, high, color=color, alpha=0.13, label="IC 95%")
        axis.axvline(0, color="0.2", linestyle="--", linewidth=1.2, label="diferença zero")
        axis.axvline(observed, color="#D55E00", linewidth=2, label="delta observado")
        axis.text(
            0.97,
            0.95,
            f"delta = {observed:.4f}\nIC 95% [{low:.4f}; {high:.4f}]\n"
            f"P(delta > 0) = {positive_rate:.1%}",
            transform=axis.transAxes,
            ha="right",
            va="top",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.84},
        )
        axis.set(
            title=spec["label"],
            xlabel="$\\Delta$ Macro-F1",
            ylabel="Densidade",
            xlim=(global_min - padding, global_max + padding),
        )
        axis.grid(axis="y", alpha=0.18)
        axis.legend(frameon=False, loc="upper left")

    figure.suptitle(
        "Distribuições bootstrap pareadas por exemplo (10.000 reamostragens)",
        fontweight="bold",
    )
    figure.tight_layout()
    return save_figure(figure, "bootstrap_macro_f1_final"), receipts


def load_all_metrics() -> dict[str, Any]:
    metrics = json.loads(SFT_METRICS.read_text(encoding="utf-8"))
    dpo_metrics = json.loads(DPO_METRICS.read_text(encoding="utf-8"))
    metrics["DPO_V_STRUCTURED"] = dpo_metrics["DPO_V_STRUCTURED"]
    return metrics


def plot_confusion_heatmaps() -> tuple[list[Path], list[dict[str, Any]]]:
    metrics = load_all_metrics()
    layout = (
        ("OPEN_BASE_DIRECT", "OPEN_SFT_BINARY", None),
        ("OPEN_BASE_STRUCTURED", "OPEN_SFT_STRUCTURED", "DPO_V_STRUCTURED"),
    )
    figure, axes = plt.subplots(2, 3, figsize=(14.8, 7.3), sharex=True, sharey=True)
    receipts = []
    image = None
    for row_index, row_layout in enumerate(layout):
        for column_index, condition in enumerate(row_layout):
            axis = axes[row_index, column_index]
            if condition is None:
                axis.axis("off")
                axis.text(
                    0.5,
                    0.55,
                    "Contrastes primários\n"
                    "B0 → B2a\n"
                    "B1 → B2b\n"
                    "B1 → DPO-V\n\n"
                    "B2b × DPO-V: apenas descritivo",
                    ha="center",
                    va="center",
                    transform=axis.transAxes,
                    fontsize=11,
                    linespacing=1.5,
                    bbox={
                        "boxstyle": "round,pad=0.6",
                        "facecolor": "#F5F5F5",
                        "edgecolor": "#BDBDBD",
                    },
                )
                continue
            matrix = np.array(metrics[condition]["confusion_matrix"]["values"], dtype=int)
            prediction_rows = read_csv(PREDICTIONS[condition])
            invalid_by_reference = np.array(
                [
                    sum(
                        row["gold_label"] == label
                        and row["parsed_decision"] not in LABELS
                        for row in prediction_rows
                    )
                    for label in LABELS
                ],
                dtype=int,
            )
            display_matrix = np.column_stack((matrix, invalid_by_reference))
            support_by_reference = np.array(
                [
                    sum(row["gold_label"] == label for row in prediction_rows)
                    for label in LABELS
                ],
                dtype=int,
            )
            if not np.array_equal(display_matrix.sum(axis=1), support_by_reference):
                raise RuntimeError(
                    f"Suporte inconsistente ao montar a matriz de {condition}."
                )
            normalized = display_matrix / display_matrix.sum(axis=1, keepdims=True) * 100
            image = axis.imshow(normalized, cmap="Blues", vmin=0, vmax=100)
            for row in range(2):
                for column in range(3):
                    value = normalized[row, column]
                    color = "white" if value >= 55 else "black"
                    axis.text(
                        column,
                        row,
                        f"{display_matrix[row, column]}\n({value:.1f}%)",
                        ha="center",
                        va="center",
                        color=color,
                        fontweight="bold",
                    )
            invalid = int(invalid_by_reference.sum())
            if invalid != int(metrics[condition]["invalid_or_unparsed"]):
                raise RuntimeError(
                    f"Total de saídas inválidas inconsistente em {condition}."
                )
            axis.set_title(CONDITION_LABELS[condition])
            axis.set_xticks(
                (0, 1, 2),
                ("Não ofensivo", "Ofensivo", "Saída inválida"),
            )
            axis.set_yticks((0, 1), ("Não ofensivo", "Ofensivo"))
            axis.tick_params(axis="x", labelbottom=True, labelsize=8.5)
            axis.tick_params(axis="y", labelleft=column_index == 0)
            axis.set_xlabel("Classe predita")
            axis.set_ylabel("Classe de referência" if column_index == 0 else "")
            receipts.append(
                {
                    "condition_id": condition,
                    "labels": metrics[condition]["confusion_matrix"]["labels"],
                    "values": matrix.tolist(),
                    "display_labels": [
                        *metrics[condition]["confusion_matrix"]["labels"],
                        "invalid",
                    ],
                    "display_values": display_matrix.tolist(),
                    "invalid_by_reference": {
                        label: int(value)
                        for label, value in zip(LABELS, invalid_by_reference)
                    },
                    "invalid_or_unparsed": invalid,
                }
            )

    if image is None:
        raise RuntimeError("Nenhuma matriz de confusao foi desenhada.")
    colorbar = figure.colorbar(image, ax=axes, fraction=0.025, pad=0.035)
    colorbar.set_label("Percentual dentro da classe de referência")
    figure.suptitle("Matrizes de confusão no conjunto de teste", fontweight="bold")
    figure.subplots_adjust(top=0.9, bottom=0.08, left=0.11, right=0.88, hspace=0.32, wspace=0.2)
    return save_figure(figure, "matrizes_confusao_final"), receipts


def plot_dpo_tradeoff() -> tuple[list[Path], list[dict[str, Any]]]:
    comparison_rows = read_csv(STRUCTURED_COMPARISON)
    delta_rows = read_csv(DPO_TRADEOFF_DELTAS)
    short_labels = {
        "OPEN_BASE_STRUCTURED": "B1 · base",
        "OPEN_SFT_STRUCTURED": "B2b · SFT",
        "DPO_V_STRUCTURED": "DPO-V",
    }
    metrics = (
        ("macro_f1", "Macro-F1", "#277DA1"),
        ("all_constraints_pass", "Todas as restrições", "#43AA8B"),
        ("all_fields_exact_match", "Exact match dos 6 campos", "#9B5DE5"),
    )
    figure, axes = plt.subplots(1, 2, figsize=(14.8, 5.5))
    x = np.arange(len(comparison_rows))
    width = 0.24
    for metric_index, (key, label, color) in enumerate(metrics):
        values = np.array([float(row[key]) for row in comparison_rows])
        offset = (metric_index - 1) * width
        axes[0].bar(x + offset, values, width, label=label, color=color)
    axes[0].set_xticks(
        x,
        [short_labels[row["condition_id"]] for row in comparison_rows],
    )
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Proporção")
    axes[0].set_title("Resultado por método estruturado")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(loc="lower left", frameon=False, fontsize=8.5)

    labels = [row["label"] for row in delta_rows]
    deltas = np.array([float(row["delta"]) for row in delta_rows])
    colors = ["#2A9D8F" if value >= 0 else "#E76F51" for value in deltas]
    bars = axes[1].barh(labels, deltas, color=colors)
    axes[1].axvline(0, color="0.25", linewidth=1)
    axes[1].set_title("Mudança DPO-V - B1")
    axes[1].set_xlabel("Delta absoluto")
    axes[1].grid(axis="x", alpha=0.25)
    axes[1].set_xlim(float(deltas.min()) - 0.055, float(deltas.max()) + 0.055)
    for bar, value in zip(bars, deltas, strict=True):
        axes[1].text(
            value + (0.006 if value >= 0 else -0.006),
            bar.get_y() + bar.get_height() / 2,
            f"{value:+.3f}",
            ha="left" if value >= 0 else "right",
            va="center",
            fontsize=9,
        )

    figure.suptitle(
        "DPO-V melhora a estrutura, mas desloca o erro semântico",
        fontweight="bold",
    )
    figure.tight_layout()
    receipts = [
        {
            "metric": row["metric"],
            "family": row["family"],
            "baseline": float(row["baseline"]),
            "candidate": float(row["candidate"]),
            "delta": float(row["delta"]),
        }
        for row in delta_rows
    ]
    return save_figure(figure, "tradeoff_dpo_v"), receipts


def main() -> None:
    FIGURE_OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    output_paths = []
    output_paths_part, training_receipts = plot_training_trajectory()
    output_paths.extend(output_paths_part)
    output_paths_part, bootstrap_receipts = plot_bootstrap_distributions()
    output_paths.extend(output_paths_part)
    output_paths_part, confusion_receipts = plot_confusion_heatmaps()
    output_paths.extend(output_paths_part)
    output_paths_part, dpo_tradeoff_receipts = plot_dpo_tradeoff()
    output_paths.extend(output_paths_part)

    source_paths = [
        TRAINING_HISTORY,
        TRAINING_SUMMARY,
        SFT_BOOTSTRAP_SUMMARY,
        DPO_PAIRED_DELTAS,
        SFT_METRICS,
        DPO_METRICS,
        STRUCTURED_COMPARISON,
        DPO_TRADEOFF_DELTAS,
        *PREDICTIONS.values(),
    ]
    manifest = {
        "round_ids": ["sft-v1", "dpo-v1"],
        "figure_role": "article_results_gate_5d",
        "training_trajectory_interpretation": "optimization_diagnostic_not_convergence_proof",
        "bootstrap": bootstrap_receipts,
        "training": training_receipts,
        "confusion_matrices": confusion_receipts,
        "dpo_tradeoff": dpo_tradeoff_receipts,
        "sources": {
            str(path.relative_to(ROOT)): sha256_file(path) for path in source_paths
        },
        "outputs": {
            str(path.relative_to(GUIDE)): sha256_file(path) for path in output_paths
        },
    }
    manifest_path = FIGURE_OUT / "figuras_resultados_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "state": "created",
                "figures": [str(path.relative_to(GUIDE)) for path in output_paths],
                "manifest": str(manifest_path.relative_to(GUIDE)),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
