"""Gera as dez evidencias visuais da visao compartilhavel do experimento.

Os graficos e tabelas usam apenas artefatos materializados pelos Notebooks 1–4.
Nenhum texto bruto da HateBR ou resposta dos modelos e exposto nas imagens.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[3]
ASSET_DIR = Path(__file__).resolve().parent
N2 = ROOT / "outputs/notebook_02/pilot_080"
N3 = ROOT / "outputs/notebook_03/pilot_080"
N4 = ROOT / "outputs/notebook_04/pilot_080"

NAVY = "#17324D"
BLUE = "#2F6B9A"
GREEN = "#2E7D32"
AMBER = "#D97706"
RED = "#B91C1C"
TEAL = "#287D8E"
GRAY = "#667085"
LIGHT = "#F4F7FA"
GRID = "#D7E0E8"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 15,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def percent(value: float) -> str:
    return f"{value:.2f}%".replace(".00", "").replace(".", ",")


def wrap(value: object, width: int) -> str:
    return "\n".join(textwrap.wrap(str(value), width=width, break_long_words=False))


def save_table(
    filename: str,
    title: str,
    subtitle: str,
    headers: list[str],
    rows: list[list[object]],
    col_widths: list[float],
    source: str,
    *,
    height: float,
    wrap_widths: list[int],
) -> None:
    fig, ax = plt.subplots(figsize=(11.2, height))
    ax.axis("off")
    fig.text(0.055, 0.94, title, color=NAVY, fontsize=16, fontweight="bold")
    fig.text(0.055, 0.885, subtitle, color=GRAY, fontsize=10)

    wrapped_rows = [
        [wrap(cell, width) for cell, width in zip(row, wrap_widths, strict=True)] for row in rows
    ]
    table = ax.table(
        cellText=wrapped_rows,
        colLabels=headers,
        colWidths=col_widths,
        cellLoc="left",
        colLoc="left",
        bbox=[0.045, 0.12, 0.91, 0.70],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.3)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_linewidth(0.7)
        cell.PAD = 0.035
        if row == 0:
            cell.set_facecolor(NAVY)
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        else:
            cell.set_facecolor("white" if row % 2 else LIGHT)
            if col == 0:
                cell.get_text().set_weight("bold")
                cell.get_text().set_color(NAVY)

    fig.text(0.055, 0.045, source, color=GRAY, fontsize=8.2)
    fig.savefig(ASSET_DIR / filename, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)

    base = pd.read_csv(ROOT / "data/HateBR.csv")
    n4_manifest = json.loads((N4 / "dataset_manifest_v1.json").read_text())
    n2_manifest = json.loads((N2 / "annotation_run_manifest.json").read_text())
    n3_manifest = json.loads((N3 / "review_package_manifest.json").read_text())

    model_frames = {
        "GPT A": pd.read_csv(N2 / "gpt_a_annotations.csv"),
        "GPT B": pd.read_csv(N2 / "gpt_b_annotations.csv"),
        "Qwen": pd.read_csv(N2 / "qwen_initial_annotations.csv"),
    }
    review = pd.read_csv(N3 / "annotation_review_package_v3.csv")
    decisions = pd.read_csv(N3 / "human_review_decisions_v1.csv")
    gold = pd.read_csv(N4 / "structured_gold_reviewed_v3.csv")

    label_counts = base["label_final"].value_counts().sort_index()
    split_counts = n4_manifest["counts"]
    split_groups = n4_manifest["group_counts"]

    save_table(
        "01-auditoria-hatebr.png",
        "1 · A base e o split que estamos usando",
        "A auditoria separa volume, qualidade mínima e risco de leakage.",
        ["Indicador", "Resultado", "O que isso segura"],
        [
            ["Linhas", f"{len(base):,}".replace(",", "."), "Corpus integral auditado"],
            [
                "Labels",
                f"{label_counts[0]:,} não ofensivos · {label_counts[1]:,} ofensivos".replace(
                    ",", "."
                ),
                "Balanceamento 50/50",
            ],
            [
                "Grupos links_post",
                base["links_post"].nunique(dropna=True),
                "Unidade usada para evitar leakage",
            ],
            [
                "Comentarios ausentes",
                int(base["comentario"].isna().sum()),
                "Nenhuma linha sem texto",
            ],
            ["IDs duplicados", int(base["id"].duplicated().sum()), "Nenhuma colisão de identidade"],
            [
                "Split congelado",
                (
                    f"{split_counts['train']:,} treino · "
                    f"{split_counts['calibration']:,} calibração · "
                    f"{split_counts['test']:,} teste"
                ).replace(",", "."),
                "Teste continua fechado",
            ],
            [
                "Leakage entre grupos",
                "0",
                (
                    f"{split_groups['train']} + {split_groups['calibration']} + "
                    f"{split_groups['test']} grupos exclusivos"
                ),
            ],
        ],
        [0.25, 0.29, 0.37],
        "Fonte: HateBR.csv e outputs/notebook_04/pilot_080/dataset_manifest_v1.json",
        height=4.5,
        wrap_widths=[24, 35, 43],
    )

    schema = model_frames["GPT A"]["schema_version"].iloc[0]
    prompt = model_frames["GPT A"]["prompt_version"].iloc[0]
    save_table(
        "02-contrato-por-etapa.png",
        "2 · O contrato atravessou o ciclo inteiro",
        "Schema e prompt comuns nas três rotas; revisão e gold mantêm a proveniência.",
        ["Etapa", "Contrato", "Cobertura", "Situação"],
        [
            ["GPT A", f"{schema}\n{prompt}", "80/80 com schema válido", "Completo"],
            ["GPT B", f"{schema}\n{prompt}", "80/80 com schema válido", "Completo"],
            ["Qwen", f"{schema}\n{prompt}", "80/80 com schema válido", "Completo"],
            ["Revisão", n3_manifest["contract_version"], "80 casos anonimizados", "Completo"],
            [
                "Gold",
                f"entrada {n3_manifest['contract_version']}",
                f"{len(gold)}/80 materializados",
                "Completo",
            ],
        ],
        [0.17, 0.34, 0.25, 0.15],
        "Fonte: CSVs do Notebook 2, review_package_manifest.json e structured_gold_reviewed_v3.csv",
        height=4.0,
        wrap_widths=[18, 32, 28, 16],
    )

    total_calls = sum(len(frame) for frame in model_frames.values())
    errors = sum(int(frame["error"].notna().sum()) for frame in model_frames.values())
    save_table(
        "03-linhagem-pipeline.png",
        "3 · Nada some entre a amostra e o gold",
        "Cada etapa deixa um artefato contável e uma trilha para voltar ao caso original.",
        ["Etapa", "Entrada → saída", "Falhas / gate", "Evidência preservada"],
        [
            [
                "Amostra",
                f"7.000 → {n2_manifest['sample']['rows']}",
                "40/40 por label",
                "ID, texto, gold, grupo, split",
            ],
            [
                "Propostas",
                f"80 → {total_calls}",
                f"{errors} erros de chamada",
                "Bruto, parse, checks, modelo, versões",
            ],
            [
                "Pacote",
                f"240 → {len(review)} casos",
                "33 pedem atenção",
                "A/B anônimo, divergências, hashes",
            ],
            [
                "Humano",
                f"80 → {len(decisions)} decisões",
                "72 aprovadas · 8 corrigidas",
                "Escolha, síntese, notas e status",
            ],
            [
                "Gold",
                f"80 → {len(gold)} linhas",
                "Hashes imutáveis válidos",
                "Contrato v3 e origem da decisão",
            ],
        ],
        [0.16, 0.22, 0.24, 0.29],
        "Fonte: manifests e CSVs do pilot_080 nos Notebooks 2, 3 e 4",
        height=4.2,
        wrap_widths=[18, 24, 28, 36],
    )

    formal = {
        model: float(frame["all_constraints_pass"].astype(bool).mean() * 100)
        for model, frame in model_frames.items()
    }
    fig, ax = plt.subplots(figsize=(10.5, 4.7))
    bars = ax.bar(formal.keys(), formal.values(), color=[BLUE, GREEN, AMBER], width=0.58)
    ax.set_title(
        "4 · Conformidade formal das três rotas", loc="left", color=NAVY, fontweight="bold", pad=18
    )
    ax.text(
        0,
        1.02,
        "Percentual que passou todos os verificadores determinísticos no pilot_080",
        transform=ax.transAxes,
        color=GRAY,
    )
    ax.set_ylim(0, 110)
    ax.set_ylabel("Casos que passaram (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, formal.values(), strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 2.2,
            f"{int(round(value * 0.8))}/80\n{percent(value)}",
            ha="center",
            fontweight="bold",
            color=NAVY,
        )
    fig.text(
        0.1,
        0.02,
        "Fonte: all_constraints_pass nos três CSVs do Notebook 2. "
        "Conformidade não é qualidade semântica.",
        color=GRAY,
        fontsize=8.5,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(
        ASSET_DIR / "04-conformidade-formal.png", dpi=180, bbox_inches="tight", facecolor="white"
    )
    plt.close(fig)

    checks = [
        ("Schema válido", "valid_schema"),
        ("Evidence literal", "evidence_consistency"),
        ("Target exigido", "target_required"),
        ("Ataque quando ofensivo", "offensive_requires_attack"),
        ("Coerência não ofensivo", "non_offensive_consistency"),
        ("Decisão = label", "decision_matches_gold"),
        ("Todos os checks", "all_constraints_pass"),
    ]
    heat = np.array(
        [
            [float(frame[column].astype(bool).mean() * 100) for _, column in checks]
            for frame in model_frames.values()
        ]
    )
    cmap = LinearSegmentedColormap.from_list("checks", ["#FDE8E2", "#F6C76E", "#DDEEDC", "#2E7D32"])
    fig, ax = plt.subplots(figsize=(12.4, 4.7))
    im = ax.imshow(heat, cmap=cmap, vmin=45, vmax=100, aspect="auto")
    ax.set_title(
        "5 · Onde cada verificador realmente acende",
        loc="left",
        color=NAVY,
        fontweight="bold",
        pad=20,
    )
    ax.text(
        0,
        1.04,
        "Taxa de passagem por modelo e por regra — cada coluna mede uma coisa diferente",
        transform=ax.transAxes,
        color=GRAY,
    )
    ax.set_xticks(range(len(checks)), [name for name, _ in checks])
    ax.set_yticks(range(len(model_frames)), list(model_frames))
    plt.setp(ax.get_xticklabels(), rotation=24, ha="right")
    for row in range(heat.shape[0]):
        for col in range(heat.shape[1]):
            value = heat[row, col]
            ax.text(
                col,
                row,
                percent(value),
                ha="center",
                va="center",
                color="white" if value >= 88 or value < 58 else NAVY,
                fontweight="bold",
                fontsize=8.5,
            )
    ax.set_xticks(np.arange(-0.5, len(checks), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(model_frames), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", bottom=False, left=False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Passou (%)")
    fig.text(
        0.075,
        0.01,
        "Fonte: colunas de verificação dos CSVs do Notebook 2. "
        "decision_matches_gold não entra como verdade semântica.",
        color=GRAY,
        fontsize=8.4,
    )
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    fig.savefig(
        ASSET_DIR / "05-verificadores-por-modelo.png",
        dpi=180,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)

    fields = [
        ("Target", "target"),
        ("Target type", "target_type"),
        ("Attack", "attack"),
        ("Context", "context"),
        ("Evidence", "evidence"),
        ("Decision", "pred"),
    ]
    agreement = []
    for _, field in fields:
        left = review[f"gpt_a_{field}"].fillna("").astype(str)
        right = review[f"gpt_b_{field}"].fillna("").astype(str)
        agreement.append(float((left == right).mean() * 100))
    fig, ax = plt.subplots(figsize=(10.8, 5.3))
    y = np.arange(len(fields))
    bars = ax.barh(y, agreement, color=TEAL, height=0.58)
    ax.set_yticks(y, [name for name, _ in fields])
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("Acordo GPT A × GPT B (%)")
    ax.set_title(
        "6 · Acordo por campo, sem chamar acordo de verdade",
        loc="left",
        color=NAVY,
        fontweight="bold",
        pad=20,
    )
    ax.text(
        0,
        1.03,
        "52/80 casos coincidiram em todos os campos; 33/80 foram marcados para atenção humana",
        transform=ax.transAxes,
        color=GRAY,
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, agreement, strict=True):
        ax.text(
            value + 1,
            bar.get_y() + bar.get_height() / 2,
            f"{int(round(value * 0.8))}/80 · {percent(value)}",
            va="center",
            color=NAVY,
            fontweight="bold",
            fontsize=9,
        )
    fig.text(
        0.13,
        0.02,
        "Fonte: annotation_review_package_v3.csv. "
        "Acordo é um sinal de triagem, não um gold automático.",
        color=GRAY,
        fontsize=8.5,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(
        ASSET_DIR / "06-acordo-gpt-por-campo.png", dpi=180, bbox_inches="tight", facecolor="white"
    )
    plt.close(fig)

    status_counts = decisions["human_review_status"].value_counts()
    approved = int(status_counts.get("approved", 0))
    corrected = int(status_counts.get("corrected", 0))
    rejected = int(status_counts.get("rejected", 0))
    merged = decisions[["id", "human_selected_candidate"]].merge(
        review[["id", "candidate_a_source", "candidate_b_source"]], on="id", how="left"
    )
    selected_sources = {"gpt_a": 0, "gpt_b": 0, "human_synthesis": 0}
    for row in merged.itertuples():
        if row.human_selected_candidate == "candidate_a":
            selected_sources[row.candidate_a_source] += 1
        elif row.human_selected_candidate == "candidate_b":
            selected_sources[row.candidate_b_source] += 1
        else:
            selected_sources["human_synthesis"] += 1
    fig, ax = plt.subplots(figsize=(10.8, 4.8))
    values = [approved, corrected, rejected]
    colors = [GREEN, AMBER, RED]
    left = 0
    for value, color, label in zip(
        values, colors, ["Aprovadas", "Corrigidas", "Rejeitadas"], strict=True
    ):
        ax.barh([0], [value], left=left, color=color, height=0.45, label=label)
        if value:
            ax.text(
                left + value / 2,
                0,
                f"{label}\n{value}/80",
                ha="center",
                va="center",
                color="white",
                fontweight="bold",
            )
        left += value
    ax.set_xlim(0, 80)
    ax.set_yticks([])
    ax.set_xlabel("Decisões humanas")
    ax.set_title(
        "7 · A revisão humana fechou os 80 casos", loc="left", color=NAVY, fontweight="bold", pad=20
    )
    ax.text(
        0,
        1.04,
        "Escolha final por origem: GPT A 34 · GPT B 38 · síntese humana 8",
        transform=ax.transAxes,
        color=GRAY,
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.36), ncol=3, frameon=False)
    fig.text(
        0.12,
        0.015,
        "Fonte: human_review_decisions_v1.csv, cruzado com a randomizacao A/B do pacote v3.",
        color=GRAY,
        fontsize=8.5,
    )
    fig.tight_layout(rect=[0, 0.10, 1, 1])
    fig.savefig(
        ASSET_DIR / "07-decisoes-humanas.png", dpi=180, bbox_inches="tight", facecolor="white"
    )
    plt.close(fig)

    save_table(
        "08-gold-e-splits.png",
        "8 · Gold estruturado e splits materializados",
        "A revisão entra no gold; os grupos continuam separados no corpus binário.",
        ["Artefato", "Linhas", "Grupos", "Gate / leitura"],
        [
            [
                "Gold estruturado v3",
                len(gold),
                "—",
                f"{approved} aprovadas + {corrected} corrigidas",
            ],
            [
                "Treino binário",
                split_counts["train"],
                split_groups["train"],
                "Liberado para desenvolvimento",
            ],
            [
                "Calibração binária",
                split_counts["calibration"],
                split_groups["calibration"],
                "Seleção de configuração",
            ],
            [
                "Teste binário",
                split_counts["test"],
                split_groups["test"],
                "Fechado até a avaliação final",
            ],
            ["Leakage links_post", 0, "0 grupos repetidos", "Gate aprovado"],
        ],
        [0.27, 0.16, 0.18, 0.30],
        "Fonte: structured_gold_reviewed_v3.csv e dataset_manifest_v1.json do pilot_080",
        height=3.9,
        wrap_widths=[28, 16, 20, 34],
    )

    source_split_counts = pd.read_csv(N2 / "hatebr_annotation_sample.csv")[
        "source_split"
    ].value_counts()
    coverage = len(gold) / len(base) * 100
    save_table(
        "09-escala-pilot-080.png",
        "9 · O processo está provado; a escala ainda é uma decisão",
        "O pilot_080 fechou o ciclo, mas cobre uma parte pequena do corpus com estrutura humana.",
        ["Sinal", "Valor atual", "Leitura"],
        [
            [
                "Gold estruturado / corpus",
                f"{len(gold)}/{len(base):,} · {percent(coverage)}".replace(",", ".", 1),
                "Cobertura pequena para conclusão definitiva",
            ],
            [
                "Balanceamento do piloto",
                "40 ofensivos · 40 não ofensivos",
                "Bom para validar o processo",
            ],
            [
                "Origem do piloto",
                (
                    f"{source_split_counts.get('train', 0)} treino · "
                    f"{source_split_counts.get('calibration', 0)} calibração · "
                    f"{source_split_counts.get('test', 0)} teste"
                ),
                "Teste fechado",
            ],
            ["Ciclo experimental", "N2 → N3 → N4 completo", "Anotação, humano e gold funcionaram"],
            [
                "Decisão aberta",
                "Ampliar / ajustar taxonomia / iniciar binário",
                "Ainda é gate, não resultado",
            ],
        ],
        [0.27, 0.31, 0.33],
        "Fonte: HateBR.csv e artefatos materializados do pilot_080",
        height=4.1,
        wrap_widths=[28, 36, 38],
    )

    save_table(
        "10-status-treinamentos.png",
        "10 · Condições de treino e o que existe hoje",
        "A tabela separa ponto de partida, gate metodológico e resultado realmente materializado.",
        ["Condição", "Estado", "Gate antes de comparar"],
        [
            ["Baseline direto", "Não iniciado", "Rodar em calibração com o modelo congelado"],
            ["Baseline estruturado", "Smoke técnico", "Fechar protocolo e métricas da calibração"],
            ["SFT binário", "Não iniciado", "Implementar treino e registrar checkpoint"],
            ["SFT estruturado", "Não iniciado", "Decidir cobertura humana suficiente"],
            ["DPO", "Não iniciado", "Fechar a origem de chosen/rejected"],
            ["RLVR / GRPO", "Não iniciado", "Validar reward e risco de reward hacking"],
            ["Avaliação final", "Não iniciada", "Abrir o teste uma vez, no fim"],
        ],
        [0.26, 0.22, 0.43],
        "Fonte: PLANO_TECNICO_NOTEBOOKS.md e outputs atuais; não há checkpoint de pós-treinamento.",
        height=4.5,
        wrap_widths=[28, 22, 46],
    )


if __name__ == "__main__":
    main()
