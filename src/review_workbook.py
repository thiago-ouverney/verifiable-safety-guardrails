"""Create the protected XLSX contract used by the human review gate."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Font, PatternFill, Protection
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.table import Table, TableStyleInfo

WORKBOOK_CONTRACT_VERSION = "human-review-v3"
HUMAN_COLUMNS = [
    "human_review_status",
    "human_ok",
    "human_selected_candidate",
    "human_target",
    "human_target_type",
    "human_attack",
    "human_context",
    "human_evidence",
    "human_notes",
]
FRONT_COLUMNS = [
    "id",
    "text",
    "gold",
    "links_post",
    "needs_human_attention",
    "gpt_agreement_all",
    "gpt_divergent_fields",
    "candidate_a_pred",
    "candidate_a_target",
    "candidate_a_target_type",
    "candidate_a_attack",
    "candidate_a_context",
    "candidate_a_evidence",
    "candidate_a_all_constraints_pass",
    "candidate_b_pred",
    "candidate_b_target",
    "candidate_b_target_type",
    "candidate_b_attack",
    "candidate_b_context",
    "candidate_b_evidence",
    "candidate_b_all_constraints_pass",
]

HEADER_FILL = PatternFill("solid", fgColor="17324D")
HEADER_FONT = Font(color="FFFFFF", bold=True)
EDITABLE_FILL = PatternFill("solid", fgColor="FFF2CC")
IMMUTABLE_FILL = PatternFill("solid", fgColor="E7EEF5")
ATTENTION_FILL = PatternFill("solid", fgColor="FCE4D6")
APPROVED_FILL = PatternFill("solid", fgColor="E2F0D9")
CORRECTED_FILL = PatternFill("solid", fgColor="DDEBF7")
REJECTED_FILL = PatternFill("solid", fgColor="F4CCCC")


def _cell(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    return str(value)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_row_hash(row: Mapping[str, Any], columns: Sequence[str]) -> str:
    payload = {column: _cell(row.get(column)) for column in columns}
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _display_columns(package_columns: Sequence[str]) -> list[str]:
    front = [column for column in FRONT_COLUMNS if column in package_columns]
    remaining = [column for column in package_columns if column not in front]
    return [*front, "row_hash", *HUMAN_COLUMNS, *remaining]


def _configure_review_sheet(sheet: Any, columns: list[str], row_count: int) -> None:
    sheet.freeze_panes = "C2"
    sheet.auto_filter.ref = f"A1:{get_column_letter(len(columns))}{row_count + 1}"
    sheet.sheet_view.showGridLines = False
    sheet.row_dimensions[1].height = 34

    for cell in sheet[1]:
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.protection = Protection(locked=True)

    human_indexes = {columns.index(column) + 1 for column in HUMAN_COLUMNS}
    for row in sheet.iter_rows(min_row=2, max_row=row_count + 1):
        for cell in row:
            editable = cell.column in human_indexes
            cell.fill = EDITABLE_FILL if editable else IMMUTABLE_FILL
            cell.protection = Protection(locked=not editable)
            cell.alignment = Alignment(vertical="top", wrap_text=True)

    widths = {
        "id": 16,
        "text": 52,
        "gold": 16,
        "links_post": 22,
        "needs_human_attention": 18,
        "gpt_divergent_fields": 24,
        "candidate_a_target": 28,
        "candidate_a_evidence": 36,
        "candidate_b_target": 28,
        "candidate_b_evidence": 36,
        "human_review_status": 20,
        "human_ok": 13,
        "human_selected_candidate": 24,
        "human_target": 28,
        "human_evidence": 36,
        "human_notes": 42,
    }
    for index, column in enumerate(columns, start=1):
        width = widths.get(column, 18 if column in HUMAN_COLUMNS else 16)
        sheet.column_dimensions[get_column_letter(index)].width = width
        if column.startswith(("gpt_a_", "gpt_b_", "qwen_initial_")) or column in {
            "row_hash",
            "candidate_a_source",
            "candidate_b_source",
            "candidate_a_json",
            "candidate_b_json",
            "candidate_a_checks_json",
            "candidate_b_checks_json",
        }:
            sheet.column_dimensions[get_column_letter(index)].hidden = True

    last_row = row_count + 1
    status_letter = get_column_letter(columns.index("human_review_status") + 1)
    attention_letter = get_column_letter(columns.index("needs_human_attention") + 1)
    status_range = f"{status_letter}2:{status_letter}{last_row}"
    attention_range = f"{attention_letter}2:{attention_letter}{last_row}"
    for value, fill in (
        ("approved", APPROVED_FILL),
        ("corrected", CORRECTED_FILL),
        ("rejected", REJECTED_FILL),
    ):
        sheet.conditional_formatting.add(
            status_range,
            FormulaRule(formula=[f'${status_letter}2="{value}"'], fill=fill),
        )
    sheet.conditional_formatting.add(
        attention_range,
        FormulaRule(
            formula=[f'AND(${status_letter}2="pending",${attention_letter}2="true")'],
            fill=ATTENTION_FILL,
        ),
    )

    validations = {
        "human_review_status": '"pending,approved,corrected,rejected"',
        "human_ok": '"TRUE,FALSE"',
        "human_selected_candidate": '"candidate_a,candidate_b,human_synthesis,none"',
        "human_target_type": '"protected_group,individual,other,none"',
        "human_attack": '"dehumanization,insult,threat,exclusion,stereotype,other,none"',
        "human_context": '"direct_attack,reported_speech,counterspeech,quotation,ambiguous,other"',
    }
    for column, formula in validations.items():
        validation = DataValidation(type="list", formula1=formula, allow_blank=True)
        validation.error = "Escolha um valor da lista."
        validation.errorTitle = "Valor inválido"
        validation.prompt = "Use somente os valores previstos no contrato."
        validation.promptTitle = column
        validation.showErrorMessage = True
        validation.showInputMessage = True
        sheet.add_data_validation(validation)
        letter = get_column_letter(columns.index(column) + 1)
        validation.add(f"{letter}2:{letter}{last_row}")

    table = Table(
        displayName="HumanReviewTable", ref=f"A1:{get_column_letter(len(columns))}{last_row}"
    )
    table.tableStyleInfo = TableStyleInfo(
        name="TableStyleMedium2",
        showFirstColumn=False,
        showLastColumn=False,
        showRowStripes=True,
        showColumnStripes=False,
    )
    sheet.add_table(table)
    sheet.protection.sheet = True
    sheet.protection.autoFilter = False
    sheet.protection.sort = False
    sheet.protection.selectLockedCells = True
    sheet.protection.selectUnlockedCells = True


def _add_instructions(workbook: Workbook) -> None:
    sheet = workbook.create_sheet("Instructions")
    rows = [
        ("Pacote de revisão humana", "Contrato human-review-v3"),
        (
            "Objetivo",
            "Comparar os candidatos A/B e registrar uma decisão humana sem Qwen revisor.",
        ),
        (
            "approved",
            "Use human_ok=TRUE, escolha candidate_a ou candidate_b e deixe human_* vazio.",
        ),
        (
            "corrected",
            "Use human_ok=FALSE, escolha human_synthesis e preencha target, target_type, "
            "attack, context e evidence humanos.",
        ),
        (
            "rejected",
            "Use human_ok=FALSE e escolha none quando a linha não puder ser resolvida.",
        ),
        ("pending", "Estado inicial. Qualquer linha pending bloqueia o Notebook 4."),
        ("Evidência", "Para offensive: trecho literal. Para non_offensive: deixe vazio."),
        ("Cores", "Amarelo é editável; azul é imutável; laranja pede atenção."),
        ("Salvamento", "Salve este mesmo arquivo XLSX e então execute o Notebook 4."),
    ]
    for row_index, values in enumerate(rows, start=1):
        for column_index, value in enumerate(values, start=1):
            cell = sheet.cell(row=row_index, column=column_index, value=value)
            cell.alignment = Alignment(vertical="top", wrap_text=True)
    sheet["A1"].fill = HEADER_FILL
    sheet["A1"].font = HEADER_FONT
    sheet["B1"].fill = HEADER_FILL
    sheet["B1"].font = HEADER_FONT
    sheet.column_dimensions["A"].width = 22
    sheet.column_dimensions["B"].width = 95
    sheet.freeze_panes = "A2"
    sheet.sheet_view.showGridLines = False


def _add_summary(workbook: Workbook, review_columns: list[str], row_count: int) -> None:
    sheet = workbook.create_sheet("Summary")
    status_letter = get_column_letter(review_columns.index("human_review_status") + 1)
    attention_letter = get_column_letter(review_columns.index("needs_human_attention") + 1)
    end_row = row_count + 1
    rows = [
        ("Métrica", "Valor"),
        ("Total de linhas", f"=COUNTA(Review!$A$2:$A${end_row})"),
        ("Pending", f'=COUNTIF(Review!${status_letter}$2:${status_letter}${end_row},"pending")'),
        ("Approved", f'=COUNTIF(Review!${status_letter}$2:${status_letter}${end_row},"approved")'),
        (
            "Corrected",
            f'=COUNTIF(Review!${status_letter}$2:${status_letter}${end_row},"corrected")',
        ),
        ("Rejected", f'=COUNTIF(Review!${status_letter}$2:${status_letter}${end_row},"rejected")'),
        (
            "Needs human attention",
            f'=COUNTIF(Review!${attention_letter}$2:${attention_letter}${end_row},"true")',
        ),
    ]
    for row_index, values in enumerate(rows, start=1):
        for column_index, value in enumerate(values, start=1):
            sheet.cell(row=row_index, column=column_index, value=value)
    for cell in sheet[1]:
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
    sheet.column_dimensions["A"].width = 30
    sheet.column_dimensions["B"].width = 18
    sheet.sheet_view.showGridLines = False


def _add_provenance(
    workbook: Workbook,
    package: pd.DataFrame,
    package_csv_path: Path,
    metadata: Mapping[str, Any],
) -> None:
    sheet = workbook.create_sheet("Provenance")
    rows: list[tuple[str, str]] = [
        ("key", "value"),
        ("workbook_contract_version", WORKBOOK_CONTRACT_VERSION),
        ("generated_at_utc", datetime.now(UTC).isoformat()),
        ("package_csv", str(package_csv_path)),
        ("package_sha256", sha256_file(package_csv_path)),
        ("rows", str(len(package))),
    ]
    for key, value in sorted(metadata.items()):
        rows.append((str(key), _cell(value)))
    for row_index, values in enumerate(rows, start=1):
        for column_index, value in enumerate(values, start=1):
            sheet.cell(row=row_index, column=column_index, value=value)
    for cell in sheet[1]:
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
    sheet.column_dimensions["A"].width = 34
    sheet.column_dimensions["B"].width = 100
    sheet.freeze_panes = "A2"
    sheet.sheet_view.showGridLines = False


def write_review_workbook(
    package: pd.DataFrame,
    package_csv_path: Path,
    output_path: Path,
    manifest_path: Path,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write the editable workbook plus the immutable row-hash manifest."""

    if package.empty:
        raise ValueError("O pacote de revisão está vazio")
    if "id" not in package or package["id"].duplicated().any():
        raise ValueError("O pacote precisa ter IDs únicos")
    package_columns = list(package.columns)
    row_hashes = {
        _cell(row["id"]): canonical_row_hash(row, package_columns)
        for row in package.to_dict(orient="records")
    }
    columns = _display_columns(package_columns)

    workbook = Workbook()
    review = workbook.active
    review.title = "Review"
    review.append(columns)
    for source in package.to_dict(orient="records"):
        values = {column: _cell(source.get(column)) for column in package_columns}
        values["row_hash"] = row_hashes[values["id"]]
        values.update(
            {
                "human_review_status": "pending",
                "human_ok": "",
                "human_selected_candidate": "",
                "human_target": "",
                "human_target_type": "",
                "human_attack": "",
                "human_context": "",
                "human_evidence": "",
                "human_notes": "",
            }
        )
        review.append([values.get(column, "") for column in columns])

    _configure_review_sheet(review, columns, len(package))
    _add_instructions(workbook)
    _add_summary(workbook, columns, len(package))
    _add_provenance(workbook, package, package_csv_path, metadata or {})
    workbook.calculation.fullCalcOnLoad = True
    workbook.calculation.forceFullCalc = True
    workbook.calculation.calcMode = "auto"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output_path)

    manifest = {
        "contract_version": WORKBOOK_CONTRACT_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "review_sheet": "Review",
        "package_csv": str(package_csv_path),
        "package_sha256": sha256_file(package_csv_path),
        "workbook_template_sha256": sha256_file(output_path),
        "immutable_columns": package_columns,
        "human_columns": HUMAN_COLUMNS,
        "ids": sorted(row_hashes),
        "row_hashes": row_hashes,
        "metadata": {str(key): _cell(value) for key, value in (metadata or {}).items()},
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return manifest


def inspect_review_workbook(path: Path) -> dict[str, Any]:
    """Perform a lightweight structural round-trip check after writing the XLSX."""

    workbook = load_workbook(path, data_only=False)
    required_sheets = {"Review", "Instructions", "Summary", "Provenance"}
    missing_sheets = required_sheets - set(workbook.sheetnames)
    if missing_sheets:
        raise ValueError(f"Abas ausentes: {', '.join(sorted(missing_sheets))}")
    review = workbook["Review"]
    headers = [cell.value for cell in review[1]]
    missing_columns = set(HUMAN_COLUMNS) - set(headers)
    if missing_columns:
        raise ValueError(f"Colunas humanas ausentes: {', '.join(sorted(missing_columns))}")
    return {
        "sheets": workbook.sheetnames,
        "review_rows": review.max_row - 1,
        "review_columns": review.max_column,
        "protected": review.protection.sheet,
        "data_validations": len(review.data_validations.dataValidation),
        "tables": list(review.tables),
    }
