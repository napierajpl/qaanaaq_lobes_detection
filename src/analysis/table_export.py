import csv
from pathlib import Path
from typing import Any

from src.analysis.ablation_manifest import AblationTable


def export_csv(rows: list[dict[str, Any]], columns: list[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({col: _format_cell(row.get(col)) for col in columns})


def export_markdown(
    table: AblationTable,
    rows: list[dict[str, Any]],
    path: Path,
    highlight_best: bool = True,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = table.columns
    best_iou = _best_iou(rows) if highlight_best else None
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    body_lines = []
    for row in rows:
        cells = []
        for col in columns:
            value = _format_cell(row.get(col))
            if highlight_best and col == "best_val_iou" and row.get("best_val_iou") == best_iou:
                value = f"**{value}**"
            cells.append(value)
        body_lines.append("| " + " | ".join(cells) + " |")

    content = "\n".join(
        [
            f"## {table.caption}",
            "",
            header,
            sep,
            *body_lines,
            "",
        ]
    )
    path.write_text(content, encoding="utf-8")


def export_latex(
    table: AblationTable,
    rows: list[dict[str, Any]],
    path: Path,
    highlight_best: bool = True,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = table.columns
    best_iou = _best_iou(rows) if highlight_best else None
    col_spec = "l" + "r" * (len(columns) - 1)
    lines = [
        "\\begin{table}[ht]",
        "\\centering",
        f"\\caption{{{_latex_escape(table.caption)}}}",
        f"\\label{{{table.label}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        " & ".join(_latex_header(col) for col in columns) + " \\\\",
        "\\midrule",
    ]
    for row in rows:
        cells = []
        for col in columns:
            value = _format_cell(row.get(col))
            if highlight_best and col == "best_val_iou" and row.get("best_val_iou") == best_iou:
                value = f"\\textbf{{{_latex_escape(value)}}}"
            else:
                value = _latex_escape(value)
            cells.append(value)
        lines.append(" & ".join(cells) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def export_table_bundle(
    table: AblationTable,
    rows: list[dict[str, Any]],
    output_dir: Path,
    highlight_best: bool = True,
) -> dict[str, Path]:
    stem = output_dir / table.name
    export_csv(rows, table.columns, stem.with_suffix(".csv"))
    export_markdown(table, rows, stem.with_suffix(".md"), highlight_best=highlight_best)
    export_latex(table, rows, stem.with_suffix(".tex"), highlight_best=highlight_best)
    return {
        "csv": stem.with_suffix(".csv"),
        "markdown": stem.with_suffix(".md"),
        "latex": stem.with_suffix(".tex"),
    }


def _best_iou(rows: list[dict[str, Any]]) -> float | None:
    values = [r.get("best_val_iou") for r in rows if r.get("best_val_iou") is not None]
    if not values:
        return None
    return max(float(v) for v in values)


def _format_cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        if abs(value) < 0.001 and value != 0:
            return f"{value:.6f}"
        return f"{value:.4f}"
    return str(value)


def _latex_escape(text: str) -> str:
    replacements = {
        "\\": "\\textbackslash{}",
        "&": "\\&",
        "%": "\\%",
        "$": "\\$",
        "#": "\\#",
        "_": "\\_",
        "{": "\\{",
        "}": "\\}",
    }
    out = text
    for src, dst in replacements.items():
        out = out.replace(src, dst)
    return out


def _latex_header(column: str) -> str:
    labels = {
        "run_label": "Run",
        "best_val_iou": "IoU",
        "best_val_loss": "Loss",
        "best_val_mae": "MAE",
        "final_epoch": "Epoch",
        "mlflow_run_id": "Run ID",
    }
    return _latex_escape(labels.get(column, column.replace("_", " ").title()))
