from __future__ import annotations

import csv
from pathlib import Path

from parareal_gen.utils.io import ensure_parent_dir


def _available_columns(rows: list[dict[str, str]], columns: list[tuple[str, str]]) -> list[tuple[str, str]]:
    if not rows:
        return columns
    available_keys = set(rows[0].keys())
    filtered = [column for column in columns if column[0] in available_keys]
    if not filtered:
        raise ValueError("No requested columns are present in the metrics CSV.")
    return filtered


def _format_metric_value(column_key: str, raw_value: str) -> str:
    if column_key in {"world_size", "iterations_completed"}:
        return str(int(float(raw_value)))
    if column_key == "convergence_error":
        return f"{float(raw_value):.2e}"
    try:
        return f"{float(raw_value):.4f}"
    except ValueError:
        return raw_value


def format_booktabs_table(rows: list[dict], columns: list[tuple[str, str]], caption: str, label: str) -> str:
    header = " & ".join(display_name for _, display_name in columns)
    body_lines = []
    for row in rows:
        values = [str(row[column_key]) for column_key, _ in columns]
        body_lines.append(" & ".join(values) + r" \\")
    body = "\n".join(body_lines)
    column_spec = "l" + "r" * max(len(columns) - 1, 0)
    return "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering",
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}",
            rf"\begin{{tabular}}{{{column_spec}}}",
            r"\toprule",
            header + r" \\",
            r"\midrule",
            body,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )


def export_metrics_table(metrics_csv: str | Path, output_path: str | Path, caption: str, label: str) -> None:
    with open(metrics_csv, "r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Metrics CSV is empty: {metrics_csv}")
    columns = [
        ("world_size", "World Size"),
        ("wall_clock_time", "Wall Time"),
        ("serial_time", "Serial Time"),
        ("speedup_ratio", "Speedup"),
        ("scaling_efficiency", "Efficiency"),
        ("convergence_error", "Conv. Error"),
        ("iterations_completed", "K"),
    ]
    columns = _available_columns(rows, columns)
    formatted_rows = []
    for row in rows:
        formatted_rows.append({column_key: _format_metric_value(column_key, row[column_key]) for column_key, _ in columns})
    table = format_booktabs_table(formatted_rows, columns, caption=caption, label=label)
    target = ensure_parent_dir(output_path)
    with open(target, "w", encoding="utf-8") as handle:
        handle.write(table)