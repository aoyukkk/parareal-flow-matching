from __future__ import annotations

from pathlib import Path

from parareal_gen.reporting.latex_tables import export_metrics_table


def test_export_metrics_table_writes_booktabs_table(tmp_path: Path) -> None:
    csv_path = tmp_path / "metrics.csv"
    csv_path.write_text(
        "world_size,wall_clock_time,serial_time,speedup_ratio,scaling_efficiency,convergence_error,iterations_completed\n"
        "1,1.0,1.0,1.0,1.0,0.0,2\n"
        "2,0.7,1.0,1.43,0.71,0.001,2\n",
        encoding="utf-8",
    )
    output_path = tmp_path / "table.tex"
    export_metrics_table(csv_path, output_path, caption="Test Caption", label="tab:test")
    content = output_path.read_text(encoding="utf-8")
    assert "\\toprule" in content
    assert "\\bottomrule" in content
    assert "\\label{tab:test}" in content