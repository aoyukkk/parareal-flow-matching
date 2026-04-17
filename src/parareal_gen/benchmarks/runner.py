from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from parareal_gen.utils.io import write_csv, write_json


@dataclass
class BenchmarkRecord:
    experiment: str
    mode: str
    world_size: int
    repeat: int
    wall_clock_time: float
    serial_time: float
    speedup_ratio: float
    scaling_efficiency: float
    convergence_error: float
    iterations_completed: int
    converged: bool


def save_benchmark_records(records: Iterable[BenchmarkRecord], output_dir: str | Path) -> None:
    rows = [asdict(record) for record in records]
    output_dir = Path(output_dir)
    write_csv(output_dir / "metrics.csv", rows)
    write_json(output_dir / "metrics.json", {"records": rows})