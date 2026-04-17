from __future__ import annotations

from collections import defaultdict

from .metrics import mean_metric


def aggregate_scaling(rows: list[dict]) -> list[dict]:
    buckets: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        buckets[int(row["world_size"])].append(row)
    aggregated = []
    for world_size, items in sorted(buckets.items()):
        aggregated.append(
            {
                "world_size": world_size,
                "wall_clock_time": mean_metric([float(item["wall_clock_time"]) for item in items]),
                "speedup_ratio": mean_metric([float(item["speedup_ratio"]) for item in items]),
                "scaling_efficiency": mean_metric([float(item["scaling_efficiency"]) for item in items]),
                "convergence_error": mean_metric([float(item["convergence_error"]) for item in items]),
            }
        )
    return aggregated