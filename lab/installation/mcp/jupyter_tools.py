"""Small numeric tools registered with this project's Jupyter Server MCP."""

import math
import statistics


def summarize_sample(values: list[float]) -> dict[str, int | float | None]:
    """Summarize 1–4096 finite values. Sample stdev requires at least two values."""
    if not 1 <= len(values) <= 4096 or not all(math.isfinite(value) for value in values):
        raise ValueError("Supply between 1 and 4096 finite numbers")
    return {
        "count": len(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "minimum": min(values),
        "maximum": max(values),
        "sample_stdev": statistics.stdev(values) if len(values) > 1 else None,
    }
