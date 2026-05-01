"""
Metrics computation for benchmark runs.

Core responsibility: take a list of per-iteration latency measurements (in ms)
and produce statistical summaries. Kept dependency-free for testability.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import List, Dict, Any
import numpy as np


@dataclass
class LatencyStats:
    """Container for latency statistics from a single benchmark run."""
    mean_ms: float        
    median_ms: float     
    p95_ms: float        
    p99_ms: float        
    std_ms: float         
    min_ms: float
    max_ms: float
    n_samples: int        

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_latency_stats(latencies_ms: List[float]) -> LatencyStats:
    """
    Compute latency statistics from a list of per-image timings.

    Args:
        latencies_ms: list of latencies in milliseconds (per image, not per batch).
                      Caller is responsible for dividing batch latency by batch size
                      if per-image latency is desired.

    Returns:
        LatencyStats with mean, percentiles, std, and range.
    """
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return LatencyStats(
        mean_ms=float(np.mean(arr)),
        median_ms=float(np.median(arr)),
        p95_ms=float(np.percentile(arr, 95)),
        p99_ms=float(np.percentile(arr, 99)),
        std_ms=float(np.std(arr)),
        min_ms=float(np.min(arr)),
        max_ms=float(np.max(arr)),
        n_samples=int(arr.size),
    )


def compute_throughput(total_images: int, total_seconds: float) -> float:
    """
    Throughput in images per second.

    Args:
        total_images: total images processed (batch_size * num_iterations * num_instances)
        total_seconds: wall-clock time for the measurement window

    Returns:
        images per second (float)
    """
    if total_seconds <= 0:
        return 0.0
    return float(total_images) / float(total_seconds)


def aggregate_repeats(repeat_stats: List[LatencyStats]) -> Dict[str, Any]:
    """
    Combine results from multiple repeat runs of the same scenario.

    The protocol calls for 3 repeats per scenario; this aggregates them into
    mean ± std across repeats so we can report stability AND central tendency.
    """
    means = [s.mean_ms for s in repeat_stats]
    p95s = [s.p95_ms for s in repeat_stats]
    return {
        "mean_ms_avg": float(np.mean(means)),
        "mean_ms_std": float(np.std(means)),     
        "p95_ms_avg": float(np.mean(p95s)),
        "p95_ms_std": float(np.std(p95s)),
        "n_repeats": len(repeat_stats),
    }