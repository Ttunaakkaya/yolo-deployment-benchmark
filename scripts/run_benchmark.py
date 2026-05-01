#!/usr/bin/env python3
"""
Entry point: run the full benchmark matrix for a single model.

Usage:
    python scripts/run_benchmark.py --config configs/yolov8m-seg.yaml

Output:
    results/<model>_<timestamp>.csv  — flat table, one row per (config, aggregated)
    results/<model>_<timestamp>.json — full detail including per-repeat results
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
from datetime import datetime
from itertools import product
from pathlib import Path

import yaml

# Make `benchmarks` package importable when running this script directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.runner import ScenarioConfig, run_scenario_with_repeats
from benchmarks.gpu_monitor import GPUMonitor


def setup_logging(log_path: Path) -> None:
    """Configure logging to both stdout and a file in the results dir."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_path),
        ],
    )


def load_config(path: str) -> dict:
    """Load YAML config file."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def expand_matrix(matrix_cfg: dict) -> list:
    
    combos = product(
        matrix_cfg["batch_sizes"],
        matrix_cfg["resolutions"],
        matrix_cfg["num_instances"],
        matrix_cfg["precisions"],
    )
    return list(combos)


def estimate_vram_gb(batch: int, res: int, instances: int, precision: str) -> float:
    
    bytes_per_elem = 2 if precision == "fp16" else 4
    activation_mb = (batch * 3 * res * res * bytes_per_elem * 8) / (1024 ** 2)
    weights_mb = 50 if precision == "fp32" else 25
    total_mb = (activation_mb + weights_mb) * instances
    return total_mb / 1024


def main():
    parser = argparse.ArgumentParser(description="Run YOLO deployment benchmark matrix")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--vram-budget-gb", type=float, default=22.0,
                        help="Skip configs estimated to exceed this VRAM (RTX 4090 has 24GB)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the planned matrix without running")
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_name = cfg["model"]["name"]
    weights_path = cfg["model"]["weights"]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = Path(cfg["output"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    csv_path = results_dir / f"{model_name}_{timestamp}.csv"
    json_path = results_dir / f"{model_name}_{timestamp}.json"
    log_path = results_dir / f"{model_name}_{timestamp}.log"

    setup_logging(log_path)
    logger = logging.getLogger(__name__)

    logger.info(f"=== YOLO Deployment Benchmark ===")
    logger.info(f"Model: {model_name}  Weights: {weights_path}")
    logger.info(f"Output CSV: {csv_path}")

    scenarios = expand_matrix(cfg["matrix"])
    logger.info(f"Total scenarios: {len(scenarios)}")
    logger.info(f"Repeats per scenario: {cfg['protocol']['repeats']}")
    logger.info(f"Total runs: {len(scenarios) * cfg['protocol']['repeats']}")

    # Pre-flight VRAM check — skip configs that won't fit
    feasible = []
    skipped = []
    for batch, res, instances, precision in scenarios:
        est_gb = estimate_vram_gb(batch, res, instances, precision)
        if est_gb > args.vram_budget_gb:
            skipped.append((batch, res, instances, precision, est_gb))
        else:
            feasible.append((batch, res, instances, precision))

    logger.info(f"Feasible: {len(feasible)}, Skipped (VRAM): {len(skipped)}")
    for s in skipped:
        logger.info(f"  SKIP batch={s[0]} res={s[1]} inst={s[2]} prec={s[3]} (~{s[4]:.1f} GB)")

    if args.dry_run:
        logger.info("Dry run — exiting without execution")
        return

    # Run each scenario
    all_results = []
    csv_rows = []

    for i, (batch, res, instances, precision) in enumerate(feasible, start=1):
        logger.info(f"[{i}/{len(feasible)}] batch={batch} res={res} inst={instances} prec={precision}")

        scenario = ScenarioConfig(
            model_weights=weights_path,
            batch_size=batch,
            resolution=res,
            num_instances=instances,
            precision=precision,
            warmup_iters=cfg["protocol"]["warmup_iters"],
            measure_iters=cfg["protocol"]["measure_iters"],
        )

        try:
            result = run_scenario_with_repeats(
                scenario,
                n_repeats=cfg["protocol"]["repeats"],
                gpu_monitor_factory=lambda: GPUMonitor(
                    device_index=cfg["gpu_monitor"]["device_index"],
                    sample_hz=cfg["gpu_monitor"]["sample_hz"],
                ),
            )
            all_results.append(result)

            # Flatten to CSV row
            csv_rows.append({
                "model": model_name,
                "batch_size": batch,
                "resolution": res,
                "num_instances": instances,
                "precision": precision,
                "mean_latency_ms": result["aggregated_latency"]["mean_ms_avg"],
                "mean_latency_std_ms": result["aggregated_latency"]["mean_ms_std"],
                "p95_latency_ms": result["aggregated_latency"]["p95_ms_avg"],
                "throughput_img_per_sec": result["throughput_mean"],
                "throughput_std": result["throughput_std"],
                "gpu_util_mean_pct": result["gpu_util_mean_pct"],
                "vram_peak_mb": result["vram_used_peak_mb"],
                "temp_max_c": result["temp_max_c"],
            })

            logger.info(
                f"  -> latency={result['aggregated_latency']['mean_ms_avg']:.2f}ms "
                f"throughput={result['throughput_mean']:.1f} img/s "
                f"gpu={result['gpu_util_mean_pct']:.0f}% "
                f"vram={result['vram_used_peak_mb']:.0f}MB"
            )

            # Write CSV incrementally — if benchmark crashes, we keep what we have
            with open(csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
                writer.writeheader()
                writer.writerows(csv_rows)

        except Exception as e:
            logger.error(f"  FAILED: {e}", exc_info=True)
            continue

    # Write full JSON
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    logger.info(f"Done. CSV: {csv_path}  JSON: {json_path}")


if __name__ == "__main__":
    main()