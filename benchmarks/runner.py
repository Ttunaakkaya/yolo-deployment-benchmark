"""
Benchmark runner — runs a single (model, batch, resolution, instances, precision)
scenario and returns timing + GPU stats.

"""
from __future__ import annotations

import time
import gc
from dataclasses import dataclass, asdict
from typing import List, Dict, Any
import logging

import torch
import numpy as np

from benchmarks.metrics import (
    LatencyStats,
    compute_latency_stats,
    compute_throughput,
    aggregate_repeats,
)
from benchmarks.gpu_monitor import GPUMonitor

logger = logging.getLogger(__name__)


@dataclass
class ScenarioConfig:
    """Single benchmark scenario parameters."""
    model_weights: str           
    batch_size: int              
    resolution: int              
    num_instances: int           
    precision: str               
    warmup_iters: int            
    measure_iters: int           
    device: str = "cuda:0"


@dataclass
class ScenarioResult:
    """Output of a single (config, repeat) run."""
    config: Dict[str, Any]
    latency: Dict[str, Any]      
    throughput_img_per_sec: float
    gpu_stats: Dict[str, Any]    
    total_wall_seconds: float
    total_images: int


def _load_model(weights_path: str, device: str, precision: str):

    from ultralytics import YOLO

    yolo = YOLO(weights_path)             
    model = yolo.model                    
    model = model.to(device).eval()       

    if precision == "fp16":
        model = model.half()              
    elif precision == "fp32":
        model = model.float()             
    else:
        raise ValueError(f"Unknown precision: {precision}")

    return model


def _make_input_tensor(batch_size: int, resolution: int, precision: str, device: str) -> torch.Tensor:
    
    dtype = torch.float16 if precision == "fp16" else torch.float32
    
    x = torch.rand(
        batch_size, 3, resolution, resolution,
        dtype=dtype, device=device
    )
    return x


def _run_single_instance(
    model,
    input_tensor: torch.Tensor,
    warmup_iters: int,
    measure_iters: int,
    stream: torch.cuda.Stream | None = None,
) -> List[float]:
    
    latencies_ms: List[float] = []

    
    with torch.inference_mode():
        for _ in range(warmup_iters):
            if stream is not None:
                with torch.cuda.stream(stream):
                    _ = model(input_tensor)
            else:
                _ = model(input_tensor)

    torch.cuda.synchronize()  

    
    with torch.inference_mode():
        for _ in range(measure_iters):
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)

            if stream is not None:
                with torch.cuda.stream(stream):
                    start_event.record(stream)
                    _ = model(input_tensor)
                    end_event.record(stream)
            else:
                start_event.record()
                _ = model(input_tensor)
                end_event.record()

            
            end_event.synchronize()
            elapsed_ms = start_event.elapsed_time(end_event)
            latencies_ms.append(elapsed_ms)

    return latencies_ms


def run_scenario(config: ScenarioConfig, gpu_monitor: GPUMonitor | None = None) -> ScenarioResult:
    

    torch.backends.cudnn.benchmark = True

    
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    
    models = [
        _load_model(config.model_weights, config.device, config.precision)
        for _ in range(config.num_instances)
    ]

    
    inputs = [
        _make_input_tensor(config.batch_size, config.resolution, config.precision, config.device)
        for _ in range(config.num_instances)
    ]

    
    streams = (
        [torch.cuda.Stream() for _ in range(config.num_instances)]
        if config.num_instances > 1 else [None]
    )

    
    if gpu_monitor is not None:
        gpu_monitor.start()

    wall_start = time.perf_counter()

    if config.num_instances == 1:
        latencies_ms = _run_single_instance(
            models[0], inputs[0],
            config.warmup_iters, config.measure_iters,
            stream=None,
        )
    else:
        
        import threading
        all_latencies: List[List[float]] = [None] * config.num_instances  

        def _worker(idx: int):
            all_latencies[idx] = _run_single_instance(
                models[idx], inputs[idx],
                config.warmup_iters, config.measure_iters,
                stream=streams[idx],
            )

        threads = [
            threading.Thread(target=_worker, args=(i,))
            for i in range(config.num_instances)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        
        valid_latencies = [s for s in all_latencies if s is not None]
        if not valid_latencies:
            raise RuntimeError("All worker instances failed — likely OOM")
        latencies_ms = [lat for sublist in valid_latencies for lat in sublist]

    torch.cuda.synchronize()
    wall_end = time.perf_counter()
    total_wall_seconds = wall_end - wall_start

    if gpu_monitor is not None:
        gpu_monitor.stop()
        gpu_summary = gpu_monitor.summary()
    else:
        gpu_summary = {}

    
    per_image_latencies = [lat / config.batch_size for lat in latencies_ms]
    latency_stats = compute_latency_stats(per_image_latencies)

    
    total_images = config.batch_size * config.measure_iters * config.num_instances
    throughput = compute_throughput(total_images, total_wall_seconds)

    
    del models, inputs
    gc.collect()
    torch.cuda.empty_cache()

    return ScenarioResult(
        config=asdict(config),
        latency=latency_stats.to_dict(),
        throughput_img_per_sec=throughput,
        gpu_stats=gpu_summary,
        total_wall_seconds=total_wall_seconds,
        total_images=total_images,
    )


def run_scenario_with_repeats(
    config: ScenarioConfig,
    n_repeats: int,
    gpu_monitor_factory,
) -> Dict[str, Any]:
    
    repeat_results: List[ScenarioResult] = []
    repeat_latency_stats: List[LatencyStats] = []

    for repeat_idx in range(n_repeats):
        logger.info(f"  Repeat {repeat_idx + 1}/{n_repeats}")
        monitor = gpu_monitor_factory()
        result = run_scenario(config, gpu_monitor=monitor)
        repeat_results.append(result)

        
        ls_dict = result.latency
        repeat_latency_stats.append(LatencyStats(**ls_dict))

    aggregated = aggregate_repeats(repeat_latency_stats)

    
    return {
        "config": asdict(config),
        "aggregated_latency": aggregated,
        "throughput_mean": float(np.mean([r.throughput_img_per_sec for r in repeat_results])),
        "throughput_std": float(np.std([r.throughput_img_per_sec for r in repeat_results])),
        "gpu_util_mean_pct": float(np.mean([r.gpu_stats.get("gpu_util_mean_pct", 0) for r in repeat_results])),
        "vram_used_peak_mb": float(np.max([r.gpu_stats.get("vram_used_peak_mb", 0) for r in repeat_results])),
        "temp_max_c": float(np.max([r.gpu_stats.get("temp_max_c", 0) for r in repeat_results])),
        "per_repeat_results": [asdict(r) for r in repeat_results],
    }