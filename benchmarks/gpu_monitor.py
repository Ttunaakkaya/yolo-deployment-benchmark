"""
GPU monitoring via NVML (NVIDIA Management Library).

Runs a background sampler thread that polls GPU utilization and VRAM usage
during a benchmark window. NVML is much cheaper than spawning nvidia-smi
subprocesses and supports >10 Hz sampling reliably.

Usage:
    monitor = GPUMonitor(device_index=0, sample_hz=10)
    monitor.start()
    # ... run benchmark ...
    monitor.stop()
    summary = monitor.summary()
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import List, Dict, Any

try:
    import pynvml
    NVML_AVAILABLE = True
except ImportError:
    NVML_AVAILABLE = False


@dataclass
class GPUSample:
    """Single point-in-time GPU snapshot."""
    timestamp: float          
    gpu_util_pct: float       
    mem_util_pct: float       
    mem_used_mb: float        
    mem_total_mb: float      
    temperature_c: float      


class GPUMonitor:
    """
    Background NVML sampler. Thread-safe start/stop.

    Why a separate thread: the benchmark loop is GPU-bound, and we want
    samples interleaved with inference, not blocking it.
    """

    def __init__(self, device_index: int = 0, sample_hz: float = 10.0):
        if not NVML_AVAILABLE:
            raise RuntimeError(
                "pynvml not installed. Run: pip install nvidia-ml-py"
            )

        self.device_index = device_index
        self.sample_interval = 1.0 / sample_hz   
        self._samples: List[GPUSample] = []
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._handle = None
        self._start_time: float = 0.0

    def _init_nvml(self) -> None:
        """Lazy NVML init — done in start() so failures surface clearly."""
        pynvml.nvmlInit()
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)

    def _shutdown_nvml(self) -> None:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass  

    def _sample_loop(self) -> None:
        """Sampler thread body — runs until stop_event is set."""
        while not self._stop_event.is_set():
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(self._handle)
                mem = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                temp = pynvml.nvmlDeviceGetTemperature(
                    self._handle, pynvml.NVML_TEMPERATURE_GPU
                )

                self._samples.append(GPUSample(
                    timestamp=time.monotonic() - self._start_time,
                    gpu_util_pct=float(util.gpu),
                    mem_util_pct=float(util.memory),
                    mem_used_mb=mem.used / (1024 ** 2),
                    mem_total_mb=mem.total / (1024 ** 2),
                    temperature_c=float(temp),
                ))
            except Exception:
                
                pass

            self._stop_event.wait(self.sample_interval)

    def start(self) -> None:
        """Begin background sampling."""
        self._init_nvml()
        self._samples.clear()
        self._stop_event.clear()
        self._start_time = time.monotonic()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop sampling and join the thread."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._shutdown_nvml()

    def summary(self) -> Dict[str, Any]:
        """
        Aggregate samples into summary statistics.

        We discard the first 0.5s of samples to avoid the "ramp-up" period
        where GPU util may not yet reflect steady-state inference load.
        """
        if not self._samples:
            return {
                "gpu_util_mean_pct": 0.0,
                "gpu_util_max_pct": 0.0,
                "vram_used_peak_mb": 0.0,
                "vram_used_mean_mb": 0.0,
                "temp_max_c": 0.0,
                "n_samples": 0,
            }

        
        steady = [s for s in self._samples if s.timestamp > 0.5]
        if not steady:
            steady = self._samples  

        gpu_utils = [s.gpu_util_pct for s in steady]
        vram_used = [s.mem_used_mb for s in steady]
        temps = [s.temperature_c for s in steady]

        return {
            "gpu_util_mean_pct": sum(gpu_utils) / len(gpu_utils),
            "gpu_util_max_pct": max(gpu_utils),
            "vram_used_peak_mb": max(vram_used),
            "vram_used_mean_mb": sum(vram_used) / len(vram_used),
            "temp_max_c": max(temps),
            "n_samples": len(steady),
        }