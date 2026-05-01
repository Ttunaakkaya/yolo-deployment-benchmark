# YOLO Deployment Benchmark

GPU benchmarking suite for YOLO inference (deployment-only, no training).

## Goal
Measure how **batch size**, **input resolution**, **multi-instance parallelism**, and **precision (fp16/fp32)** affect:
- Mean latency (ms/image)
- P95 latency
- Throughput (img/sec)
- GPU utilization (%)
- VRAM usage (MB)


## Models (run sequentially, one at a time)
1. YOLOv8m-seg
2. YOLO26m 

## Process
- **Warm-up:** 50 inferences (not counted)
- **Measurement:** 500 inferences per scenario
- **Repeats:** 3 runs per scenario, mean ± std reported
- **CUDA sync** before/after every timed block
- **cudnn.benchmark = True** for stable autotune
- **Random tensor input** (held in VRAM, no I/O cost)

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Run benchmark for a model
python scripts/run_benchmark.py --config configs/yolov8m-seg.yaml --vram-budget-gb 14

# Dry-run (preview matrix without executing)
python scripts/run_benchmark.py --config configs/yolov8m-seg.yaml --dry-run
```
