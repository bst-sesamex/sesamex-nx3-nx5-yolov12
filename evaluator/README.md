English | [简体中文](./README_cn.md)

# YOLOv12 evaluation

This document describes how the performance and accuracy figures of this repository are produced.

## Prerequisites

- Board: NX-3000-D08-M or NX-5000-D16-M with libbsnnrt 0.13.0 and PyBSNN.
- Model packages under `model/<chip>/` checked with `sh tools/verify.sh --chip <chip>`.
- For accuracy: Python 3 with numpy and opencv-python on the board; onnxruntime (FP32 reference) and pycocotools (COCO scoring) on a host PC.

## NPU inference benchmark

2026-12-18 · libbsnnrt 0.13.0 · firmware master-v8.0.0 · automatic engine selection.

| Board | System | Kernel | bstnpu driver |
|---|---|---|---|
| NX-3000-D08-M | 2.1.0_20261117-001338_371859 | 5.10.59+2.0.0-rt52 | 0.1.5 |
| NX-5000-D16-M | V2.1.1_20261210-224245_391612 | 6.1.64-rt17 | 0.2.3 |

Each package runs with random inputs and batch size 1. After one warm-up, a monotonic clock on the board measures only `bsnn_run` and `bsnn_wait`. Input copies, explicit memory synchronization and CPU pre- and post-processing are excluded. Each of three rounds averages N calls. The reported latency is the median of the three round means. Equivalent FPS is 1000 divided by latency in milliseconds. For split models, each package contributes its independently measured latency once. This sum excludes inter-stage processing and repeated calls. It does not measure full task throughput.

An independent two-call probe sets N to 50 below 15 ms, 20 from 15 to under 80 ms, 8 from 80 to under 300 ms, or 3 at 300 ms and above. Single-package rates use unrounded latency. Split estimates add the reported millisecond values. A separate stability test runs for at least five seconds and counts calls by completion status. Numbered links lead to the reports. Timing does not verify accuracy.

| Model | Packages | NX-3000-D08-M (ms / FPS) | NX-5000-D16-M (ms / FPS) |
|---|---:|---:|---:|
| `yolov12l-det` | 3 | 247.654 / 4.04 ([1](../benchmarks/a1000/yolov12l-det-part1-a1000/detect.md) [2](../benchmarks/a1000/yolov12l-det-part2-a1000/detect.md) [3](../benchmarks/a1000/yolov12l-det-part3-a1000/detect.md)) | 165.199 / 6.05 ([1](../benchmarks/c1200/yolov12l-det-part1-c1200/detect.md) [2](../benchmarks/c1200/yolov12l-det-part2-c1200/detect.md) [3](../benchmarks/c1200/yolov12l-det-part3-c1200/detect.md)) |
| `yolov12m-det` | 2 | 140.346 / 7.13 ([1](../benchmarks/a1000/yolov12m-det-part1-a1000/detect.md) [2](../benchmarks/a1000/yolov12m-det-part2-a1000/detect.md)) | 92.857 / 10.77 ([1](../benchmarks/c1200/yolov12m-det-part1-c1200/detect.md) [2](../benchmarks/c1200/yolov12m-det-part2-c1200/detect.md)) |
| `yolov12n-det` | 1 | 29.080 / 34.39 ([1](../benchmarks/a1000/yolov12n-det-a1000/detect.md)) | 23.406 / 42.72 ([1](../benchmarks/c1200/yolov12n-det-c1200/detect.md)) |
| `yolov12s-det` | 1 | 76.506 / 13.07 ([1](../benchmarks/a1000/yolov12s-det-a1000/detect.md)) | 49.934 / 20.03 ([1](../benchmarks/c1200/yolov12s-det-c1200/detect.md)) |
| `yolov12x-det` | 3 | 407.647 / 2.45 ([1](../benchmarks/a1000/yolov12x-det-part1-a1000/detect.md) [2](../benchmarks/a1000/yolov12x-det-part2-a1000/detect.md) [3](../benchmarks/a1000/yolov12x-det-part3-a1000/detect.md)) | 244.030 / 4.10 ([1](../benchmarks/c1200/yolov12x-det-part1-c1200/detect.md) [2](../benchmarks/c1200/yolov12x-det-part2-c1200/detect.md) [3](../benchmarks/c1200/yolov12x-det-part3-c1200/detect.md)) |

### Reproduce on the board

Install g++ with C++17 support and the libbsnnrt and libbsrpc development files on the board. Start Bash at the repository root and select the target platform.

```bash
CHIP=c1200  # NX-5000-D16-M: c1200, NX-3000-D08-M: a1000
sh tools/bench/build.sh
sh tools/verify.sh --chip "$CHIP" yolov12l-det
sh tools/benchmark.sh yolov12l-det --chip "$CHIP"
```

## Accuracy

| Model | Dataset | Metric | FP32 (ONNX Runtime) | NX-3000-D08-M (INT8) | NX-5000-D16-M (INT8) |
|-|-|-|-:|-:|-:|
| `yolov12l-det` | COCO val2017 (first 200 images) | box mAP50-95 | 0.557 | 0.512 | 0.514 |
| `yolov12m-det` | COCO val2017 (first 200 images) | box mAP50-95 | 0.549 | 0.506 | 0.508 |
| `yolov12n-det` | COCO val2017 (first 200 images) | box mAP50-95 | 0.401 | 0.386 | 0.381 |
| `yolov12s-det` | COCO val2017 (first 200 images) | box mAP50-95 | 0.505 | 0.464 | 0.470 |
| `yolov12x-det` | COCO val2017 (first 200 images) | box mAP50-95 | 0.586 | 0.531 | 0.525 |

### Datasets

- COCO: the first 200 images of val2017 sorted by file name, with the official annotations.

Datasets are not included in this repository; obtain them from their official sources under their licenses.

### Usage

```bash
read -r -p "COCO directory: " COCO
python3 evaluator/eval_yolo_det_coco.py --backend pybsnn --model model/c1200/yolov12m-det-part1-c1200 --images "$COCO"/val2017 --ann "$COCO"/annotations/instances_val2017.json --limit 200 --m2 model/c1200/yolov12m-det-part2-c1200
```

Run this FP32 example on the host from the repository root using the same data. The ONNX backend requires an unsplit float graph. For a split variant, use the export before partitioning and check the output layout. The first part alone is insufficient.

```bash
read -r -p "COCO directory: " COCO
python3 evaluator/eval_yolo_det_coco.py --backend onnx --model conversion/assets/yolov12s-det/yolov12s-det.onnx --images "$COCO"/val2017 --ann "$COCO"/annotations/instances_val2017.json --limit 200
```

## Files

- [`eval_yolo_det_coco.py`](./eval_yolo_det_coco.py): COCO val2017 mAP for YOLO detection models with raw per-stride heads.
