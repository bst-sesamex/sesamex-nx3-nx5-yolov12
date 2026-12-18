# YOLOv12 · `yolov12l-det-part2-a1000`

Object detection · NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `yolov12l-det` · part 2 of 3 (`part2`)

Parts in execution order: [`yolov12l-det-part1-a1000`](../../../benchmarks/a1000/yolov12l-det-part1-a1000/detect.md) → **`yolov12l-det-part2-a1000`** → [`yolov12l-det-part3-a1000`](../../../benchmarks/a1000/yolov12l-det-part3-a1000/detect.md)

## Test environment

| Item | Value |
|---|---|
| Board | Kalos · NX-3 (A1000) |
| System | BST OS `2.1.0_20261117-001338_371859`, kernel `5.10.59+2.0.0-rt52` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.1.5`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **40.276 ms** (rounds: 40.285, 40.272, 40.276 ms, 20 inferences per round) |
| Equivalent rate | **24.83 FPS** |
| Probe latency | 40.279 ms |
| NPU memory | 57.3 MiB (weights 8.4 MiB, internal 47.9 MiB, I/O 1.0 MiB) |
| Stability | 124 inferences in 5.02 s, 0 failures |
| `yolov12l-det` (each package once) | **247.654 ms / 4.04 FPS** |
| Model UID | `0x8c74dd80` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

### Previously reported accuracy

| Metric | Value |
|---|---|
| Accuracy (whole model, INT8) | box mAP50-95 0.512 on COCO val2017 (first 200 images) |
| FP32 reference (ONNX Runtime, same images) | box mAP50-95 0.557 |

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `p4` | 1x512x40x40 | INT8 | DEFAULT | DWH |
| outputs | 1 tensor | | | |

## Package

Directory `model/a1000/yolov12l-det-part2-a1000/`, compiled from [`conversion/configs/a1000/yolov12l-det-part2-a1000/detect.yaml`](../../../conversion/configs/a1000/yolov12l-det-part2-a1000/detect.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `weights.bin` | 8,811,520 | `de11f96e662242dd5744a036f42fd173e47d1ae49e8e0f0d4ae506b9a47a7516` |
| `yolov12l-det-part2.ModelGraph.bin` | 1,296 | `178f2d677844689601bfc788a324668e8e1e3232c2761dc73043223b6a66a9d6` |
| `yolov12l-det-part2.ModelGraph.bin.txt` | 22,467 | `3818d486976de7e87cf0262fcff7259109b130aa362fef5a61d24c81dd37358e` |
| `yolov12l-det-part2.meta` | 1,557 | `8cc424d4f0700b60f7674ae6fa3d08a7cda1e1c8d4b763070ecdfd27a259ff32` |
| `yolov12l-det-part2.sdag.bin` | 141,824 | `e35e07774c9623c727b476374a0929fb0ccafa81e928faba2620f15725de398d` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 yolov12l-det
sh tools/benchmark.sh yolov12l-det --chip a1000
```
