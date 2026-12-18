# YOLOv12 · `yolov12l-det-part1-c1200`

Object detection · NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `yolov12l-det` · part 1 of 3 (`part1`)

Parts in execution order: **`yolov12l-det-part1-c1200`** → [`yolov12l-det-part2-c1200`](../../../benchmarks/c1200/yolov12l-det-part2-c1200/detect.md) → [`yolov12l-det-part3-c1200`](../../../benchmarks/c1200/yolov12l-det-part3-c1200/detect.md)

## Test environment

| Item | Value |
|---|---|
| Board | Aura · NX-5 (C1200) |
| System | BST OS `V2.1.1_20261210-224245_391612`, kernel `6.1.64-rt17` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.2.3`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **119.599 ms** (rounds: 119.632, 119.599, 119.596 ms, 8 inferences per round) |
| Equivalent rate | **8.36 FPS** |
| Probe latency | 119.515 ms |
| NPU memory | 369.2 MiB (weights 9.9 MiB, internal 354.2 MiB, I/O 5.1 MiB) |
| Stability | 42 inferences in 5.04 s, 0 failures |
| `yolov12l-det` (each package once) | **165.199 ms / 6.05 FPS** |
| Model UID | `0x96c31646` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

### Previously reported accuracy

| Metric | Value |
|---|---|
| Accuracy (whole model, INT8) | box mAP50-95 0.514 on COCO val2017 (first 200 images) |
| FP32 reference (ONNX Runtime, same images) | box mAP50-95 0.557 |

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `images` | 1x3x640x640 | UINT8 | RGB888P | WHD |
| outputs | 2 tensors | | | |

## Package

Directory `model/c1200/yolov12l-det-part1-c1200/`, compiled from [`conversion/configs/c1200/yolov12l-det-part1-c1200/detect.yaml`](../../../conversion/configs/c1200/yolov12l-det-part1-c1200/detect.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `weights.bin` | 10,374,912 | `4f0a7ac201d1456e7aafe7bc526271a1682f77b4363a61a4f48a44b3f59e695b` |
| `yolov12l-det-part1.ModelGraph.bin` | 1,824 | `b9506dd488071de4091e29d6d3c8728e0d4d1d7d17d167fedee214f81285d280` |
| `yolov12l-det-part1.ModelGraph.bin.txt` | 32,218 | `11cf8a65b720635fd916910d5f697393cb56a6085060c3b3249eb6b5807419d8` |
| `yolov12l-det-part1.meta` | 2,112 | `9e714f6432c5c0918511a228c1d0b90ad6b17ffa5efe35dda430dff5d3c5f3ed` |
| `yolov12l-det-part1.sdag.bin` | 368,640 | `1acd7dc14051d9ac5a91c331fafbf3dc985f37f5b1db043eabb3f2add570e453` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 yolov12l-det
sh tools/benchmark.sh yolov12l-det --chip c1200
```
