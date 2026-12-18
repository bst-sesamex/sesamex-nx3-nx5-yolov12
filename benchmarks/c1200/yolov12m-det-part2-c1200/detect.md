# YOLOv12 · `yolov12m-det-part2-c1200`

Object detection · NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `yolov12m-det` · part 2 of 2 (`part2`)

Parts in execution order: [`yolov12m-det-part1-c1200`](../../../benchmarks/c1200/yolov12m-det-part1-c1200/detect.md) → **`yolov12m-det-part2-c1200`**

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
| Latency (median) | **11.823 ms** (rounds: 11.821, 11.823, 11.831 ms, 50 inferences per round) |
| Equivalent rate | **84.58 FPS** |
| Probe latency | 11.784 ms |
| NPU memory | 84.8 MiB (weights 8.8 MiB, internal 69.5 MiB, I/O 6.4 MiB) |
| Stability | 398 inferences in 5.01 s, 0 failures |
| `yolov12m-det` (each package once) | **92.857 ms / 10.77 FPS** |
| Model UID | `0x7b1b97cd` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

### Previously reported accuracy

| Metric | Value |
|---|---|
| Accuracy (whole model, INT8) | box mAP50-95 0.508 on COCO val2017 (first 200 images) |
| FP32 reference (ONNX Runtime, same images) | box mAP50-95 0.549 |

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `p5` | 1x512x20x20 | INT8 | DEFAULT | DWH |
| input `p4` | 1x512x40x40 | INT8 | DEFAULT | DWH |
| input `p3` | 1x512x80x80 | INT8 | DEFAULT | DWH |
| outputs | 3 tensors | | | |

## Package

Directory `model/c1200/yolov12m-det-part2-c1200/`, compiled from [`conversion/configs/c1200/yolov12m-det-part2-c1200/detect.yaml`](../../../conversion/configs/c1200/yolov12m-det-part2-c1200/detect.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `weights.bin` | 9,232,128 | `9aaf8fc92c4320a9010b2b7efc7d251eb57b05c8282003d39d32dfc2a6b16220` |
| `yolov12m-det-part2.ModelGraph.bin` | 976 | `1d3a52c41c00fc589a6353d6e0997194a44daaed542da141fda8c0b1db8631c6` |
| `yolov12m-det-part2.ModelGraph.bin.txt` | 17,324 | `e066ac0d2484e45fa1f9f890c75aaec3a0d408dc664244698c46c91d4bdd16a2` |
| `yolov12m-det-part2.meta` | 3,813 | `093e97b438a3536c123add0ba7d5edc5f0da8fdc85d8ad3772ad292674883cc3` |
| `yolov12m-det-part2.sdag.bin` | 84,992 | `0842c83d06871258220e0ada3c11f4351117e93046c445856fb4ea24d8c52a2b` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 yolov12m-det
sh tools/benchmark.sh yolov12m-det --chip c1200
```
