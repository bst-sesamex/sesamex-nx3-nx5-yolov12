# YOLOv12 · `yolov12l-det-part2-c1200`

Object detection · NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `yolov12l-det` · part 2 of 3 (`part2`)

Parts in execution order: [`yolov12l-det-part1-c1200`](../../../benchmarks/c1200/yolov12l-det-part1-c1200/detect.md) → **`yolov12l-det-part2-c1200`** → [`yolov12l-det-part3-c1200`](../../../benchmarks/c1200/yolov12l-det-part3-c1200/detect.md)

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
| Latency (median) | **29.857 ms** (rounds: 29.859, 29.851, 29.857 ms, 20 inferences per round) |
| Equivalent rate | **33.49 FPS** |
| Probe latency | 29.991 ms |
| NPU memory | 72.1 MiB (weights 8.4 MiB, internal 62.7 MiB, I/O 1.0 MiB) |
| Stability | 167 inferences in 5.01 s, 0 failures |
| `yolov12l-det` (each package once) | **165.199 ms / 6.05 FPS** |
| Model UID | `0x23a1785c` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

### Previously reported accuracy

| Metric | Value |
|---|---|
| Accuracy (whole model, INT8) | box mAP50-95 0.514 on COCO val2017 (first 200 images) |
| FP32 reference (ONNX Runtime, same images) | box mAP50-95 0.557 |

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `p4` | 1x512x40x40 | INT8 | DEFAULT | DWH |
| outputs | 1 tensor | | | |

## Package

Directory `model/c1200/yolov12l-det-part2-c1200/`, compiled from [`conversion/configs/c1200/yolov12l-det-part2-c1200/detect.yaml`](../../../conversion/configs/c1200/yolov12l-det-part2-c1200/detect.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `weights.bin` | 8,811,520 | `2660a60b2aa4dcafce16bdace21faa3cd95641724e81d851da9cc64f9ccfe8d2` |
| `yolov12l-det-part2.ModelGraph.bin` | 1,296 | `178f2d677844689601bfc788a324668e8e1e3232c2761dc73043223b6a66a9d6` |
| `yolov12l-det-part2.ModelGraph.bin.txt` | 22,467 | `3818d486976de7e87cf0262fcff7259109b130aa362fef5a61d24c81dd37358e` |
| `yolov12l-det-part2.meta` | 1,554 | `6df8ecdb94de67e06a343072bb4d1e2b251cac13d89d44db11fe97816515475d` |
| `yolov12l-det-part2.sdag.bin` | 141,824 | `721a3f70470812c6e0032e800b04cdf648dfc84268c02e15c76b616930590e09` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 yolov12l-det
sh tools/benchmark.sh yolov12l-det --chip c1200
```
