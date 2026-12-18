# YOLOv12 · `yolov12x-det-part1-c1200`

Object detection · NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `yolov12x-det` · part 1 of 3 (`part1`)

Parts in execution order: **`yolov12x-det-part1-c1200`** → [`yolov12x-det-part2-c1200`](../../../benchmarks/c1200/yolov12x-det-part2-c1200/detect.md) → [`yolov12x-det-part3-c1200`](../../../benchmarks/c1200/yolov12x-det-part3-c1200/detect.md)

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
| Latency (median) | **176.129 ms** (rounds: 176.110, 176.172, 176.129 ms, 8 inferences per round) |
| Equivalent rate | **5.68 FPS** |
| Probe latency | 176.299 ms |
| NPU memory | 623.9 MiB (weights 20.3 MiB, internal 596.6 MiB, I/O 7.0 MiB) |
| Stability | 29 inferences in 5.12 s, 0 failures |
| `yolov12x-det` (each package once) | **244.030 ms / 4.10 FPS** |
| Model UID | `0xbb71bbeb` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

### Previously reported accuracy

| Metric | Value |
|---|---|
| Accuracy (whole model, INT8) | box mAP50-95 0.525 on COCO val2017 (first 200 images) |
| FP32 reference (ONNX Runtime, same images) | box mAP50-95 0.586 |

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `images` | 1x3x640x640 | UINT8 | RGB888P | WHD |
| outputs | 2 tensors | | | |

## Package

Directory `model/c1200/yolov12x-det-part1-c1200/`, compiled from [`conversion/configs/c1200/yolov12x-det-part1-c1200/detect.yaml`](../../../conversion/configs/c1200/yolov12x-det-part1-c1200/detect.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `weights.bin` | 21,282,176 | `0814b8b5e144e1e6d041d58a8aa664cdd5993ed86757e4182144e36c480f2f3b` |
| `yolov12x-det-part1.ModelGraph.bin` | 1,952 | `50df1faff0dab8a87ab14a01f916e268c1f47d0e3bfccc9fbc74b49d9cd6c79d` |
| `yolov12x-det-part1.ModelGraph.bin.txt` | 34,540 | `cbf2377ecc2a05b7546cf65847c7ccd4dcd55b3bf377ddebfbe296b10b6c535a` |
| `yolov12x-det-part1.meta` | 2,112 | `35a3f42a1955e35665da3ae5ba694a1ef668b785091e7596a1e8fed2097ab846` |
| `yolov12x-det-part1.sdag.bin` | 490,240 | `08a561bf8fe1778405ecb09b4316d934577b80ab0d7442e63c1c197d311b3929` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 yolov12x-det
sh tools/benchmark.sh yolov12x-det --chip c1200
```
