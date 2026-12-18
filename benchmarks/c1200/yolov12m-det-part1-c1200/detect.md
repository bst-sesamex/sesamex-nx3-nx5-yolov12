# YOLOv12 · `yolov12m-det-part1-c1200`

Object detection · NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `yolov12m-det` · part 1 of 2 (`part1`)

Parts in execution order: **`yolov12m-det-part1-c1200`** → [`yolov12m-det-part2-c1200`](../../../benchmarks/c1200/yolov12m-det-part2-c1200/detect.md)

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
| Latency (median) | **81.034 ms** (rounds: 81.034, 81.008, 81.049 ms, 8 inferences per round) |
| Equivalent rate | **12.34 FPS** |
| Probe latency | 81.016 ms |
| NPU memory | 273.8 MiB (weights 12.9 MiB, internal 255.4 MiB, I/O 5.5 MiB) |
| Stability | 62 inferences in 5.05 s, 0 failures |
| `yolov12m-det` (each package once) | **92.857 ms / 10.77 FPS** |
| Model UID | `0xca7ce562` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

### Previously reported accuracy

| Metric | Value |
|---|---|
| Accuracy (whole model, INT8) | box mAP50-95 0.508 on COCO val2017 (first 200 images) |
| FP32 reference (ONNX Runtime, same images) | box mAP50-95 0.549 |

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `images` | 1x3x640x640 | UINT8 | RGB888P | WHD |
| outputs | 3 tensors | | | |

## Package

Directory `model/c1200/yolov12m-det-part1-c1200/`, compiled from [`conversion/configs/c1200/yolov12m-det-part1-c1200/detect.yaml`](../../../conversion/configs/c1200/yolov12m-det-part1-c1200/detect.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `weights.bin` | 13,496,832 | `2f0539f619feb3718c98dbf00602de23dfd859ea45fa980fa4306489e3a8bbf8` |
| `yolov12m-det-part1.ModelGraph.bin` | 1,616 | `9407ab85dc977a0643f803a54ba3eba493c814eee6266e212733705052b1d0b5` |
| `yolov12m-det-part1.ModelGraph.bin.txt` | 28,367 | `5325653c3886bac78db3faf555132f79ffe7cd8ae1124adcf3529d78b4460cac` |
| `yolov12m-det-part1.meta` | 2,674 | `dee39f82dea09dd173156474efc86b0eed537afff9970eb633740ad2fd3f1e96` |
| `yolov12m-det-part1.sdag.bin` | 263,168 | `147148dad559b87112a58b45c1f702d48a4a7eb6f567511be7e5bf37ec8dee97` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 yolov12m-det
sh tools/benchmark.sh yolov12m-det --chip c1200
```
