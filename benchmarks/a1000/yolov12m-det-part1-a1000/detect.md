# YOLOv12 · `yolov12m-det-part1-a1000`

Object detection · NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `yolov12m-det` · part 1 of 2 (`part1`)

Parts in execution order: **`yolov12m-det-part1-a1000`** → [`yolov12m-det-part2-a1000`](../../../benchmarks/a1000/yolov12m-det-part2-a1000/detect.md)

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
| Latency (median) | **121.564 ms** (rounds: 121.544, 121.810, 121.564 ms, 8 inferences per round) |
| Equivalent rate | **8.23 FPS** |
| Probe latency | 121.607 ms |
| NPU memory | 232.6 MiB (weights 12.9 MiB, internal 214.3 MiB, I/O 5.5 MiB) |
| Stability | 41 inferences in 5.00 s, 0 failures |
| `yolov12m-det` (each package once) | **140.346 ms / 7.13 FPS** |
| Model UID | `0xbd18691f` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

### Previously reported accuracy

| Metric | Value |
|---|---|
| Accuracy (whole model, INT8) | box mAP50-95 0.506 on COCO val2017 (first 200 images) |
| FP32 reference (ONNX Runtime, same images) | box mAP50-95 0.549 |

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `images` | 1x3x640x640 | UINT8 | RGB888P | WHD |
| outputs | 3 tensors | | | |

## Package

Directory `model/a1000/yolov12m-det-part1-a1000/`, compiled from [`conversion/configs/a1000/yolov12m-det-part1-a1000/detect.yaml`](../../../conversion/configs/a1000/yolov12m-det-part1-a1000/detect.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `weights.bin` | 13,496,832 | `04403b75430e0c9883634ba4696602a41dfeb7b797d0b1d84a2be5958f4583bd` |
| `yolov12m-det-part1.ModelGraph.bin` | 1,648 | `b48c36a907359fde34535c6bc4557d7358ea4626cea2ba469e88134444f43840` |
| `yolov12m-det-part1.ModelGraph.bin.txt` | 28,947 | `42adf180eef330702bcef263733ccd86f8d9684ffc96b8d12533d11a760c11f3` |
| `yolov12m-det-part1.meta` | 2,677 | `3971130f54179319176e49a8954957e353abce8aa0c54fbc303baeb47a6b013e` |
| `yolov12m-det-part1.sdag.bin` | 420,608 | `3d263ce0c72c776581c633909d9a1f48124a19d2d9a0a1cf0d836258944df2ae` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 yolov12m-det
sh tools/benchmark.sh yolov12m-det --chip a1000
```
