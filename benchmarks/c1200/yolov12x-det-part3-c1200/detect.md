# YOLOv12 · `yolov12x-det-part3-c1200`

Object detection · NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `yolov12x-det` · part 3 of 3 (`part3`)

Parts in execution order: [`yolov12x-det-part1-c1200`](../../../benchmarks/c1200/yolov12x-det-part1-c1200/detect.md) → [`yolov12x-det-part2-c1200`](../../../benchmarks/c1200/yolov12x-det-part2-c1200/detect.md) → **`yolov12x-det-part3-c1200`**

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
| Latency (median) | **23.174 ms** (rounds: 23.174, 23.181, 23.148 ms, 20 inferences per round) |
| Equivalent rate | **43.15 FPS** |
| Probe latency | 23.118 ms |
| NPU memory | 179.4 MiB (weights 25.5 MiB, internal 145.5 MiB, I/O 8.5 MiB) |
| Stability | 207 inferences in 5.01 s, 0 failures |
| `yolov12x-det` (each package once) | **244.030 ms / 4.10 FPS** |
| Model UID | `0x8a27559a` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

### Previously reported accuracy

| Metric | Value |
|---|---|
| Accuracy (whole model, INT8) | box mAP50-95 0.525 on COCO val2017 (first 200 images) |
| FP32 reference (ONNX Runtime, same images) | box mAP50-95 0.586 |

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `p5` | 1x768x20x20 | INT8 | DEFAULT | DWH |
| input `p4` | 1x768x40x40 | INT8 | DEFAULT | DWH |
| input `p3` | 1x768x80x80 | INT8 | DEFAULT | DWH |
| outputs | 3 tensors | | | |

## Package

Directory `model/c1200/yolov12x-det-part3-c1200/`, compiled from [`conversion/configs/c1200/yolov12x-det-part3-c1200/detect.yaml`](../../../conversion/configs/c1200/yolov12x-det-part3-c1200/detect.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `weights.bin` | 26,690,688 | `fb1a3ef540fff0e9177412c9d099c6ef317ff08743a76e162704232e1b8bd60a` |
| `yolov12x-det-part3.ModelGraph.bin` | 1,392 | `e4e36620747de4f2ee393b08f8b7ebc71e84b09bd890d4c0888ab3f1905f60b3` |
| `yolov12x-det-part3.ModelGraph.bin.txt` | 25,018 | `13ce864363010097e34dbcac8d4cc229a9c86a11808edf5ae08d8e02097632e0` |
| `yolov12x-det-part3.meta` | 3,819 | `63bebddda8ffb46eee2064bc4439f878f9bc801e046dbc22f561cd46fceeaeee` |
| `yolov12x-det-part3.sdag.bin` | 123,904 | `12ec5c22a326eeb6093cfa748f6ce6fe38a8834bdc8dcd9ed6300447f5826f28` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 yolov12x-det
sh tools/benchmark.sh yolov12x-det --chip c1200
```
