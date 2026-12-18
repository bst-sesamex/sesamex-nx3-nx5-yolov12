# YOLOv12 · `yolov12m-det-part2-a1000`

Object detection · NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `yolov12m-det` · part 2 of 2 (`part2`)

Parts in execution order: [`yolov12m-det-part1-a1000`](../../../benchmarks/a1000/yolov12m-det-part1-a1000/detect.md) → **`yolov12m-det-part2-a1000`**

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
| Latency (median) | **18.782 ms** (rounds: 18.775, 18.793, 18.782 ms, 20 inferences per round) |
| Equivalent rate | **53.24 FPS** |
| Probe latency | 18.698 ms |
| NPU memory | 84.4 MiB (weights 8.8 MiB, internal 69.2 MiB, I/O 6.4 MiB) |
| Stability | 248 inferences in 5.01 s, 0 failures |
| `yolov12m-det` (each package once) | **140.346 ms / 7.13 FPS** |
| Model UID | `0xf4d5d4e2` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

### Previously reported accuracy

| Metric | Value |
|---|---|
| Accuracy (whole model, INT8) | box mAP50-95 0.506 on COCO val2017 (first 200 images) |
| FP32 reference (ONNX Runtime, same images) | box mAP50-95 0.549 |

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `p5` | 1x512x20x20 | INT8 | DEFAULT | DWH |
| input `p4` | 1x512x40x40 | INT8 | DEFAULT | DWH |
| input `p3` | 1x512x80x80 | INT8 | DEFAULT | DWH |
| outputs | 3 tensors | | | |

## Package

Directory `model/a1000/yolov12m-det-part2-a1000/`, compiled from [`conversion/configs/a1000/yolov12m-det-part2-a1000/detect.yaml`](../../../conversion/configs/a1000/yolov12m-det-part2-a1000/detect.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `weights.bin` | 9,232,128 | `516506f6822687e2ee9f59470d3d351fe01965ef3fbc9202d4258fc174e9fbbf` |
| `yolov12m-det-part2.ModelGraph.bin` | 976 | `1d3a52c41c00fc589a6353d6e0997194a44daaed542da141fda8c0b1db8631c6` |
| `yolov12m-det-part2.ModelGraph.bin.txt` | 17,324 | `e066ac0d2484e45fa1f9f890c75aaec3a0d408dc664244698c46c91d4bdd16a2` |
| `yolov12m-det-part2.meta` | 3,816 | `80a012ed248140aaad950dacb08d43ec5df1d836e387f20436d3238249338403` |
| `yolov12m-det-part2.sdag.bin` | 136,448 | `d16800cc93463bc90129af502f38bbd35ce2163c3a846f1f3f9d81fa2946e805` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 yolov12m-det
sh tools/benchmark.sh yolov12m-det --chip a1000
```
