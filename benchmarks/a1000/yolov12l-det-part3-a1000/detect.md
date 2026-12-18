# YOLOv12 · `yolov12l-det-part3-a1000`

Object detection · NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `yolov12l-det` · part 3 of 3 (`part3`)

Parts in execution order: [`yolov12l-det-part1-a1000`](../../../benchmarks/a1000/yolov12l-det-part1-a1000/detect.md) → [`yolov12l-det-part2-a1000`](../../../benchmarks/a1000/yolov12l-det-part2-a1000/detect.md) → **`yolov12l-det-part3-a1000`**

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
| Latency (median) | **25.499 ms** (rounds: 25.497, 25.520, 25.499 ms, 20 inferences per round) |
| Equivalent rate | **39.22 FPS** |
| Probe latency | 25.450 ms |
| NPU memory | 108.6 MiB (weights 11.5 MiB, internal 90.8 MiB, I/O 6.4 MiB) |
| Stability | 186 inferences in 5.01 s, 0 failures |
| `yolov12l-det` (each package once) | **247.654 ms / 4.04 FPS** |
| Model UID | `0xf1427ec3` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

### Previously reported accuracy

| Metric | Value |
|---|---|
| Accuracy (whole model, INT8) | box mAP50-95 0.512 on COCO val2017 (first 200 images) |
| FP32 reference (ONNX Runtime, same images) | box mAP50-95 0.557 |

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `p5` | 1x512x20x20 | INT8 | DEFAULT | DWH |
| input `p4` | 1x512x40x40 | INT8 | DEFAULT | DWH |
| input `p3` | 1x512x80x80 | INT8 | DEFAULT | DWH |
| outputs | 3 tensors | | | |

## Package

Directory `model/a1000/yolov12l-det-part3-a1000/`, compiled from [`conversion/configs/a1000/yolov12l-det-part3-a1000/detect.yaml`](../../../conversion/configs/a1000/yolov12l-det-part3-a1000/detect.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `weights.bin` | 12,029,696 | `d6c0a4b9960d4c5094aac8fe426d55cc3551aa00ac2e524bf56eef214aa3ac30` |
| `yolov12l-det-part3.ModelGraph.bin` | 1,392 | `e4e36620747de4f2ee393b08f8b7ebc71e84b09bd890d4c0888ab3f1905f60b3` |
| `yolov12l-det-part3.ModelGraph.bin.txt` | 25,018 | `13ce864363010097e34dbcac8d4cc229a9c86a11808edf5ae08d8e02097632e0` |
| `yolov12l-det-part3.meta` | 3,821 | `4ce7ba3f03923a5282891480daf5c8ac224399d100163765f3a454e358c41316` |
| `yolov12l-det-part3.sdag.bin` | 205,312 | `a351c658e68475e207bc22b8ea2a66b1e2d5b1e9add359b3f2107b803bcc1421` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 yolov12l-det
sh tools/benchmark.sh yolov12l-det --chip a1000
```
