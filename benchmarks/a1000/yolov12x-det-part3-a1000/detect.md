# YOLOv12 · `yolov12x-det-part3-a1000`

Object detection · NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `yolov12x-det` · part 3 of 3 (`part3`)

Parts in execution order: [`yolov12x-det-part1-a1000`](../../../benchmarks/a1000/yolov12x-det-part1-a1000/detect.md) → [`yolov12x-det-part2-a1000`](../../../benchmarks/a1000/yolov12x-det-part2-a1000/detect.md) → **`yolov12x-det-part3-a1000`**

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
| Latency (median) | **36.805 ms** (rounds: 36.791, 36.805, 36.805 ms, 20 inferences per round) |
| Equivalent rate | **27.17 FPS** |
| Probe latency | 36.785 ms |
| NPU memory | 170.6 MiB (weights 25.5 MiB, internal 136.7 MiB, I/O 8.5 MiB) |
| Stability | 129 inferences in 5.02 s, 0 failures |
| `yolov12x-det` (each package once) | **407.647 ms / 2.45 FPS** |
| Model UID | `0xcc62d5f5` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

### Previously reported accuracy

| Metric | Value |
|---|---|
| Accuracy (whole model, INT8) | box mAP50-95 0.531 on COCO val2017 (first 200 images) |
| FP32 reference (ONNX Runtime, same images) | box mAP50-95 0.586 |

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `p5` | 1x768x20x20 | INT8 | DEFAULT | DWH |
| input `p4` | 1x768x40x40 | INT8 | DEFAULT | DWH |
| input `p3` | 1x768x80x80 | INT8 | DEFAULT | DWH |
| outputs | 3 tensors | | | |

## Package

Directory `model/a1000/yolov12x-det-part3-a1000/`, compiled from [`conversion/configs/a1000/yolov12x-det-part3-a1000/detect.yaml`](../../../conversion/configs/a1000/yolov12x-det-part3-a1000/detect.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `weights.bin` | 26,690,688 | `e0a99346aa9b0f697b500d36bc14e10a3572c9f245e4b96d545eae007fe052ab` |
| `yolov12x-det-part3.ModelGraph.bin` | 1,392 | `e4e36620747de4f2ee393b08f8b7ebc71e84b09bd890d4c0888ab3f1905f60b3` |
| `yolov12x-det-part3.ModelGraph.bin.txt` | 25,018 | `13ce864363010097e34dbcac8d4cc229a9c86a11808edf5ae08d8e02097632e0` |
| `yolov12x-det-part3.meta` | 3,822 | `4b548018d7a36d3b9b2380a0b3be86ab8b6ede4b06651a6154d2661d9e92821e` |
| `yolov12x-det-part3.sdag.bin` | 206,080 | `04d3ce2b033c9a2e38095d5da1a6e315ccab0f1c8f11543110e6a668728f2468` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 yolov12x-det
sh tools/benchmark.sh yolov12x-det --chip a1000
```
