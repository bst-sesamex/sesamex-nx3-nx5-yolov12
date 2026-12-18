# YOLOv12 · `yolov12l-det-part3-c1200`

Object detection · NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `yolov12l-det` · part 3 of 3 (`part3`)

Parts in execution order: [`yolov12l-det-part1-c1200`](../../../benchmarks/c1200/yolov12l-det-part1-c1200/detect.md) → [`yolov12l-det-part2-c1200`](../../../benchmarks/c1200/yolov12l-det-part2-c1200/detect.md) → **`yolov12l-det-part3-c1200`**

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
| Latency (median) | **15.743 ms** (rounds: 15.752, 15.736, 15.743 ms, 20 inferences per round) |
| Equivalent rate | **63.52 FPS** |
| Probe latency | 15.710 ms |
| NPU memory | 109.0 MiB (weights 11.5 MiB, internal 91.1 MiB, I/O 6.4 MiB) |
| Stability | 304 inferences in 5.02 s, 0 failures |
| `yolov12l-det` (each package once) | **165.199 ms / 6.05 FPS** |
| Model UID | `0x149b2954` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

### Previously reported accuracy

| Metric | Value |
|---|---|
| Accuracy (whole model, INT8) | box mAP50-95 0.514 on COCO val2017 (first 200 images) |
| FP32 reference (ONNX Runtime, same images) | box mAP50-95 0.557 |

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `p5` | 1x512x20x20 | INT8 | DEFAULT | DWH |
| input `p4` | 1x512x40x40 | INT8 | DEFAULT | DWH |
| input `p3` | 1x512x80x80 | INT8 | DEFAULT | DWH |
| outputs | 3 tensors | | | |

## Package

Directory `model/c1200/yolov12l-det-part3-c1200/`, compiled from [`conversion/configs/c1200/yolov12l-det-part3-c1200/detect.yaml`](../../../conversion/configs/c1200/yolov12l-det-part3-c1200/detect.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `weights.bin` | 12,029,696 | `b6e66153c34de00dd0c44a96fde31dc091d5b2e90b21a6b3caf7afa8a6ceb72d` |
| `yolov12l-det-part3.ModelGraph.bin` | 1,392 | `e4e36620747de4f2ee393b08f8b7ebc71e84b09bd890d4c0888ab3f1905f60b3` |
| `yolov12l-det-part3.ModelGraph.bin.txt` | 25,018 | `13ce864363010097e34dbcac8d4cc229a9c86a11808edf5ae08d8e02097632e0` |
| `yolov12l-det-part3.meta` | 3,817 | `d50e0658d539aa618f7b651915a2e5e481aaa0d92f7686f1c42ce4eb0765440e` |
| `yolov12l-det-part3.sdag.bin` | 123,136 | `d6fc9a0818ab73358de3cedc6932761126a35e931705ff597b950a5553a3a696` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 yolov12l-det
sh tools/benchmark.sh yolov12l-det --chip c1200
```
