# YOLOv12 · `yolov12x-det-part2-c1200`

Object detection · NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `yolov12x-det` · part 2 of 3 (`part2`)

Parts in execution order: [`yolov12x-det-part1-c1200`](../../../benchmarks/c1200/yolov12x-det-part1-c1200/detect.md) → **`yolov12x-det-part2-c1200`** → [`yolov12x-det-part3-c1200`](../../../benchmarks/c1200/yolov12x-det-part3-c1200/detect.md)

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
| Latency (median) | **44.727 ms** (rounds: 44.749, 44.727, 44.711 ms, 20 inferences per round) |
| Equivalent rate | **22.36 FPS** |
| Probe latency | 44.691 ms |
| NPU memory | 122.6 MiB (weights 17.0 MiB, internal 104.2 MiB, I/O 1.5 MiB) |
| Stability | 112 inferences in 5.03 s, 0 failures |
| `yolov12x-det` (each package once) | **244.030 ms / 4.10 FPS** |
| Model UID | `0x60362c7a` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

### Previously reported accuracy

| Metric | Value |
|---|---|
| Accuracy (whole model, INT8) | box mAP50-95 0.525 on COCO val2017 (first 200 images) |
| FP32 reference (ONNX Runtime, same images) | box mAP50-95 0.586 |

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `p4` | 1x768x40x40 | INT8 | DEFAULT | DWH |
| outputs | 1 tensor | | | |

## Package

Directory `model/c1200/yolov12x-det-part2-c1200/`, compiled from [`conversion/configs/c1200/yolov12x-det-part2-c1200/detect.yaml`](../../../conversion/configs/c1200/yolov12x-det-part2-c1200/detect.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `weights.bin` | 17,794,560 | `d19ee0f58bea8b94713b006b7d101e5fdd93602661d3851f2848a90bef0011b5` |
| `yolov12x-det-part2.ModelGraph.bin` | 1,424 | `1e8ed2a217c54e2c541dd28f781789c61f99abae8dd3843c3b7632654bec7820` |
| `yolov12x-det-part2.ModelGraph.bin.txt` | 24,794 | `dd921b0a5b1c9daaa55946d059e8aba244c7d63042231f14d8ef7a8aa0b08206` |
| `yolov12x-det-part2.meta` | 1,557 | `77054bc0d5f8b12aa92538720ba8d2d86566c22532edcb69684d05e4077210d6` |
| `yolov12x-det-part2.sdag.bin` | 177,664 | `c7bf8ac287e30d9b6c82885c2a3549e6b149dd9d374417a647ff65d80a18c98e` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 yolov12x-det
sh tools/benchmark.sh yolov12x-det --chip c1200
```
