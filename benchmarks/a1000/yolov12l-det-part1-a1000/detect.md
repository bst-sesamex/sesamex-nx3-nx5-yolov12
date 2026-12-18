# YOLOv12 · `yolov12l-det-part1-a1000`

Object detection · NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `yolov12l-det` · part 1 of 3 (`part1`)

Parts in execution order: **`yolov12l-det-part1-a1000`** → [`yolov12l-det-part2-a1000`](../../../benchmarks/a1000/yolov12l-det-part2-a1000/detect.md) → [`yolov12l-det-part3-a1000`](../../../benchmarks/a1000/yolov12l-det-part3-a1000/detect.md)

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
| Latency (median) | **181.879 ms** (rounds: 181.879, 181.875, 182.037 ms, 8 inferences per round) |
| Equivalent rate | **5.50 FPS** |
| Probe latency | 181.948 ms |
| NPU memory | 307.9 MiB (weights 9.9 MiB, internal 293.0 MiB, I/O 5.1 MiB) |
| Stability | 28 inferences in 5.11 s, 0 failures |
| `yolov12l-det` (each package once) | **247.654 ms / 4.04 FPS** |
| Model UID | `0x6119f88c` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

### Previously reported accuracy

| Metric | Value |
|---|---|
| Accuracy (whole model, INT8) | box mAP50-95 0.512 on COCO val2017 (first 200 images) |
| FP32 reference (ONNX Runtime, same images) | box mAP50-95 0.557 |

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `images` | 1x3x640x640 | UINT8 | RGB888P | WHD |
| outputs | 2 tensors | | | |

## Package

Directory `model/a1000/yolov12l-det-part1-a1000/`, compiled from [`conversion/configs/a1000/yolov12l-det-part1-a1000/detect.yaml`](../../../conversion/configs/a1000/yolov12l-det-part1-a1000/detect.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `weights.bin` | 10,374,912 | `699db466b3e287fc502722dfd8c996bfb8ad3e81fbad8a84ffe64ceb3b065252` |
| `yolov12l-det-part1.ModelGraph.bin` | 1,824 | `b9506dd488071de4091e29d6d3c8728e0d4d1d7d17d167fedee214f81285d280` |
| `yolov12l-det-part1.ModelGraph.bin.txt` | 32,218 | `11cf8a65b720635fd916910d5f697393cb56a6085060c3b3249eb6b5807419d8` |
| `yolov12l-det-part1.meta` | 2,114 | `a91d2e2a7d449e049350ad87fe793ef366ba85d06dccc42788c4347e717c7aef` |
| `yolov12l-det-part1.sdag.bin` | 383,744 | `e403a46aa9ca23a6ed51a297cd4f55549932e8121b7760f61e1970b31c31a225` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 yolov12l-det
sh tools/benchmark.sh yolov12l-det --chip a1000
```
