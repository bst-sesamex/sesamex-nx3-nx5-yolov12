# YOLOv12 · `yolov12x-det-part1-a1000`

Object detection · NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `yolov12x-det` · part 1 of 3 (`part1`)

Parts in execution order: **`yolov12x-det-part1-a1000`** → [`yolov12x-det-part2-a1000`](../../../benchmarks/a1000/yolov12x-det-part2-a1000/detect.md) → [`yolov12x-det-part3-a1000`](../../../benchmarks/a1000/yolov12x-det-part3-a1000/detect.md)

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
| Latency (median) | **293.469 ms** (rounds: 293.469, 293.444, 293.587 ms, 8 inferences per round) |
| Equivalent rate | **3.41 FPS** |
| Probe latency | 293.468 ms |
| NPU memory | 498.5 MiB (weights 20.3 MiB, internal 471.2 MiB, I/O 7.0 MiB) |
| Stability | 18 inferences in 5.29 s, 0 failures |
| `yolov12x-det` (each package once) | **407.647 ms / 2.45 FPS** |
| Model UID | `0x164690db` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

### Previously reported accuracy

| Metric | Value |
|---|---|
| Accuracy (whole model, INT8) | box mAP50-95 0.531 on COCO val2017 (first 200 images) |
| FP32 reference (ONNX Runtime, same images) | box mAP50-95 0.586 |

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `images` | 1x3x640x640 | UINT8 | RGB888P | WHD |
| outputs | 2 tensors | | | |

## Package

Directory `model/a1000/yolov12x-det-part1-a1000/`, compiled from [`conversion/configs/a1000/yolov12x-det-part1-a1000/detect.yaml`](../../../conversion/configs/a1000/yolov12x-det-part1-a1000/detect.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `weights.bin` | 21,282,176 | `efaa28b6157adf8aff2cf82fe78ac688aff803f24f1df2d82b56c28b5a58aa0e` |
| `yolov12x-det-part1.ModelGraph.bin` | 1,952 | `50df1faff0dab8a87ab14a01f916e268c1f47d0e3bfccc9fbc74b49d9cd6c79d` |
| `yolov12x-det-part1.ModelGraph.bin.txt` | 34,540 | `cbf2377ecc2a05b7546cf65847c7ccd4dcd55b3bf377ddebfbe296b10b6c535a` |
| `yolov12x-det-part1.meta` | 2,113 | `6175982a9a07fdfb35e1a2b98f92076b72dee496d972964597a11f00e4a17480` |
| `yolov12x-det-part1.sdag.bin` | 518,656 | `a01759b406f0b991ddac12e59a415ac92fce949c558a44aea75013396674608d` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 yolov12x-det
sh tools/benchmark.sh yolov12x-det --chip a1000
```
