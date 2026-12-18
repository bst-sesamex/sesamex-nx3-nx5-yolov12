# YOLOv12 · `yolov12x-det-part2-a1000`

Object detection · NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `yolov12x-det` · part 2 of 3 (`part2`)

Parts in execution order: [`yolov12x-det-part1-a1000`](../../../benchmarks/a1000/yolov12x-det-part1-a1000/detect.md) → **`yolov12x-det-part2-a1000`** → [`yolov12x-det-part3-a1000`](../../../benchmarks/a1000/yolov12x-det-part3-a1000/detect.md)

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
| Latency (median) | **77.373 ms** (rounds: 77.373, 77.370, 77.376 ms, 20 inferences per round) |
| Equivalent rate | **12.92 FPS** |
| Probe latency | 77.477 ms |
| NPU memory | 100.3 MiB (weights 17.0 MiB, internal 81.9 MiB, I/O 1.5 MiB) |
| Stability | 65 inferences in 5.05 s, 0 failures |
| `yolov12x-det` (each package once) | **407.647 ms / 2.45 FPS** |
| Model UID | `0x460d1cf4` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

### Previously reported accuracy

| Metric | Value |
|---|---|
| Accuracy (whole model, INT8) | box mAP50-95 0.531 on COCO val2017 (first 200 images) |
| FP32 reference (ONNX Runtime, same images) | box mAP50-95 0.586 |

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `p4` | 1x768x40x40 | INT8 | DEFAULT | DWH |
| outputs | 1 tensor | | | |

## Package

Directory `model/a1000/yolov12x-det-part2-a1000/`, compiled from [`conversion/configs/a1000/yolov12x-det-part2-a1000/detect.yaml`](../../../conversion/configs/a1000/yolov12x-det-part2-a1000/detect.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `weights.bin` | 17,794,560 | `d6e09803968b1a638c03d28542d0aa77b5eb02b611fcd4432f82bb61412e01bb` |
| `yolov12x-det-part2.ModelGraph.bin` | 1,424 | `1e8ed2a217c54e2c541dd28f781789c61f99abae8dd3843c3b7632654bec7820` |
| `yolov12x-det-part2.ModelGraph.bin.txt` | 24,794 | `dd921b0a5b1c9daaa55946d059e8aba244c7d63042231f14d8ef7a8aa0b08206` |
| `yolov12x-det-part2.meta` | 1,558 | `a965d4a7d01e1b72389902a88cf465f61d7d8b17dd01237f6302806d47f1de43` |
| `yolov12x-det-part2.sdag.bin` | 181,760 | `4a1e493ec4d7500fa3aa8db79e4f03edc48bdfb31df189ea29abf5235d0b9829` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 yolov12x-det
sh tools/benchmark.sh yolov12x-det --chip a1000
```
