# YOLOv12 · `yolov12s-det-c1200`

Object detection · NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `yolov12s-det`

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
| Latency (median) | **49.934 ms** (rounds: 49.934, 49.937, 49.907 ms, 20 inferences per round) |
| Equivalent rate | **20.03 FPS** |
| Probe latency | 49.889 ms |
| NPU memory | 165.5 MiB (weights 10.8 MiB, internal 152.0 MiB, I/O 2.7 MiB) |
| Stability | 100 inferences in 5.02 s, 0 failures |
| Model UID | `0xe5acd0c1` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

### Previously reported accuracy

| Metric | Value |
|---|---|
| Accuracy (whole model, INT8) | box mAP50-95 0.470 on COCO val2017 (first 200 images) |
| FP32 reference (ONNX Runtime, same images) | box mAP50-95 0.505 |

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `images` | 1x3x640x640 | UINT8 | RGB888P | WHD |
| outputs | 3 tensors | | | |

## Package

Directory `model/c1200/yolov12s-det-c1200/`, compiled from [`conversion/configs/c1200/yolov12s-det-c1200/detect.yaml`](../../../conversion/configs/c1200/yolov12s-det-c1200/detect.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `weights.bin` | 11,276,928 | `a50d88b8a2606e86d6e31b4a7eadb2078e583b848c2877e4de5f6d1193af81ff` |
| `yolov12s-det.ModelGraph.bin` | 2,044 | `1e7a56134bade1129519f101a4b6a2fb19e8c0619407a6c675d11b6c420f291a` |
| `yolov12s-det.ModelGraph.bin.txt` | 36,429 | `31024ab65375b44158ad9e44dc565ddcb9b43d62bdf1c0e571c71808125fb7f2` |
| `yolov12s-det.meta` | 8,646 | `da91082d2603380275a0597ff7c9ca65607d642adc301244db4c3042826bd4e8` |
| `yolov12s-det.sdag.bin` | 244,992 | `71179bdf8693e2d8de1eead3c0dd403496a265b2622ba6ae82739c52513e634e` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 yolov12s-det
sh tools/benchmark.sh yolov12s-det --chip c1200
```
