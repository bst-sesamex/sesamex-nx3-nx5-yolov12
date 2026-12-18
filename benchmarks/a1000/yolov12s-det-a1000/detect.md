# YOLOv12 · `yolov12s-det-a1000`

Object detection · NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `yolov12s-det`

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
| Latency (median) | **76.506 ms** (rounds: 76.506, 76.507, 76.504 ms, 20 inferences per round) |
| Equivalent rate | **13.07 FPS** |
| Probe latency | 76.502 ms |
| NPU memory | 142.6 MiB (weights 10.8 MiB, internal 129.5 MiB, I/O 2.3 MiB) |
| Stability | 66 inferences in 5.07 s, 0 failures |
| Model UID | `0xd04b2740` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

### Previously reported accuracy

| Metric | Value |
|---|---|
| Accuracy (whole model, INT8) | box mAP50-95 0.464 on COCO val2017 (first 200 images) |
| FP32 reference (ONNX Runtime, same images) | box mAP50-95 0.505 |

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `images` | 1x3x640x640 | UINT8 | RGB888P | WHD |
| outputs | 3 tensors | | | |

## Package

Directory `model/a1000/yolov12s-det-a1000/`, compiled from [`conversion/configs/a1000/yolov12s-det-a1000/detect.yaml`](../../../conversion/configs/a1000/yolov12s-det-a1000/detect.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `weights.bin` | 11,276,928 | `86308e89890c7ba1ec3663adf55a1c9dac53228aae04eeb5674e860504d7d2b0` |
| `yolov12s-det.ModelGraph.bin` | 2,044 | `1e7a56134bade1129519f101a4b6a2fb19e8c0619407a6c675d11b6c420f291a` |
| `yolov12s-det.ModelGraph.bin.txt` | 36,429 | `31024ab65375b44158ad9e44dc565ddcb9b43d62bdf1c0e571c71808125fb7f2` |
| `yolov12s-det.meta` | 8,648 | `068e6a34a6fc23b822274b1a10f1cce4f179de4e494670c6887295940ddc6f25` |
| `yolov12s-det.sdag.bin` | 244,992 | `3e6c4c3d83fdd04d7a33584bf391448c799fce637610a07ec660dddba5678752` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 yolov12s-det
sh tools/benchmark.sh yolov12s-det --chip a1000
```
