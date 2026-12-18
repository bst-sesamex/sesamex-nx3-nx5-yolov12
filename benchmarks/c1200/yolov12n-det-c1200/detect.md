# YOLOv12 · `yolov12n-det-c1200`

Object detection · NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `yolov12n-det`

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
| Latency (median) | **23.406 ms** (rounds: 23.406, 23.392, 23.414 ms, 20 inferences per round) |
| Equivalent rate | **42.72 FPS** |
| Probe latency | 23.404 ms |
| NPU memory | 70.8 MiB (weights 3.7 MiB, internal 64.4 MiB, I/O 2.7 MiB) |
| Stability | 212 inferences in 5.01 s, 0 failures |
| Model UID | `0xbbb0d65c` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

### Previously reported accuracy

| Metric | Value |
|---|---|
| Accuracy (whole model, INT8) | box mAP50-95 0.381 on COCO val2017 (first 200 images) |
| FP32 reference (ONNX Runtime, same images) | box mAP50-95 0.401 |

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `images` | 1x3x640x640 | UINT8 | RGB888P | WHD |
| outputs | 3 tensors | | | |

## Package

Directory `model/c1200/yolov12n-det-c1200/`, compiled from [`conversion/configs/c1200/yolov12n-det-c1200/detect.yaml`](../../../conversion/configs/c1200/yolov12n-det-c1200/detect.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `weights.bin` | 3,877,824 | `0379d08f987cb90f5b4762b09fca6b8490dc8479d46148c681c573aa2d9d2260` |
| `yolov12n-det.ModelGraph.bin` | 488 | `09a08e4f610cd66cb1a1f2cd597a33787f84ca4988b4a22a761ca36bd3be0148` |
| `yolov12n-det.ModelGraph.bin.txt` | 8,036 | `54828354f56cbfeb750484352ce03f099d23cdab3f391557a905e2e37cc72e05` |
| `yolov12n-det.meta` | 8,859 | `18e94b3e1d82944f6f01a3418458db52147d1b01da62b6b343e1b25f33016aaa` |
| `yolov12n-det.sdag.bin` | 71,680 | `0d6493e6dd7d89d4fecc2512457be40597d3dc16183859bebaa1d045584b7b6d` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 yolov12n-det
sh tools/benchmark.sh yolov12n-det --chip c1200
```
