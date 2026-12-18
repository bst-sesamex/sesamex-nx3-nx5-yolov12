# YOLOv12 · `yolov12n-det-a1000`

Object detection · NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `yolov12n-det`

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
| Latency (median) | **29.080 ms** (rounds: 29.087, 29.080, 29.077 ms, 20 inferences per round) |
| Equivalent rate | **34.39 FPS** |
| Probe latency | 29.125 ms |
| NPU memory | 41.4 MiB (weights 3.7 MiB, internal 35.3 MiB, I/O 2.3 MiB) |
| Stability | 170 inferences in 5.00 s, 0 failures |
| Model UID | `0x9e318d72` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

### Previously reported accuracy

| Metric | Value |
|---|---|
| Accuracy (whole model, INT8) | box mAP50-95 0.386 on COCO val2017 (first 200 images) |
| FP32 reference (ONNX Runtime, same images) | box mAP50-95 0.401 |

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `images` | 1x3x640x640 | UINT8 | RGB888P | WHD |
| outputs | 3 tensors | | | |

## Package

Directory `model/a1000/yolov12n-det-a1000/`, compiled from [`conversion/configs/a1000/yolov12n-det-a1000/detect.yaml`](../../../conversion/configs/a1000/yolov12n-det-a1000/detect.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `weights.bin` | 3,877,824 | `3a08d34f95c6a4d6034c809115037bb5a765bb17595de9cc23a2ac0f522b6de7` |
| `yolov12n-det.ModelGraph.bin` | 488 | `09a08e4f610cd66cb1a1f2cd597a33787f84ca4988b4a22a761ca36bd3be0148` |
| `yolov12n-det.ModelGraph.bin.txt` | 8,036 | `54828354f56cbfeb750484352ce03f099d23cdab3f391557a905e2e37cc72e05` |
| `yolov12n-det.meta` | 8,861 | `5da498d610bd89f5d638a2e0c13212b5d345a29f5a54fbc0e8fd0aaefd1bf6ff` |
| `yolov12n-det.sdag.bin` | 72,448 | `4f7e19d2f3c3635de79aa99a562125ef61d0214b57dbf83a7e7604fa724be118` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 yolov12n-det
sh tools/benchmark.sh yolov12n-det --chip a1000
```
