[English](./README.md) | 简体中文

# YOLOv12 评测说明

本文说明本仓库性能与精度数据的测试方法。

## 准备

- 板卡：NX-3000-D08-M 或 NX-5000-D16-M，已安装 libbsnnrt 0.13.0 与 PyBSNN。
- `model/<芯片>/` 下的模型包已通过 `sh tools/verify.sh --chip <芯片>` 校验。
- 精度评测：板端 Python 3 及 numpy、opencv-python；主机端 onnxruntime（FP32 参考）与 pycocotools（COCO 计分）。

## NPU 推理基准

2026-12-18 · libbsnnrt 0.13.0 · 固件 master-v8.0.0 · 自动选核。

| 板卡 | 系统 | 内核 | bstnpu 驱动 |
|---|---|---|---|
| NX-3000-D08-M | 2.1.0_20261117-001338_371859 | 5.10.59+2.0.0-rt52 | 0.1.5 |
| NX-5000-D16-M | V2.1.1_20261210-224245_391612 | 6.1.64-rt17 | 0.2.3 |

每个模型包使用随机输入，batch 为 1。首次预热后，在板端用单调时钟仅测量 `bsnn_run` 和 `bsnn_wait`，不计输入复制、显式内存同步及 CPU 前后处理。每轮执行 N 次并计算平均时延，取 3 轮平均时延的中位数。折算 FPS 为 1000 除以时延（毫秒）。多段模型按每个包独立测得的时延各计一次后求和，未计入段间处理和重复调用。此值不能代表完整任务吞吐量。

先独立探测两次调用的平均时延。低于 15 ms、15 至不足 80 ms、80 至不足 300 ms、300 ms 及以上分别使用 50、20、8、3 次。单包折算速率由工具使用未舍入时延计算。多包使用各段报告中的毫秒值相加。稳定性测试另行连续运行至少 5 秒，按执行状态统计调用次数。数字链接指向逐包报告。本次测试不验证精度。

| 模型 | 包数 | NX-3000-D08-M (ms / FPS) | NX-5000-D16-M (ms / FPS) |
|---|---:|---:|---:|
| `yolov12l-det` | 3 | 247.654 / 4.04 ([1](../benchmarks/a1000/yolov12l-det-part1-a1000/detect.md) [2](../benchmarks/a1000/yolov12l-det-part2-a1000/detect.md) [3](../benchmarks/a1000/yolov12l-det-part3-a1000/detect.md)) | 165.199 / 6.05 ([1](../benchmarks/c1200/yolov12l-det-part1-c1200/detect.md) [2](../benchmarks/c1200/yolov12l-det-part2-c1200/detect.md) [3](../benchmarks/c1200/yolov12l-det-part3-c1200/detect.md)) |
| `yolov12m-det` | 2 | 140.346 / 7.13 ([1](../benchmarks/a1000/yolov12m-det-part1-a1000/detect.md) [2](../benchmarks/a1000/yolov12m-det-part2-a1000/detect.md)) | 92.857 / 10.77 ([1](../benchmarks/c1200/yolov12m-det-part1-c1200/detect.md) [2](../benchmarks/c1200/yolov12m-det-part2-c1200/detect.md)) |
| `yolov12n-det` | 1 | 29.080 / 34.39 ([1](../benchmarks/a1000/yolov12n-det-a1000/detect.md)) | 23.406 / 42.72 ([1](../benchmarks/c1200/yolov12n-det-c1200/detect.md)) |
| `yolov12s-det` | 1 | 76.506 / 13.07 ([1](../benchmarks/a1000/yolov12s-det-a1000/detect.md)) | 49.934 / 20.03 ([1](../benchmarks/c1200/yolov12s-det-c1200/detect.md)) |
| `yolov12x-det` | 3 | 407.647 / 2.45 ([1](../benchmarks/a1000/yolov12x-det-part1-a1000/detect.md) [2](../benchmarks/a1000/yolov12x-det-part2-a1000/detect.md) [3](../benchmarks/a1000/yolov12x-det-part3-a1000/detect.md)) | 244.030 / 4.10 ([1](../benchmarks/c1200/yolov12x-det-part1-c1200/detect.md) [2](../benchmarks/c1200/yolov12x-det-part2-c1200/detect.md) [3](../benchmarks/c1200/yolov12x-det-part3-c1200/detect.md)) |

### 复测步骤

在目标板安装 g++（C++17）、libbsnnrt 和 libbsrpc 开发文件。从仓库根目录在 Bash 中执行，按板卡选择一个平台。

```bash
CHIP=c1200  # NX-5000-D16-M: c1200, NX-3000-D08-M: a1000
sh tools/bench/build.sh
sh tools/verify.sh --chip "$CHIP" yolov12l-det
sh tools/benchmark.sh yolov12l-det --chip "$CHIP"
```

## 精度

| 模型 | 评测集 | 指标 | FP32（ONNX Runtime） | NX-3000-D08-M (INT8) | NX-5000-D16-M (INT8) |
|-|-|-|-:|-:|-:|
| `yolov12l-det` | COCO val2017（前 200 张） | box mAP50-95 | 0.557 | 0.512 | 0.514 |
| `yolov12m-det` | COCO val2017（前 200 张） | box mAP50-95 | 0.549 | 0.506 | 0.508 |
| `yolov12n-det` | COCO val2017（前 200 张） | box mAP50-95 | 0.401 | 0.386 | 0.381 |
| `yolov12s-det` | COCO val2017（前 200 张） | box mAP50-95 | 0.505 | 0.464 | 0.470 |
| `yolov12x-det` | COCO val2017（前 200 张） | box mAP50-95 | 0.586 | 0.531 | 0.525 |

### 评测集

- COCO：val2017 按文件名排序的前 200 张图像及官方标注。

数据集不随本仓库提供，请从官方渠道按其许可获取。

### 使用方法

```bash
read -r -p "COCO directory: " COCO
python3 evaluator/eval_yolo_det_coco.py --backend pybsnn --model model/c1200/yolov12m-det-part1-c1200 --images "$COCO"/val2017 --ann "$COCO"/annotations/instances_val2017.json --limit 200 --m2 model/c1200/yolov12m-det-part2-c1200
```

在主机仓库根目录用相同数据运行以下 FP32 示例。ONNX 后端需要完整浮点图。分段规格应使用拆分前的导出模型，并核对输出布局，不能只加载第一段。

```bash
read -r -p "COCO directory: " COCO
python3 evaluator/eval_yolo_det_coco.py --backend onnx --model conversion/assets/yolov12s-det/yolov12s-det.onnx --images "$COCO"/val2017 --ann "$COCO"/annotations/instances_val2017.json --limit 200
```

## 文件

- [`eval_yolo_det_coco.py`](./eval_yolo_det_coco.py)：COCO val2017 mAP for YOLO detection models with raw per-stride heads
