[English](./README.md) | 简体中文

# YOLOv12 模型转换

`model/` 下的模型包由 `configs/` 中的配置经 BSTNNX 8.3.1 工具链（`bstnnx_run`，编译器版本 `8.3.1-de1720ad`）编译得到。训练代码不包含在本仓库中。

n 规格检测配置使用随附的 `*-bst-relu6.onnx`。直接编译无需原始 `.pt`。从官方检查点重新导出时需复现 ReLU6 替换和检测头输出布局，并与随附 ONNX 对照验证。

## 上游预训练权重下载

- Ultralytics 官方 Release v8.3.0（`yolo12{n,s,m,l,x}.pt`）：https://github.com/ultralytics/assets/releases/tag/v8.3.0 （上游：https://github.com/sunsmarterjie/yolov12 ）

## 步骤

1. **浮点模型**：每个发布模型包所用的浮点 ONNX 都在 `assets/` 下，配置中的 `model_path` 指向它。需要时可用下列脚本从上游权重重新导出。
2. **校准数据**：校准数据不随仓库提供，请自行准备，放到配置中 `input_data_set_path` 指定的目录（见下表“校准输入”列）：`image_folder_data_reader` 用图像，`npy_folder_data_reader` 用 `.npy` 文件。标为“随机”的配置使用 `random_data_reader`，不需要数据。分段模型的后续段，校准数据是前一段对同一批输入的量化输出。
3. **编译**　在已安装 BSTNNX 8.3.1 的主机环境中，从仓库根目录执行以下命令。

```bash
cd conversion
bstnnx_run --config configs/a1000/yolov12l-det-part1-a1000/detect.yaml
bstnnx_run --config configs/a1000/yolov12l-det-part2-a1000/detect.yaml
```

4. **验证产物**　将新生成的模型包保存在独立目录中验证，保留发布包及原始校验值。维护者发布新版本时再一起更新模型、配置、校验清单和测试报告。

脚本与配置中的路径均相对于 `conversion/`；导出脚本默认上游代码、权重与中间文件位于 `./work/`，请按实际环境调整。

## 脚本

- [`calibration_list_coco.txt`](./calibration_list_coco.txt)
- [`export_onnx_yolo.py`](./export_onnx_yolo.py)：Export an Ultralytics YOLO checkpoint (detect / segment / pose / classify) to ONNX。
- [`make_part2_calib.py`](./make_part2_calib.py)：Make the part2 calibration set of a two-stage split model (fake-quantized part1 features)。
- [`prep_calib_images.py`](./prep_calib_images.py)：Build a calibration image folder that bstnnx_run reads without resizing。
- [`split_yolo_onnx.py`](./split_yolo_onnx.py)：Split an Ultralytics YOLO ONNX (v10/v11/v12 det/seg/pose) into part1 & part2。

## 编译配置

| 平台 | 包目录 | 配置 | 浮点模型（`model_path`） | 随附 | 校准输入 |
|-|-|-|-|-|-|
| NX-3000-D08-M | `yolov12l-det-part1-a1000` | [configs/a1000/yolov12l-det-part1-a1000/detect.yaml](configs/a1000/yolov12l-det-part1-a1000/detect.yaml) | `./assets/yolov12l-det-part1/yolov12l-det-part1.onnx` | 是 | 图像 `./calibration_images/yolov12l-det-part1` |
| NX-3000-D08-M | `yolov12l-det-part2-a1000` | [configs/a1000/yolov12l-det-part2-a1000/detect.yaml](configs/a1000/yolov12l-det-part2-a1000/detect.yaml) | `./assets/yolov12l-det-part2/yolov12l-det-part2.onnx` | 是 | .npy `./calibration_images/yolov12l-det-part2/p4` |
| NX-3000-D08-M | `yolov12l-det-part3-a1000` | [configs/a1000/yolov12l-det-part3-a1000/detect.yaml](configs/a1000/yolov12l-det-part3-a1000/detect.yaml) | `./assets/yolov12l-det-part3/yolov12l-det-part3.onnx` | 是 | .npy `./calibration_images/yolov12l-det-part3/p5`<br>.npy `./calibration_images/yolov12l-det-part3/p4`<br>.npy `./calibration_images/yolov12l-det-part3/p3` |
| NX-5000-D16-M | `yolov12l-det-part1-c1200` | [configs/c1200/yolov12l-det-part1-c1200/detect.yaml](configs/c1200/yolov12l-det-part1-c1200/detect.yaml) | `./assets/yolov12l-det-part1/yolov12l-det-part1.onnx` | 是 | 图像 `./calibration_images/yolov12l-det-part1` |
| NX-5000-D16-M | `yolov12l-det-part2-c1200` | [configs/c1200/yolov12l-det-part2-c1200/detect.yaml](configs/c1200/yolov12l-det-part2-c1200/detect.yaml) | `./assets/yolov12l-det-part2/yolov12l-det-part2.onnx` | 是 | .npy `./calibration_images/yolov12l-det-part2/p4` |
| NX-5000-D16-M | `yolov12l-det-part3-c1200` | [configs/c1200/yolov12l-det-part3-c1200/detect.yaml](configs/c1200/yolov12l-det-part3-c1200/detect.yaml) | `./assets/yolov12l-det-part3/yolov12l-det-part3.onnx` | 是 | .npy `./calibration_images/yolov12l-det-part3/p5`<br>.npy `./calibration_images/yolov12l-det-part3/p4`<br>.npy `./calibration_images/yolov12l-det-part3/p3` |
| NX-3000-D08-M | `yolov12m-det-part1-a1000` | [configs/a1000/yolov12m-det-part1-a1000/detect.yaml](configs/a1000/yolov12m-det-part1-a1000/detect.yaml) | `./assets/yolov12m-det-part1/yolov12m-det-part1.onnx` | 是 | 图像 `./calibration_images/yolov12m-det-part1` |
| NX-3000-D08-M | `yolov12m-det-part2-a1000` | [configs/a1000/yolov12m-det-part2-a1000/detect.yaml](configs/a1000/yolov12m-det-part2-a1000/detect.yaml) | `./assets/yolov12m-det-part2/yolov12m-det-part2.onnx` | 是 | .npy `./calib_in/p5`<br>.npy `./calib_in/p4`<br>.npy `./calib_in/p3` |
| NX-5000-D16-M | `yolov12m-det-part1-c1200` | [configs/c1200/yolov12m-det-part1-c1200/detect.yaml](configs/c1200/yolov12m-det-part1-c1200/detect.yaml) | `./assets/yolov12m-det-part1/yolov12m-det-part1.onnx` | 是 | 图像 `./calibration_images/yolov12m-det-part1` |
| NX-5000-D16-M | `yolov12m-det-part2-c1200` | [configs/c1200/yolov12m-det-part2-c1200/detect.yaml](configs/c1200/yolov12m-det-part2-c1200/detect.yaml) | `./assets/yolov12m-det-part2/yolov12m-det-part2.onnx` | 是 | .npy `./calib_in/p5`<br>.npy `./calib_in/p4`<br>.npy `./calib_in/p3` |
| NX-3000-D08-M | `yolov12n-det-a1000` | [configs/a1000/yolov12n-det-a1000/detect.yaml](configs/a1000/yolov12n-det-a1000/detect.yaml) | `./assets/yolov12n-det/yolo12n-bst-relu6.onnx` | 是 | 图像 `./calibration_images/yolov12n-det` |
| NX-5000-D16-M | `yolov12n-det-c1200` | [configs/c1200/yolov12n-det-c1200/detect.yaml](configs/c1200/yolov12n-det-c1200/detect.yaml) | `./assets/yolov12n-det/yolo12n-bst-relu6.onnx` | 是 | 图像 `./calibration_images/yolov12n-det` |
| NX-3000-D08-M | `yolov12s-det-a1000` | [configs/a1000/yolov12s-det-a1000/detect.yaml](configs/a1000/yolov12s-det-a1000/detect.yaml) | `./assets/yolov12s-det/yolov12s-det.onnx` | 是 | 图像 `./calibration_images/yolov12s-det` |
| NX-5000-D16-M | `yolov12s-det-c1200` | [configs/c1200/yolov12s-det-c1200/detect.yaml](configs/c1200/yolov12s-det-c1200/detect.yaml) | `./assets/yolov12s-det/yolov12s-det.onnx` | 是 | 图像 `./calibration_images/yolov12s-det` |
| NX-3000-D08-M | `yolov12x-det-part1-a1000` | [configs/a1000/yolov12x-det-part1-a1000/detect.yaml](configs/a1000/yolov12x-det-part1-a1000/detect.yaml) | `./assets/yolov12x-det-part1/yolov12x-det-part1.onnx` | 是 | 图像 `./calibration_images/yolov12x-det-part1` |
| NX-3000-D08-M | `yolov12x-det-part2-a1000` | [configs/a1000/yolov12x-det-part2-a1000/detect.yaml](configs/a1000/yolov12x-det-part2-a1000/detect.yaml) | `./assets/yolov12x-det-part2/yolov12x-det-part2.onnx` | 是 | .npy `./calibration_images/yolov12x-det-part2/p4` |
| NX-3000-D08-M | `yolov12x-det-part3-a1000` | [configs/a1000/yolov12x-det-part3-a1000/detect.yaml](configs/a1000/yolov12x-det-part3-a1000/detect.yaml) | `./assets/yolov12x-det-part3/yolov12x-det-part3.onnx` | 是 | .npy `./calibration_images/yolov12x-det-part3/p5`<br>.npy `./calibration_images/yolov12x-det-part3/p4`<br>.npy `./calibration_images/yolov12x-det-part3/p3` |
| NX-5000-D16-M | `yolov12x-det-part1-c1200` | [configs/c1200/yolov12x-det-part1-c1200/detect.yaml](configs/c1200/yolov12x-det-part1-c1200/detect.yaml) | `./assets/yolov12x-det-part1/yolov12x-det-part1.onnx` | 是 | 图像 `./calibration_images/yolov12x-det-part1` |
| NX-5000-D16-M | `yolov12x-det-part2-c1200` | [configs/c1200/yolov12x-det-part2-c1200/detect.yaml](configs/c1200/yolov12x-det-part2-c1200/detect.yaml) | `./assets/yolov12x-det-part2/yolov12x-det-part2.onnx` | 是 | .npy `./calibration_images/yolov12x-det-part2/p4` |
| NX-5000-D16-M | `yolov12x-det-part3-c1200` | [configs/c1200/yolov12x-det-part3-c1200/detect.yaml](configs/c1200/yolov12x-det-part3-c1200/detect.yaml) | `./assets/yolov12x-det-part3/yolov12x-det-part3.onnx` | 是 | .npy `./calibration_images/yolov12x-det-part3/p5`<br>.npy `./calibration_images/yolov12x-det-part3/p4`<br>.npy `./calibration_images/yolov12x-det-part3/p3` |

## 输入格式

各配置中的 `Quant.inputs[].image_process_config` 定义了编译后模型在 NPU 上执行的颜色转换、均值与缩放。运行时按包内 `.meta` 描述送入原始的平面 uint8 图像，不能重复这些步骤。
