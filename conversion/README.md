English | [简体中文](./README_cn.md)

# YOLOv12 model conversion

The packages under `model/` are compiled from the configs in `configs/` with the BSTNNX 8.3.1 toolchain (`bstnnx_run`, compiler version `8.3.1-de1720ad`). Training code is not part of this repository.

The n detection configuration uses the bundled `*-bst-relu6.onnx`. Direct compilation does not require a `.pt` file. When exporting an upstream checkpoint, reproduce the ReLU6 substitution and detection head output layout, then compare outputs with the bundled ONNX.

## Upstream pretrained weights

- Ultralytics official Release v8.3.0 (`yolo12{n,s,m,l,x}.pt`): https://github.com/ultralytics/assets/releases/tag/v8.3.0 (upstream: https://github.com/sunsmarterjie/yolov12)

## Steps

1. **Float model.** The float ONNX used for every released package is included under `assets/` and referenced by `model_path` in its config. The scripts below export it again from the upstream checkpoint if needed.
2. **Calibration data.** Calibration data is not included. Place the calibration data in the directory specified by `input_data_set_path` (column *Calibration input* below): images for `image_folder_data_reader`, `.npy` files for `npy_folder_data_reader`. Configs marked *random* use `random_data_reader` and need no data. For split models, the calibration data of a later part is the quantized output of the previous part on the same inputs.
3. **Compile**　Run the following commands from the repository root on a host with BSTNNX 8.3.1.

```bash
cd conversion
bstnnx_run --config configs/a1000/yolov12l-det-part1-a1000/detect.yaml
bstnnx_run --config configs/a1000/yolov12l-det-part2-a1000/detect.yaml
```

4. **Verify the output**　Test the new package in a separate directory. Keep the distributed files and checksums intact. When publishing a new version, update the packages, configs, checksum records and test reports together.

Paths in the scripts and configs are relative to `conversion/`; the export scripts expect the upstream code, checkpoints and intermediate files under `./work/`. Adjust them to your environment.

## Scripts

- [`calibration_list_coco.txt`](./calibration_list_coco.txt)
- [`export_onnx_yolo.py`](./export_onnx_yolo.py): Export an Ultralytics YOLO checkpoint (detect / segment / pose / classify) to ONNX.
- [`make_part2_calib.py`](./make_part2_calib.py): Make the part2 calibration set of a two-stage split model (fake-quantized part1 features).
- [`prep_calib_images.py`](./prep_calib_images.py): Build a calibration image folder that bstnnx_run reads without resizing.
- [`split_yolo_onnx.py`](./split_yolo_onnx.py): Split an Ultralytics YOLO ONNX (v10/v11/v12 det/seg/pose) into part1 & part2.

## Configs

| Platform | Package | Config | Float model (`model_path`) | Shipped | Calibration input |
|-|-|-|-|-|-|
| NX-3000-D08-M | `yolov12l-det-part1-a1000` | [configs/a1000/yolov12l-det-part1-a1000/detect.yaml](configs/a1000/yolov12l-det-part1-a1000/detect.yaml) | `./assets/yolov12l-det-part1/yolov12l-det-part1.onnx` | yes | images `./calibration_images/yolov12l-det-part1` |
| NX-3000-D08-M | `yolov12l-det-part2-a1000` | [configs/a1000/yolov12l-det-part2-a1000/detect.yaml](configs/a1000/yolov12l-det-part2-a1000/detect.yaml) | `./assets/yolov12l-det-part2/yolov12l-det-part2.onnx` | yes | .npy `./calibration_images/yolov12l-det-part2/p4` |
| NX-3000-D08-M | `yolov12l-det-part3-a1000` | [configs/a1000/yolov12l-det-part3-a1000/detect.yaml](configs/a1000/yolov12l-det-part3-a1000/detect.yaml) | `./assets/yolov12l-det-part3/yolov12l-det-part3.onnx` | yes | .npy `./calibration_images/yolov12l-det-part3/p5`<br>.npy `./calibration_images/yolov12l-det-part3/p4`<br>.npy `./calibration_images/yolov12l-det-part3/p3` |
| NX-5000-D16-M | `yolov12l-det-part1-c1200` | [configs/c1200/yolov12l-det-part1-c1200/detect.yaml](configs/c1200/yolov12l-det-part1-c1200/detect.yaml) | `./assets/yolov12l-det-part1/yolov12l-det-part1.onnx` | yes | images `./calibration_images/yolov12l-det-part1` |
| NX-5000-D16-M | `yolov12l-det-part2-c1200` | [configs/c1200/yolov12l-det-part2-c1200/detect.yaml](configs/c1200/yolov12l-det-part2-c1200/detect.yaml) | `./assets/yolov12l-det-part2/yolov12l-det-part2.onnx` | yes | .npy `./calibration_images/yolov12l-det-part2/p4` |
| NX-5000-D16-M | `yolov12l-det-part3-c1200` | [configs/c1200/yolov12l-det-part3-c1200/detect.yaml](configs/c1200/yolov12l-det-part3-c1200/detect.yaml) | `./assets/yolov12l-det-part3/yolov12l-det-part3.onnx` | yes | .npy `./calibration_images/yolov12l-det-part3/p5`<br>.npy `./calibration_images/yolov12l-det-part3/p4`<br>.npy `./calibration_images/yolov12l-det-part3/p3` |
| NX-3000-D08-M | `yolov12m-det-part1-a1000` | [configs/a1000/yolov12m-det-part1-a1000/detect.yaml](configs/a1000/yolov12m-det-part1-a1000/detect.yaml) | `./assets/yolov12m-det-part1/yolov12m-det-part1.onnx` | yes | images `./calibration_images/yolov12m-det-part1` |
| NX-3000-D08-M | `yolov12m-det-part2-a1000` | [configs/a1000/yolov12m-det-part2-a1000/detect.yaml](configs/a1000/yolov12m-det-part2-a1000/detect.yaml) | `./assets/yolov12m-det-part2/yolov12m-det-part2.onnx` | yes | .npy `./calib_in/p5`<br>.npy `./calib_in/p4`<br>.npy `./calib_in/p3` |
| NX-5000-D16-M | `yolov12m-det-part1-c1200` | [configs/c1200/yolov12m-det-part1-c1200/detect.yaml](configs/c1200/yolov12m-det-part1-c1200/detect.yaml) | `./assets/yolov12m-det-part1/yolov12m-det-part1.onnx` | yes | images `./calibration_images/yolov12m-det-part1` |
| NX-5000-D16-M | `yolov12m-det-part2-c1200` | [configs/c1200/yolov12m-det-part2-c1200/detect.yaml](configs/c1200/yolov12m-det-part2-c1200/detect.yaml) | `./assets/yolov12m-det-part2/yolov12m-det-part2.onnx` | yes | .npy `./calib_in/p5`<br>.npy `./calib_in/p4`<br>.npy `./calib_in/p3` |
| NX-3000-D08-M | `yolov12n-det-a1000` | [configs/a1000/yolov12n-det-a1000/detect.yaml](configs/a1000/yolov12n-det-a1000/detect.yaml) | `./assets/yolov12n-det/yolo12n-bst-relu6.onnx` | yes | images `./calibration_images/yolov12n-det` |
| NX-5000-D16-M | `yolov12n-det-c1200` | [configs/c1200/yolov12n-det-c1200/detect.yaml](configs/c1200/yolov12n-det-c1200/detect.yaml) | `./assets/yolov12n-det/yolo12n-bst-relu6.onnx` | yes | images `./calibration_images/yolov12n-det` |
| NX-3000-D08-M | `yolov12s-det-a1000` | [configs/a1000/yolov12s-det-a1000/detect.yaml](configs/a1000/yolov12s-det-a1000/detect.yaml) | `./assets/yolov12s-det/yolov12s-det.onnx` | yes | images `./calibration_images/yolov12s-det` |
| NX-5000-D16-M | `yolov12s-det-c1200` | [configs/c1200/yolov12s-det-c1200/detect.yaml](configs/c1200/yolov12s-det-c1200/detect.yaml) | `./assets/yolov12s-det/yolov12s-det.onnx` | yes | images `./calibration_images/yolov12s-det` |
| NX-3000-D08-M | `yolov12x-det-part1-a1000` | [configs/a1000/yolov12x-det-part1-a1000/detect.yaml](configs/a1000/yolov12x-det-part1-a1000/detect.yaml) | `./assets/yolov12x-det-part1/yolov12x-det-part1.onnx` | yes | images `./calibration_images/yolov12x-det-part1` |
| NX-3000-D08-M | `yolov12x-det-part2-a1000` | [configs/a1000/yolov12x-det-part2-a1000/detect.yaml](configs/a1000/yolov12x-det-part2-a1000/detect.yaml) | `./assets/yolov12x-det-part2/yolov12x-det-part2.onnx` | yes | .npy `./calibration_images/yolov12x-det-part2/p4` |
| NX-3000-D08-M | `yolov12x-det-part3-a1000` | [configs/a1000/yolov12x-det-part3-a1000/detect.yaml](configs/a1000/yolov12x-det-part3-a1000/detect.yaml) | `./assets/yolov12x-det-part3/yolov12x-det-part3.onnx` | yes | .npy `./calibration_images/yolov12x-det-part3/p5`<br>.npy `./calibration_images/yolov12x-det-part3/p4`<br>.npy `./calibration_images/yolov12x-det-part3/p3` |
| NX-5000-D16-M | `yolov12x-det-part1-c1200` | [configs/c1200/yolov12x-det-part1-c1200/detect.yaml](configs/c1200/yolov12x-det-part1-c1200/detect.yaml) | `./assets/yolov12x-det-part1/yolov12x-det-part1.onnx` | yes | images `./calibration_images/yolov12x-det-part1` |
| NX-5000-D16-M | `yolov12x-det-part2-c1200` | [configs/c1200/yolov12x-det-part2-c1200/detect.yaml](configs/c1200/yolov12x-det-part2-c1200/detect.yaml) | `./assets/yolov12x-det-part2/yolov12x-det-part2.onnx` | yes | .npy `./calibration_images/yolov12x-det-part2/p4` |
| NX-5000-D16-M | `yolov12x-det-part3-c1200` | [configs/c1200/yolov12x-det-part3-c1200/detect.yaml](configs/c1200/yolov12x-det-part3-c1200/detect.yaml) | `./assets/yolov12x-det-part3/yolov12x-det-part3.onnx` | yes | .npy `./calibration_images/yolov12x-det-part3/p5`<br>.npy `./calibration_images/yolov12x-det-part3/p4`<br>.npy `./calibration_images/yolov12x-det-part3/p3` |

## Input format

`Quant.inputs[].image_process_config` in each config defines the color conversion, mean and scale that the compiled model applies on the NPU. The runtimes feed the raw planar uint8 image described by the package `.meta`; they must not repeat these steps.
