#!/usr/bin/env python3
# Copyright (c) 2026, Black Sesame Technologies Inc.
# SPDX-License-Identifier: MIT
"""Make the part2 calibration set of a two-stage split model (fake-quantized part1 features).

On the board, part2 receives part1's quantized outputs. To calibrate part2 on the same
distribution, this script runs the float part1 ONNX on the calibration PNGs and passes
each output through the quantizer of the *compiled* part1 package (scale and INT8/INT16
dtype read from its .meta): q = clip(floor(x / s + 0.5)) and x' = q * s. The results are
written as one .npy folder per part2 input and the matching YAML `inputs:` block is
printed in part2 input order (the compiler pairs data sets with inputs by position).

    python3 make_part2_calib.py --part1-onnx assets/yolov12m-det-part1/yolov12m-det-part1.onnx \
        --part1-meta ../model/a1000/yolov12m-det-part1-a1000/yolov12m-det-part1.meta \
        --part2-onnx assets/yolov12m-det-part2/yolov12m-det-part2.onnx \
        --images calibration_images/yolov12m-det-part1 --out calib_in
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "runtime" / "python"))
from yolo_det_process import to_float_input  # noqa: E402


def part1_quantizers(meta_path: Path):
    """tensor_name -> (scale, qmin, qmax) of each compiled part1 output."""
    ot = json.loads(meta_path.read_text())["out_tensors"]
    out = {}
    for i in range(ot["num"]):
        t = ot[f"tensor_{i}"]
        s = t.get("dequant_scale", [1.0])
        s = float(s[0]) if isinstance(s, list) else float(s)
        lo, hi = (-32768, 32767) if "16" in t["dtype"] else (-128, 127)
        out[t["tensor_name"]] = (s, lo, hi)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part1-onnx", type=Path, required=True)
    ap.add_argument("--part1-meta", type=Path, required=True, help=".meta of the compiled part1 package")
    ap.add_argument("--part2-onnx", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True, help="calibration PNGs (prep_calib_images.py)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=100)
    args = ap.parse_args()

    quant = part1_quantizers(args.part1_meta)
    sess = ort.InferenceSession(str(args.part1_onnx), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]
    missing = [n for n in out_names if n not in quant]
    if missing:
        raise SystemExit(f"part1 outputs {missing} not found in {args.part1_meta}; wrong package?")
    p2_inputs = [i.name for i in ort.InferenceSession(str(args.part2_onnx),
                                                      providers=["CPUExecutionProvider"]).get_inputs()]
    if sorted(p2_inputs) != sorted(out_names):
        raise SystemExit(f"part2 inputs {p2_inputs} do not match part1 outputs {out_names}")

    pngs = sorted(args.images.glob("*.png"))[: args.limit]
    if not pngs:
        raise SystemExit(f"no .png under {args.images}")
    for n in out_names:
        (args.out / n).mkdir(parents=True, exist_ok=True)
    for png in pngs:
        chw = cv2.imread(str(png), cv2.IMREAD_COLOR).transpose(2, 0, 1)
        for name, x in zip(out_names, sess.run(None, {in_name: to_float_input(chw)})):
            s, lo, hi = quant[name]
            fq = np.clip(np.floor(x / s + 0.5), lo, hi) * s
            np.save(args.out / name / f"{png.stem}.npy", fq.astype(np.float32))
    print(f"wrote {len(pngs)} samples x {len(out_names)} tensors to {args.out}")
    print("YAML Quant.inputs, in part2 input order:")
    for n in p2_inputs:
        print(f"  - name: {n}\n    data_reader_method: npy_folder_data_reader\n"
              f"    non_image_input: true\n    input_data_set_path: ./{args.out.name}/{n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
