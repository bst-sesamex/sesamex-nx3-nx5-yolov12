#!/usr/bin/env python3
# Copyright (c) 2026, Black Sesame Technologies Inc.
# SPDX-License-Identifier: MIT
"""Export an Ultralytics YOLO checkpoint (detect / segment / pose / classify) to ONNX
with raw head outputs, in the layout the model_zoo YOLO samples expect.

Outputs (all 1xCxHxW, raw logits, no sigmoid / decode / NMS):
  detect  : out_s8, out_s16, out_s32                  C = 4*reg_max + nc
  segment : det_s8.., mc_s8.., proto                  det as above, mc C = 32, proto 32x160x160
  pose    : det_s8.., kpt_s8..                        det as above, kpt C = 17*3 (raw x, y, vis)
  classify: logits                                    1 x nc (before softmax)
YOLOv10 (end-to-end head) exports the one-to-one branch.

Input: float = uint8 * --input-scale (default 1/256). The NPU input stage needs a scale
that is a multiple of 2^-12, so 1/255 is not allowed; the factor (1/255)/scale is folded
into the first conv, which keeps the model exact.

Usage:
    python3 export_onnx_yolo.py --weights yolo11s.pt --out yolo11s-det.onnx [--imgsz 640]
"""
import argparse

import numpy as np
import onnx
import onnxruntime as ort
import torch
from ultralytics import YOLO
from ultralytics.nn.modules.head import Classify, Detect, Pose, Segment


def _branches(head):
    """Box / cls (and extra) conv branches; one-to-one branch for end-to-end heads."""
    pre = "one2one_" if getattr(head, "end2end", False) else ""
    get = lambda name: getattr(head, pre + name)  # noqa: E731
    extra = get("cv4") if isinstance(head, (Segment, Pose)) else None
    return get("cv2"), get("cv3"), extra


def detect_forward(self, x):
    box, cls, _ = _branches(self)
    return [torch.cat((box[i](x[i]), cls[i](x[i])), 1) for i in range(self.nl)]


def segment_forward(self, x):
    box, cls, mc = _branches(self)
    det = [torch.cat((box[i](x[i]), cls[i](x[i])), 1) for i in range(self.nl)]
    return det + [mc[i](x[i]) for i in range(self.nl)] + [self.proto(x[0])]


def pose_forward(self, x):
    box, cls, kpt = _branches(self)
    det = [torch.cat((box[i](x[i]), cls[i](x[i])), 1) for i in range(self.nl)]
    return det + [kpt[i](x[i]) for i in range(self.nl)]


def classify_forward(self, x):
    if isinstance(x, list):
        x = torch.cat(x, 1)
    return self.linear(self.drop(self.pool(self.conv(x)).flatten(1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=0, help="input size; 0 = training size from the checkpoint")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--input-scale", type=float, default=1 / 256,
                    help="input scale the ONNX will be fed with (float = uint8 * scale)")
    args = ap.parse_args()

    yolo = YOLO(args.weights)
    task = yolo.task
    imgsz = args.imgsz or int(yolo.ckpt.get("train_args", {}).get("imgsz", 640))
    model = yolo.model.float().eval()
    model = model.fuse()                       # fold BatchNorm into Conv

    first = model.model[0].conv
    assert first.in_channels == 3, "first layer must be the 3-channel input conv"
    with torch.no_grad():
        first.weight.mul_((1 / 255) / args.input_scale)

    head = model.model[-1]
    if task == "classify":
        assert isinstance(head, Classify), type(head).__name__
        head.forward = classify_forward.__get__(head, type(head))
        names = ["logits"]
    else:
        strides = [int(s) for s in head.stride.tolist()]
        if task == "segment":
            assert isinstance(head, Segment), type(head).__name__
            head.forward = segment_forward.__get__(head, type(head))
            names = [f"det_s{s}" for s in strides] + [f"mc_s{s}" for s in strides] + ["proto"]
        elif task == "pose":
            assert isinstance(head, Pose), type(head).__name__
            head.forward = pose_forward.__get__(head, type(head))
            names = [f"det_s{s}" for s in strides] + [f"kpt_s{s}" for s in strides]
        elif task == "detect":
            assert isinstance(head, Detect) and not isinstance(head, (Segment, Pose)), type(head).__name__
            head.forward = detect_forward.__get__(head, type(head))
            names = [f"out_s{s}" for s in strides]
        else:
            raise SystemExit(f"unsupported task {task}")

    x = torch.randint(0, 256, (1, 3, imgsz, imgsz)).float() * args.input_scale
    with torch.no_grad():
        ref = model(x)
        ref = [t.numpy() for t in (ref if isinstance(ref, (list, tuple)) else [ref])]
        torch.onnx.export(model, (x,), args.out, dynamo=False, opset_version=args.opset,
                          input_names=["images"], output_names=names, do_constant_folding=True)

    import onnxslim
    onnx.save(onnxslim.slim(onnx.load(args.out)), args.out)
    onnx.checker.check_model(args.out)

    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    outs = sess.run(None, {"images": x.numpy()})
    print(f"task {task}, input 1x3x{imgsz}x{imgsz}, end2end {getattr(head, 'end2end', False)}")
    for n, r, o in zip(names, ref, outs):
        print(f"{n}: shape {list(o.shape)}  max|torch-ort| {np.abs(r - o).max():.2e}")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
