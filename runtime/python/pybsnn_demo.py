# Copyright (c) 2026, Black Sesame Technologies Inc.
# SPDX-License-Identifier: MIT
"""PyBSNN demo for YOLOv12 detection models (single-stage, or two-stage split with --m2)."""
import argparse
import os
import sys
import time

import cv2
from yolo_split import run_inference
from yolo_det_process import COCO_CLASSES, postprocess, preprocess


def run_demo(model_dir, image_path, conf_thr=0.25, iou_thr=0.45, out_path="pybsnn_result.jpg", model2_dir=None):
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        print(f"Error: Could not read image {image_path}")
        return 1

    chw = preprocess(img)
    raw_outputs, infer_ms = run_inference(model_dir, chw, model2_dir)
    print(f"-> bsnn model inference time : {infer_ms:.3f} ms")

    boxes, scores, cls = postprocess(raw_outputs, img.shape[:2], conf_thr=conf_thr, iou_thr=iou_thr)
    print(f"Detected {len(boxes)} objects.")
    for box, score, cid in zip(boxes.tolist(), scores.tolist(), cls.tolist()):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{COCO_CLASSES[cid]} {score:.2f}"
        cv2.putText(img, label, (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        print(f" - {label} at [{x1}, {y1}, {x2}, {y2}]")

    cv2.imwrite(out_path, img)
    print(f"Saved result to {out_path}")
    return 0


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.normpath(os.path.join(base_dir, "../common")))
    from pybsnn_paths import resolve_model_dir, resolve_prebuild_asset

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="model directory (default: yolov12n-det)")
    ap.add_argument("--m2", default=None, help="optional part2 model directory for split models")
    ap.add_argument("--image", default=None, help="input image path")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--out", default="pybsnn_result.jpg")
    args = ap.parse_args()

    model_dir = args.model or resolve_model_dir(base_dir, "yolov12n-det")
    image_path = args.image or resolve_prebuild_asset(base_dir, "000000000139.jpg")
    if not os.path.exists(image_path):
        image_path = "./input.jpg"

    print("Running YOLOv12 Demo...")
    print(f"Model: {model_dir}")
    if args.m2:
        print(f"Model2: {args.m2}")
    print(f"Image: {image_path}")
    return run_demo(model_dir, image_path, args.conf, args.iou, args.out, args.m2)


if __name__ == "__main__":
    sys.exit(main())
