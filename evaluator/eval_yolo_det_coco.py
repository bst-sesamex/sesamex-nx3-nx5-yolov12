#!/usr/bin/env python3
# Copyright (c) 2026, Black Sesame Technologies Inc.
# SPDX-License-Identifier: MIT
"""COCO val2017 mAP for YOLO detection models with raw per-stride heads.

Inference (writes COCO-format detections json):
  float ONNX on a PC : --backend onnx   --model yolov12s-det.onnx
  INT8 on the board  : --backend pybsnn --model ../model/a1000/yolov12s-det-a1000
  split model (board): --backend pybsnn --model ../model/a1000/yolov12m-det-part1-a1000
                       --m2 ../model/a1000/yolov12m-det-part2-a1000
Scoring (needs pycocotools; run wherever it is installed):
  --eval-only --dets dets.json --ann instances_val2017.json

Inference and scoring can run in one go when pycocotools is available.
Defaults follow the usual COCO protocol for YOLO: conf 0.001, IoU 0.7, max 300 boxes.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# pre/post-processing is shared with the runtime demos
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runtime", "python"))
from yolo_det_process import nchw_to_hwc, postprocess, preprocess, to_float_input  # noqa: E402

# contiguous class index (0..79) -> COCO category id
COCO80_TO_91 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
                27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51,
                52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77,
                78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90]


def make_runner(backend, model, model2=None):
    """chw uint8 -> list of HxWxC float outputs. model2 chains a split model's part2 (PyBSNN only)."""
    if backend == "onnx":
        if model2:
            raise SystemExit("--m2 needs --backend pybsnn; evaluate the unsplit float ONNX instead")
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "8"))
        sess = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        return lambda chw: [nchw_to_hwc(o) for o in sess.run(None, {name: to_float_input(chw)})]
    from pybsnn import BSNNLite
    net = BSNNLite(model)
    if model2:
        from yolo_split import make_p2_quantizer, quantize_for_p2
        net2 = BSNNLite(model2)
        specs = make_p2_quantizer(model2)
        return lambda chw: net2.inference(quantize_for_p2(net.inference([chw]), specs))
    return lambda chw: net.inference([chw])


def score(dets_path, ann_path, image_ids=None):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt = COCO(ann_path)
    dt = gt.loadRes(str(dets_path))
    ev = COCOeval(gt, dt, "bbox")
    if image_ids is not None:
        ev.params.imgIds = sorted(image_ids)
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return {"mAP50-95": float(ev.stats[0]), "mAP50": float(ev.stats[1])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=("onnx", "pybsnn"))
    ap.add_argument("--model")
    ap.add_argument("--m2", help="part2 package of a two-stage split model (--backend pybsnn; --model is part1)")
    ap.add_argument("--images", type=Path, help="val2017 image directory")
    ap.add_argument("--ann", help="instances_val2017.json (needed for scoring)")
    ap.add_argument("--dets", type=Path, default=Path("dets.json"))
    ap.add_argument("--limit", type=int, default=0, help="first N images (sorted), 0 = all")
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--no-eval", action="store_true", help="inference only (e.g. on the board)")
    args = ap.parse_args()

    if not args.eval_only:
        run = make_runner(args.backend, args.model, args.m2)
        files = sorted(args.images.glob("*.jpg"))
        if args.limit:
            files = files[:args.limit]
        dets, t0 = [], time.time()
        for n, f in enumerate(files, 1):
            bgr = cv2.imread(str(f), cv2.IMREAD_COLOR)
            outs = run(preprocess(bgr))
            boxes, scores, cls = postprocess(outs, bgr.shape[:2], args.conf, args.iou)
            img_id = int(f.stem)
            for b, s, c in zip(boxes.tolist(), scores.tolist(), cls.tolist()):
                dets.append({"image_id": img_id, "category_id": COCO80_TO_91[c],
                             "bbox": [round(b[0], 3), round(b[1], 3), round(b[2] - b[0], 3),
                                      round(b[3] - b[1], 3)], "score": round(s, 5)})
            if n % 250 == 0 or n == len(files):
                print(f"[{n}/{len(files)}] {time.time() - t0:.0f}s", flush=True)
        args.dets.write_text(json.dumps({"images": [int(f.stem) for f in files], "dets": dets}))
        print(f"wrote {len(dets)} detections for {len(files)} images -> {args.dets}")
        if args.no_eval:
            return 0

    data = json.loads(args.dets.read_text())
    tmp = args.dets.with_suffix(".coco.json")
    tmp.write_text(json.dumps(data["dets"]))
    res = score(tmp, args.ann, data["images"])
    print(f"RESULT images={len(data['images'])} mAP50-95={res['mAP50-95']:.4f} mAP50={res['mAP50']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
