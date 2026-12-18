#!/usr/bin/env python3
# Copyright (c) 2026, Black Sesame Technologies Inc.
# SPDX-License-Identifier: MIT
"""Build a calibration image folder that bstnnx_run reads without resizing.

Each listed image goes through the runtime preprocess() of this sample
(runtime/python/yolo_det_process.py letterbox) and is written as a BGR PNG of exactly the model input
size. With `source_image_format: BGR` in the compile YAML the compiler then sees the
same pixels the board sees.

    # detection (640x640): COCO train2017 images
    python3 prep_calib_images.py --task det --list calibration_list_coco.txt \
        --images /path/to/coco/train2017 --out calibration_images/yolov12s-det

Only PNG files are written to --out; keep list files out of that folder, because the
compiler's image reader tries to decode every file in it.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

RUNTIME_PY = Path(__file__).resolve().parent.parent / "runtime" / "python"
TASKS = ("det", "seg", "pose") + (("cls",) if (RUNTIME_PY / "yolo_cls_process.py").exists() else ())
EXTS = (".jpg", ".jpeg", ".JPEG", ".png")


def find_image(root: Path, stem: str) -> Path:
    for ext in EXTS:
        hits = [root / f"{stem}{ext}"] + list(root.glob(f"*/{stem}{ext}"))
        for p in hits:
            if p.is_file():
                return p
    raise FileNotFoundError(f"{stem}.* not found under {root}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=TASKS, required=True)
    ap.add_argument("--list", type=Path, required=True, help="one image stem per line")
    ap.add_argument("--images", type=Path, required=True, help="source image directory")
    ap.add_argument("--out", type=Path, required=True, help="output PNG directory")
    args = ap.parse_args()

    sys.path.insert(0, str(RUNTIME_PY))
    if args.task == "cls":
        from yolo_cls_process import preprocess
    else:
        from yolo_det_process import preprocess

    stems = [s.strip() for s in args.list.read_text().splitlines() if s.strip()]
    args.out.mkdir(parents=True, exist_ok=True)
    for stem in stems:
        bgr = cv2.imread(str(find_image(args.images, stem)), cv2.IMREAD_COLOR)
        chw = preprocess(bgr)
        assert chw.dtype == np.uint8 and chw.shape[0] == 3, (chw.dtype, chw.shape)
        cv2.imwrite(str(args.out / f"{stem}.png"), chw.transpose(1, 2, 0))  # planar BGR -> HWC BGR
    print(f"wrote {len(stems)} images ({chw.shape[2]}x{chw.shape[1]}) to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
