# Copyright (c) 2026, Black Sesame Technologies Inc.
# SPDX-License-Identifier: MIT
"""Pre/post-processing for YOLO detection models with raw per-stride heads.

Single source of truth for the Python demo, the COCO evaluator and the
validation scripts. The C++ runtime (image_process.cpp) mirrors preprocess().

Model contract
  board input : uint8 1x3x640x640, BGR planar. The model is compiled with
          source_image_format BGR / target RGB, so the NPU input stage converts
          BGR -> RGB and applies the scale itself (verified against the compiler's
          reference input, which is the first calibration image in BGR planar order).
  ONNX input (float model and quant_model.onnx): RGB, float = uint8 / 256.
          The NPU input stage only accepts scales that are multiples of 2^-12, so
          1/255 is replaced by 1/256 and export_onnx_yolo.py folds 256/255 into
          the first conv; the exported ONNX is therefore exact for uint8 / 256.
  output: one tensor per stride (8, 16, 32): channels = 4*reg_max DFL box logits
          followed by nc class logits (no sigmoid).
"""
import cv2
import numpy as np

INPUT_SIZE = 640
REG_MAX = 16
PAD_VALUE = 114
MEAN = (0.0, 0.0, 0.0)
SCALE = (1 / 256.0,) * 3   # 0.00390625, see module docstring

# COCO 80 class names, index = class id of the raw heads (same list as runtime/cpp/src/coco_info.h)
COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
)


def letterbox_params(h, w, size=INPUT_SIZE):
    """Scale ratio, resized size and (top, bottom, left, right) padding.

    Same arithmetic as letterbox_params() in the C++ runtime: round half up,
    odd padding puts the extra pixel at the bottom / right.
    """
    r = min(size / h, size / w)
    nw, nh = int(np.floor(w * r + 0.5)), int(np.floor(h * r + 0.5))
    top, left = (size - nh) // 2, (size - nw) // 2
    return r, (nw, nh), (top, size - nh - top, left, size - nw - left)


def preprocess(bgr):
    """BGR HxWx3 uint8 -> letterboxed BGR planar uint8 CHW (what the NPU consumes)."""
    h, w = bgr.shape[:2]
    _, (nw, nh), (top, bottom, left, right) = letterbox_params(h, w)
    img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT,
                             value=(PAD_VALUE,) * 3)
    return np.ascontiguousarray(img.transpose(2, 0, 1))


def to_float_input(chw):
    """Board input (uint8 BGR planar) -> ONNX input (float32 RGB NCHW).

    Same as the compiler's image_process_config: BGR -> RGB, then (x - mean) * scale.
    """
    x = chw[::-1].astype(np.float32)
    mean = np.asarray(MEAN, np.float32).reshape(3, 1, 1)
    scale = np.asarray(SCALE, np.float32).reshape(3, 1, 1)
    return ((x - mean) * scale)[None]


def nchw_to_hwc(t):
    """ONNX output 1xCxHxW -> HxWxC (the layout PyBSNN returns)."""
    t = np.asarray(t)
    return t[0].transpose(1, 2, 0) if t.ndim == 4 else t


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _nms(boxes, scores, iou_thr):
    order = np.argsort(-scores, kind="stable")
    x1, y1, x2, y2 = boxes.T
    area = (x2 - x1) * (y2 - y1)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        iw = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
        ih = np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
        inter = iw * ih
        iou = inter / (area[i] + area[rest] - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return np.asarray(keep, dtype=np.int64)


def postprocess(outputs_hwc, orig_hw, conf_thr=0.25, iou_thr=0.45, max_det=300,
                max_nms=30000, nc=80):
    """Decode raw heads -> (boxes xyxy in original image pixels, scores, class ids).

    outputs_hwc: list of HxWxC float arrays, any order (stride from H).
    Best class per anchor; class-aware NMS.
    """
    boxes, scores, cls = [], [], []
    for t in outputs_hwc:
        t = np.asarray(t, np.float32)
        h, w, c = t.shape
        stride = INPUT_SIZE // w
        reg = c - nc
        t = t.reshape(-1, c)
        logits = t[:, reg:]
        cid = logits.argmax(1)
        best = logits[np.arange(len(cid)), cid]
        conf = _sigmoid(best)
        m = conf > conf_thr
        if not m.any():
            continue
        idx = np.nonzero(m)[0]
        d = t[idx, :reg].reshape(-1, 4, reg // 4)
        d = np.exp(d - d.max(2, keepdims=True))
        d = (d / d.sum(2, keepdims=True)) @ np.arange(reg // 4, dtype=np.float32)
        gx = (idx % w).astype(np.float32) + 0.5
        gy = (idx // w).astype(np.float32) + 0.5
        boxes.append(np.stack([gx - d[:, 0], gy - d[:, 1], gx + d[:, 2], gy + d[:, 3]], 1) * stride)
        scores.append(conf[idx])
        cls.append(cid[idx])
    if not boxes:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64)
    boxes, scores, cls = np.concatenate(boxes), np.concatenate(scores), np.concatenate(cls)
    if scores.size > max_nms:
        top = np.argsort(-scores, kind="stable")[:max_nms]
        boxes, scores, cls = boxes[top], scores[top], cls[top]
    keep = _nms(boxes + cls[:, None] * 7680.0, scores, iou_thr)[:max_det]
    boxes, scores, cls = boxes[keep], scores[keep], cls[keep]
    # undo letterbox
    oh, ow = orig_hw
    r, _, (top, _, left, _) = letterbox_params(oh, ow)
    boxes = (boxes - np.array([left, top, left, top], np.float32)) / r
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, ow)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, oh)
    return boxes, scores, cls
