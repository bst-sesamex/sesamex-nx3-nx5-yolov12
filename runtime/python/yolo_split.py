# Copyright (c) 2026, Black Sesame Technologies Inc.
# SPDX-License-Identifier: MIT
"""Shared single-stage / two-stage (--m2) BSNNLite inference helper for YOLO demos."""
import json
import time
from pathlib import Path

import numpy as np
from pybsnn import BSNNLite


def make_p2_quantizer(part2_dir: str):
    """Read the part2 *.meta input specs, in part2 input order: ((H, W, C), scale, qmin, qmax, dtype)."""
    metas = sorted(Path(part2_dir).glob("*.meta"))
    if not metas:
        raise FileNotFoundError(f"no .meta file in part2 model directory: {part2_dir}")
    meta = json.loads(metas[0].read_text())
    it_raw = meta.get("in_tensors", {})
    tensors = [it_raw[f"tensor_{i}"] for i in range(it_raw.get("num", 0))] if isinstance(it_raw, dict) else it_raw
    specs = []
    for t in tensors:
        s = t.get("dequant_scale", t.get("scale", [1.0]))
        s = float(s[0]) if isinstance(s, list) else float(s)
        dt = t.get("dtype", "INT8").upper()
        c, w, h = t["Dim"]["size"][:3]  # .meta stores C, W, H
        if "16" in dt:
            specs.append(((h, w, c), s, -32768, 32767, np.int16))
        else:
            specs.append(((h, w, c), s, -128, 127, np.int8))
    return specs


def quantize_for_p2(outs1, specs):
    """Pair part1 outputs (HxWxC float) with part2 inputs by shape; requantize as floor(x / s + 0.5).

    Same rule as the C++ runtime (run_chained_part2) and the part2 calibration data.
    """
    by_shape = {tuple(np.shape(arr)): arr for arr in outs1}
    p2_in = []
    for shape, s, lo, hi, np_dt in specs:
        if shape not in by_shape:
            raise ValueError(f"part2 input {shape} has no part1 output of the same shape "
                             f"(part1 outputs: {sorted(by_shape)}); check that --model and --m2 match")
        q = np.clip(np.floor(by_shape[shape] / s + 0.5), lo, hi).astype(np_dt)
        p2_in.append(np.ascontiguousarray(q).reshape(-1).view(np.uint8))
    return p2_in


def run_inference(model_dir: str, chw, model2_dir: str = None):
    """Run single-stage or chained two-stage BSNNLite inference with warmup."""
    net1 = BSNNLite(model_dir)
    if not model2_dir:
        _ = net1.inference([chw])
        t0 = time.perf_counter()
        outs = net1.inference([chw])
        return outs, (time.perf_counter() - t0) * 1000.0

    net2 = BSNNLite(model2_dir)
    specs = make_p2_quantizer(model2_dir)
    _ = net2.inference(quantize_for_p2(net1.inference([chw]), specs))
    t0 = time.perf_counter()
    outs = net2.inference(quantize_for_p2(net1.inference([chw]), specs))
    return outs, (time.perf_counter() - t0) * 1000.0
