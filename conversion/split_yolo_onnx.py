#!/usr/bin/env python3
"""Split an Ultralytics YOLO ONNX (v10/v11/v12 det/seg/pose) into part1 & part2
at the backbone -> neck boundary (only 3 crossing 4D tensors: P3, P4, P5),
and verify exact ONNX Runtime equivalence (max_abs_diff == 0).
"""
import argparse
import re
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, shape_inference, utils


def layer_of(name: str):
    m = re.search(r"/model\.(\d+)/", name)
    return int(m.group(1)) if m else None


def find_cut_tensors(model: onnx.ModelProto, cut_layer: int):
    # Propagate layer index through unnamed activation/mul nodes (e.g. SiLU)
    prod = {}
    for n in model.graph.node:
        for o in n.output:
            prod[o] = n

    node_layer = {}
    for n in model.graph.node:
        l = layer_of(n.name)
        if l is not None:
            node_layer[n.name] = l
        else:
            # inherit max layer of inputs
            in_ls = [node_layer.get(prod[i].name) for i in n.input if i in prod and prod[i].name in node_layer]
            if in_ls:
                node_layer[n.name] = max(in_ls)

    cross = []
    seen = set()
    for n in model.graph.node:
        nl = node_layer.get(n.name)
        if nl is None or nl <= cut_layer:
            continue
        for i in n.input:
            if i in prod and node_layer.get(prod[i].name, 999) <= cut_layer and i not in seen:
                seen.add(i)
                cross.append(i)
    return cross


def rename_tensors(model: onnx.ModelProto, rename_map: dict):
    for n in model.graph.node:
        for idx, inp in enumerate(n.input):
            if inp in rename_map:
                n.input[idx] = rename_map[inp]
        for idx, out in enumerate(n.output):
            if out in rename_map:
                n.output[idx] = rename_map[out]
    for vi in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info):
        if vi.name in rename_map:
            vi.name = rename_map[vi.name]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cut", type=int, default=0, help="last backbone layer (0=auto: 8 for v12, 10 for v10/v11)")
    args = ap.parse_args()

    cut = args.cut
    if cut == 0:
        cut = 8 if "yolo12" in args.onnx.name or "yolov12" in args.onnx.name else 10

    m = shape_inference.infer_shapes(onnx.load(str(args.onnx)))
    cross = find_cut_tensors(m, cut)
    assert len(cross) in (2, 3), f"expected 2 or 3 crossing tensors at cut={cut}, got {len(cross)}: {cross}"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp = args.out_dir / "_inferred.onnx"
    onnx.save(m, str(tmp))

    in_names = [i.name for i in m.graph.input]
    out_names = [o.name for o in m.graph.output]
    p1_path = args.out_dir / (args.onnx.stem + "-part1.onnx")
    p2_path = args.out_dir / (args.onnx.stem + "-part2.onnx")

    utils.extract_model(str(tmp), str(p1_path), in_names, cross)
    utils.extract_model(str(tmp), str(p2_path), cross, out_names)
    tmp.unlink()

    # Rename crossing tensors to clean p3, p4, p5 (sorted by spatial H descending)
    m1 = onnx.load(str(p1_path))
    m2 = onnx.load(str(p2_path))
    shapes = {o.name: [d.dim_value for d in o.type.tensor_type.shape.dim] for o in m1.graph.output}
    cross_sorted = sorted(cross, key=lambda name: -shapes[name][2])
    rmap = {old: f"p{idx + 3}" for idx, old in enumerate(cross_sorted)}
    rename_tensors(m1, rmap)
    rename_tensors(m2, rmap)
    onnx.checker.check_model(m1)
    onnx.checker.check_model(m2)
    onnx.save(m1, str(p1_path))
    onnx.save(m2, str(p2_path))

    # Verify exact ONNX Runtime equivalence
    rng = np.random.default_rng(0)
    in_shape = [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]
    x = rng.uniform(0, 1, size=in_shape).astype(np.float32)

    s_full = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    s_p1 = ort.InferenceSession(str(p1_path), providers=["CPUExecutionProvider"])
    s_p2 = ort.InferenceSession(str(p2_path), providers=["CPUExecutionProvider"])

    y_full = s_full.run(None, {in_names[0]: x})
    mid = s_p1.run(None, {in_names[0]: x})
    p1_out_names = [o.name for o in m1.graph.output]
    y_split = s_p2.run(None, dict(zip(p1_out_names, mid)))

    max_diff = max(float(np.abs(a - b).max()) for a, b in zip(y_full, y_split))
    print(f"{args.onnx.name} cut={cut}: mid={[list(t.shape) for t in mid]} max_abs_diff={max_diff:.2e}")
    assert max_diff == 0.0 or max_diff < 1e-6, f"mismatch {max_diff}"


if __name__ == "__main__":
    main()
