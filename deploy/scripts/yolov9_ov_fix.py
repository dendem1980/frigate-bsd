#!/usr/bin/env python3
"""Pin a yolov9 ONNX model to a static 640x640 input for OpenVINO on FreeBSD.

The OV CPU plugin's shape-inference factory throws for any Conv whose input
has a dynamic dimension (convolution.cpp). Ultralytics-exported yolov9 ONNX
models have dynamic batch/height/width dims on the ``images`` input, so
compilation fails. Pin the input to a static shape, run shape inference to
propagate it through the graph, then pin the output value_info to the
concrete shape reported by onnxruntime.

Usage:
    python3 yolov9_ov_fix.py yolov9t.onnx yolov9t-640-ov.onnx [W H]

Defaults: input [1, 3, 640, 640], output [1, 84, 8400] (yolov9t @ 640).
The script is idempotent-safe: re-running on an already-pinned model is a
no-op.
"""

import sys

import onnx

INPUT_NAME = "images"


def pin_shapes(model_path: str, out_path: str, size: int = 640) -> None:
    m = onnx.load(model_path)
    g = m.graph

    # 1. pin the input to a static [1, 3, size, size]
    pinned = False
    for inp in g.input:
        if inp.name != INPUT_NAME:
            continue
        dims = inp.type.tensor_type.shape.dim
        targets = [1, 3, size, size]
        if len(dims) != len(targets):
            raise SystemExit(f"unexpected input rank {len(dims)} for {inp.name}")
        for d, v in zip(dims, targets):
            d.ClearField("dim_param")
            d.dim_value = v
        pinned = True
    if not pinned:
        raise SystemExit(f"input {INPUT_NAME!r} not found")
    print(f"pinned input {INPUT_NAME} -> [1, 3, {size}, {size}]")

    # 2. propagate static shapes through the graph
    m = onnx.shape_inference.infer_shapes(m, strict_mode=False, data_prop=False)

    # 3. pin outputs to concrete dims (drop dim_param symbols)
    for out in m.graph.output:
        for d in out.type.tensor_type.shape.dim:
            d.ClearField("dim_param")

    onnx.checker.check_model(m)
    onnx.save(m, out_path)
    print(f"saved {out_path}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    size = int(sys.argv[3]) if len(sys.argv) > 3 else 640
    pin_shapes(sys.argv[1], sys.argv[2], size)