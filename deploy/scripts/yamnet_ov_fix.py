#!/usr/bin/env python3
"""Make a YAMNet ONNX export runnable under OpenVINO on FreeBSD (AVX-only).

Fixes two OpenVINO 2026.1 root causes without downgrading anything:

  1. The OV CPU-plugin Conv shape-inference factory throws for ANY Conv whose
     input carries a dynamic dimension. The TF-exported YAMNet graph has a
     dynamic ``waveform`` input, which makes every downstream Conv dynamic.
     -> Pin ``waveform`` to a static length of 15600 samples
        (frigate uses AUDIO_DURATION = 0.975 s at 16 kHz).

  2. oneDNN's MatMul kernel rejects a 3D x 2D product with
     "src and weights have inconsistent number of dimensions (3) and (2)".
     YAMNet's RFFT is decomposed by the TF export into a MatMul of the DFT
     matrix [2, 257, 512] against the signal [512, N].
     -> Reshape the DFT matrix to [514, 512], do a plain 2D x 2D MatMul, then
        Reshape the result back to [2, 257, -1]. Merging the batch dims is
        mathematically identical and oneDNN accepts it.

Usage:
    python3 yamnet_ov_fix.py INPUT.onnx OUTPUT.onnx

Requires the ``onnx`` Python package (pip install onnx). Tested onnx 1.24.
"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

INPUT_NAME = "waveform"
STATIC_LEN = 15600
DFT_NAME = "cst_rfft_512__56"
RFFT_MM_NAME = (
    "CPLX_M_StatefulPartitionedCall/yamnet_frames/"
    "tf_op_layer_RFFT/RFFTrfft__59"
)


def pin_static_input(graph):
    for inp in graph.input:
        if inp.name != INPUT_NAME:
            continue
        dims = inp.type.tensor_type.shape.dim
        if len(dims) != 1:
            raise ValueError("%s is not 1-D; unexpected graph" % INPUT_NAME)
        dims[0].ClearField("dim_param")
        dims[0].dim_value = STATIC_LEN
        return
    raise ValueError("input '%s' not found" % INPUT_NAME)


def flatten_rfft_matmul(graph):
    inits = {i.name: i for i in graph.initializer}
    if DFT_NAME not in inits:
        return  # already fixed, or a different export
    dft = numpy_helper.to_array(inits[DFT_NAME])  # [2, 257, 512]
    if dft.ndim != 3:
        raise ValueError("%s is not 3-D; unexpected graph" % DFT_NAME)
    b, f, k = dft.shape
    flat_name = DFT_NAME + "_flat"
    graph.initializer.append(
        numpy_helper.from_array(dft.reshape(b * f, k), flat_name)
    )

    idx = None
    mm = None
    for i, n in enumerate(graph.node):
        if n.name == RFFT_MM_NAME:
            idx, mm = i, n
            break
    if mm is None:
        raise ValueError("RFFT MatMul node '%s' not found" % RFFT_MM_NAME)
    if mm.op_type != "MatMul":
        raise ValueError("%s is not a MatMul" % RFFT_MM_NAME)

    mm_out = mm.output[0]  # name consumed by the rest of the graph
    mm2d = mm_out + "_mm2d"
    mm.input[0] = flat_name
    mm.output[0] = mm2d

    shape_name = mm2d + "_shape"
    graph.initializer.append(
        numpy_helper.from_array(np.array([b, f, -1], dtype=np.int64), shape_name)
    )
    reshape = helper.make_node(
        "Reshape", [mm2d, shape_name], [mm_out], name=RFFT_MM_NAME + ":0_rout"
    )
    graph.node.insert(idx + 1, reshape)


def main(argv):
    if len(argv) != 3:
        sys.stderr.write(__doc__ + "\n")
        return 2
    src, dst = argv[1], argv[2]
    model = onnx.load(src)
    pin_static_input(model.graph)
    flatten_rfft_matmul(model.graph)
    try:
        onnx.checker.check_model(model)
    except Exception as exc:  # checker can be strict on TF-export artifacts
        sys.stderr.write("warning: onnx.checker: %s\n" % exc)
    onnx.save(model, dst)
    print("wrote %s" % dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
