#!/usr/bin/env python3
"""PTQ int8 from onnx2tf saved_model, in jail 109.
Variant A: weights-only dynamic range quant (float IO) - safe for CPU/XNNPACK.
Variant B: full int8 (int8 IO) - may fail on unsupported ops; caught."""
import sys
import numpy as np
import tensorflow as tf

saved_model = sys.argv[1]
calib_npz = sys.argv[2]  # npy [N,3,320,320] float32 0..255
out_a = sys.argv[3]
out_b = sys.argv[4]

cal = np.load(calib_npz)
print("calib:", cal.shape, cal.dtype)


def rep():
    for i in range(cal.shape[0]):
        yield [cal[i : i + 1]]


# Variant A: weights-only (float in/out)
try:
    conv = tf.lite.TFLiteConverter.from_saved_model(saved_model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    tfl_a = conv.convert()
    open(out_a, "wb").write(tfl_a)
    print("A weights-only int8 OK:", len(tfl_a), "bytes ->", out_a)
except Exception as e:
    print("A FAILED:", type(e).__name__, str(e)[:300])

# Variant B: full int8
try:
    conv = tf.lite.TFLiteConverter.from_saved_model(saved_model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.uint8
    conv.inference_output_type = tf.float32
    tfl_b = conv.convert()
    open(out_b, "wb").write(tfl_b)
    print("B full-int8 OK:", len(tfl_b), "bytes ->", out_b)
except Exception as e:
    print("B FAILED:", type(e).__name__, str(e)[:300])