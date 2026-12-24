import numpy as np
raw = np.fromfile("/tmp/opencode/bench9/test_frames_640.raw", dtype=np.uint8)
fr = raw.reshape(60, 640, 640, 3)
# 10 calibration frames spread over the clip -> 320x320 NCHW float32 0..255 (as model expects)
import cv2
idx = [0, 6, 12, 18, 24, 30, 36, 42, 48, 54]
cal = np.stack([cv2.resize(fr[i], (320, 320), interpolation=cv2.INTER_AREA) for i in idx])
cal = cal.astype(np.float32)  # already NHWC [10,320,320,3] — tflite input layout
np.save("/tmp/opencode/bench9/calib_10.npy", cal)
print("calib saved", cal.shape, cal.dtype)