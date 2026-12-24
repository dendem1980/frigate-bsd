"""320 benchmark: frigate ONNXDetector/OvDetector on explicit model.
Usage: bench_320.py <backend> <model> <labelmap> <res> <threads> <tag>
ORT: injects SessionOptions(intra_op_num_threads=threads).
OV:  OV_CPU_THREAD_NUM env (verify via eff_cores).
"""
import json
import os
import resource
import sys
import time

import numpy as np

backend = sys.argv[1]
model_path = sys.argv[2]
labelmap = sys.argv[3]
res = int(sys.argv[4])
threads = int(sys.argv[5])
tag = sys.argv[6]

os.environ["OMP_NUM_THREADS"] = str(threads)
os.environ["OMP_THREAD_LIMIT"] = str(threads)
os.environ["OV_CPU_THREAD_NUM"] = str(threads)

if backend == "onnx":
    import onnxruntime as ort
    _Orig = ort.InferenceSession
    class _Patched(_Orig):
        def __init__(self, *a, **kw):
            so = kw.get("sess_options")
            if so is None:
                so = ort.SessionOptions()
            so.intra_op_num_threads = threads
            so.inter_op_num_threads = 1
            kw["sess_options"] = so
            super().__init__(*a, **kw)
    ort.InferenceSession = _Patched

if backend == "openvino":
    import openvino as ov
    _OrigCore = ov.Core
    class _PatchedCore(_OrigCore):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            try:
                self.set_property("CPU", ("INFERENCE_NUM_THREADS", str(threads)))
            except Exception as e:
                print("ov set_property failed:", e, flush=True)
    ov.Core = _PatchedCore

import cv2

FRAMES = np.fromfile("/tmp/test_frames.raw", dtype=np.uint8)
N_FRAMES = FRAMES.size // (640 * 640 * 3)
N_USE = min(60, N_FRAMES)
print(f"frames available: {N_FRAMES}, using {N_USE}", flush=True)

sys.path.insert(0, "/root/frigate-bsd/frigate")
from frigate.detectors.plugins.onnx import ONNXDetector, ONNXDetectorConfig
from frigate.detectors.plugins.openvino import OvDetector, OvDetectorConfig

cfg_dict = {
    "device": "CPU",
    "model": {
        "path": model_path,
        "model_type": "yolo-generic",
        "width": res,
        "height": res,
        "input_tensor": "nchw",
        "input_dtype": "float",
        "input_pixel_format": "rgb",
        "labelmap_path": labelmap,
    },
}

t0 = time.perf_counter()
if backend == "onnx":
    det = ONNXDetector(ONNXDetectorConfig(type="onnx", **cfg_dict))
else:
    det = OvDetector(OvDetectorConfig(type="openvino", **cfg_dict))
init_s = time.perf_counter() - t0
rss_after_load = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

frames640 = FRAMES[: N_USE * 640 * 640 * 3].reshape(N_USE, 640, 640, 3)
frames = np.stack([cv2.resize(f, (res, res), interpolation=cv2.INTER_AREA) for f in frames640])
x = np.ascontiguousarray((frames.astype(np.float32) / 255.0).transpose(0, 3, 1, 2))

ru0 = resource.getrusage(resource.RUSAGE_SELF)
t_wall0 = time.perf_counter()
times = []
ndet_total = 0
for i in range(N_USE):
    t0 = time.perf_counter()
    dets = det.detect_raw(x[i:i+1])
    times.append(time.perf_counter() - t0)
    ndet_total += len(dets)
wall = time.perf_counter() - t_wall0
ru1 = resource.getrusage(resource.RUSAGE_SELF)

cpu_s = (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)
times_s = np.array(times)
res_out = {
    "backend": backend,
    "tag": tag,
    "res": res,
    "threads": threads,
    "frames": N_USE,
    "init_s": round(init_s, 2),
    "wall_s": round(wall, 2),
    "fps": round(N_USE / wall, 2),
    "ms_mean": round(float(times_s.mean()) * 1000, 1),
    "ms_p95": round(float(np.percentile(times_s, 95)) * 1000, 1),
    "eff_cores": round(cpu_s / wall, 2),
    "cpu_pct_of_1core": round(cpu_s / wall * 100, 1),
    "peak_rss_mb": round(ru1.ru_maxrss / 1024, 1),
    "rss_after_load_mb": round(rss_after_load / 1024, 1),
    "detections_total": ndet_total,
}
print("RESULT " + json.dumps(res_out), flush=True)
