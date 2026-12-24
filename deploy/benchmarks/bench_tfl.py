"""cpu_tfl benchmark: CpuTfl (frigate plugin) + ssdlite_mobiledet tflite (320).
Usage: bench_tfl.py <threads>
"""
import json
import resource
import sys
import time

import cv2
import numpy as np

threads = int(sys.argv[1])

FRAMES = np.fromfile("/tmp/test_frames.raw", dtype=np.uint8)
N_FRAMES = FRAMES.size // (640 * 640 * 3)
N_USE = min(60, N_FRAMES)
print(f"frames available: {N_FRAMES}, using {N_USE}", flush=True)

sys.path.insert(0, "/root/frigate-bsd/frigate")
from frigate.detectors.plugins.cpu_tfl import CpuDetector, CpuDetectorConfig

cfg_dict = {
    "num_threads": threads,
    "model": {
        "path": "/usr/local/share/frigate/models/cpu_model.tflite",
        "model_type": "ssd-mobilenet",
        "width": 320,
        "height": 320,
        "input_tensor": "nhwc",
        "input_dtype": "int",
        "input_pixel_format": "rgb",
        "labelmap_path": "/usr/local/share/frigate/models/labelmap.txt",
    },
}

t0 = time.perf_counter()
det = CpuDetector(CpuDetectorConfig(type="cpu", **cfg_dict))
init_s = time.perf_counter() - t0
rss_after_load = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

frames = FRAMES[: N_USE * 640 * 640 * 3].reshape(N_USE, 640, 640, 3)
xs = np.stack([cv2.resize(f, (320, 320), interpolation=cv2.INTER_AREA) for f in frames])
xs = np.ascontiguousarray(xs)

ru0 = resource.getrusage(resource.RUSAGE_SELF)
t_wall0 = time.perf_counter()
times = []
ndet_total = 0
for i in range(N_USE):
    t0 = time.perf_counter()
    dets = det.detect_raw(xs[i:i+1])
    times.append(time.perf_counter() - t0)
    ndet_total += len(dets)
wall = time.perf_counter() - t_wall0
ru1 = resource.getrusage(resource.RUSAGE_SELF)

cpu_s = (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)
times_s = np.array(times)
res_out = {
    "backend": "cpu_tfl",
    "tag": "ssdlite_mobiledet_320",
    "res": 320,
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
