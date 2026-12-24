"""ncnn benchmark: NcnnDetector (frigate plugin) on test frames.
Usage: bench_ncnn.py <size> <threads>  (NCNN_FORCE_CPU=1 forces CPU path)
"""
import json
import os
import resource
import sys
import time

import numpy as np

size = sys.argv[1]
threads = int(sys.argv[2])

os.environ.setdefault("NCNN_FORCE_CPU", "1")

FRAMES = np.fromfile("/tmp/test_frames.raw", dtype=np.uint8)
N_FRAMES = FRAMES.size // (640 * 640 * 3)
N_USE = min(60, N_FRAMES)
print(f"frames available: {N_FRAMES}, using {N_USE}", flush=True)

import ncnn
print("vulkan gpu count:", ncnn.get_gpu_count(), flush=True)

sys.path.insert(0, "/root/frigate-bsd/frigate")
from frigate.detectors.plugins.ncnn import NcnnDetector, NcnnDetectorConfig

cfg_dict = {
    "model": {
        "path": f"/usr/local/share/frigate/models/yolov9{size}-640.ncnn.param",
        "model_type": "yolo-generic",
        "width": 640,
        "height": 640,
        "input_tensor": "nchw",
        "input_dtype": "float",
        "input_pixel_format": "rgb",
        "labelmap_path": "/usr/local/share/frigate/models/labelmap.txt",
    },
    "use_fp16": False,
}

t0 = time.perf_counter()
det = NcnnDetector(NcnnDetectorConfig(type="ncnn", **cfg_dict))
det.net.opt.num_threads = threads
init_s = time.perf_counter() - t0
print(f"vulkan={det.net.opt.use_vulkan_compute} num_threads={det.net.opt.num_threads}", flush=True)

rss_after_load = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

frames = FRAMES[: N_USE * 640 * 640 * 3].reshape(N_USE, 640, 640, 3)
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
    "backend": "ncnn",
    "tag": f"yolov9{size}-640",
    "res": 640,
    "threads": threads,
    "vulkan": bool(det.net.opt.use_vulkan_compute),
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
