#!/usr/local/bin/python3
"""Extract calibration frames: per video, up to 90 evenly spaced frames,
letterboxed to 320x320 (pad value 114), saved as raw uint8 RGB.
Decode via system ffmpeg pipe (venv cv2 has no h264 decoder)."""
import subprocess, json, os
import numpy as np
import cv2

FF = "/usr/lib/ffmpeg/bin/ffmpeg"
FP = "/usr/lib/ffmpeg/bin/ffprobe"
VDIR = "/tmp/opencode/bench9/calib_videos"
ODIR = "/tmp/opencode/bench9/frames320"
os.makedirs(ODIR, exist_ok=True)
RES = 320
PAD = 114
TARGET = 90

videos = [
    ("ultralytics_ci_demo", 62),
    ("kitti-inference-vid", 498),
    ("dashboard_sample", 312),
    ("ground-vehicles-airport", 150),
    ("parking-management-compressed", 150),
    ("People-counting-compressed", 250),
    ("birds-track-compressed", 132),
]

manifest = {}
for name, total in videos:
    src = f"{VDIR}/{name}.mp4"
    n = min(TARGET, total)
    idx = set(int(round(i * (total - 1) / (n - 1))) for i in range(n)) if n > 1 else {0}
    # probe geometry
    p = subprocess.run([FP, "-v", "error", "-select_streams", "v:0",
                        "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", src],
                       capture_output=True, text=True)
    w, h = map(int, p.stdout.strip().split("x"))
    proc = subprocess.Popen([FF, "-v", "error", "-i", src, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    fsz = w * h * 3
    kept = []
    fi = 0
    while True:
        buf = proc.stdout.read(fsz)
        if len(buf) < fsz:
            break
        if fi in idx:
            fr = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
            s = RES / max(w, h)
            nw, nh = int(round(w * s)), int(round(h * s))
            r = cv2.resize(fr, (nw, nh), interpolation=cv2.INTER_AREA)
            canvas = np.full((RES, RES, 3), PAD, dtype=np.uint8)
            oy, ox = (RES - nh) // 2, (RES - nw) // 2
            canvas[oy:oy + nh, ox:ox + nw] = r
            kept.append(canvas)
        fi += 1
    proc.stdout.close()
    proc.wait()
    arr = np.stack(kept)
    out = f"{ODIR}/{name}.raw"
    arr.tofile(out)
    manifest[name] = {"video": src, "src_wh": [w, h], "src_frames": total,
                      "used_frames": len(kept), "out": out,
                      "bytes": os.path.getsize(out)}
    print(f"{name}: {len(kept)} frames -> {out} ({os.path.getsize(out)} bytes)", flush=True)

with open(f"{ODIR}/manifest.json", "w") as f:
    json.dump(manifest, f, indent=1)
print("DONE")