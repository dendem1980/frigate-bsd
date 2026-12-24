#!/usr/local/bin/python3
"""Extract 640x640 letterboxed frames for YOLO26 (native 640 input).
Same methodology as extract_frames320.py but RES=640, pad 114."""
import subprocess, json, os
import numpy as np
import cv2

FF = "/usr/lib/ffmpeg/bin/ffmpeg"
FP = "/usr/lib/ffmpeg/bin/ffprobe"
VDIR = "/tmp/opencode/bench9/calib_videos"
ODIR = "/tmp/opencode/bench9/frames640"
os.makedirs(ODIR, exist_ok=True)
RES, PAD, TARGET = 640, 114, 90

videos = [
    ("ultralytics_ci_demo", ".mp4", 62),
    ("kitti-inference-vid", ".mp4", 498),
    ("dashboard_sample", ".mp4", 312),
    ("ground-vehicles-airport", ".mp4", 150),
    ("parking-management-compressed", ".mp4", 150),
    ("People-counting-compressed", ".mp4", 250),
    ("birds-track-compressed", ".mp4", 132),
    ("goose_swimming", ".webm", 150),
    ("chicken_hypnosis", ".webm", 150),
]

manifest = {}
for name, ext, total_src in videos:
    src = f"{VDIR}/{name}{ext}"
    n = min(TARGET, total_src)
    idx = set(int(round(i * (total_src - 1) / (n - 1))) for i in range(n)) if n > 1 else {0}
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
    manifest[name] = {"src_wh": [w, h], "src_frames": total_src, "used": len(kept),
                      "bytes": os.path.getsize(out)}
    print(f"{name}: {len(kept)} frames -> {out}", flush=True)

with open(f"{ODIR}/manifest.json", "w") as f:
    json.dump(manifest, f, indent=1)
print("DONE")