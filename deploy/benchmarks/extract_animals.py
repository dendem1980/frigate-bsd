#!/usr/local/bin/python3
"""Extract frames from animal webm via ffmpeg letterbox filter (fast for 4K)."""
import subprocess, os
import numpy as np

FF = "/usr/lib/ffmpeg/bin/ffmpeg"
VDIR = "/tmp/opencode/bench9/calib_videos"
ODIR = "/tmp/opencode/bench9/frames320"
RES, PAD, TARGET, DECODE_MAX = 320, 114, 90, 150

VF = (f"scale={RES}:{RES}:force_original_aspect_ratio=decrease,"
      f"pad={RES}:{RES}:(ow-iw)/2:(oh-ih)/2:color=0x727272")

for name in ("goose_swimming", "chicken_hypnosis"):
    src = f"{VDIR}/{name}.webm"
    proc = subprocess.Popen(
        [FF, "-v", "error", "-i", src, "-frames:v", str(DECODE_MAX),
         "-vf", VF, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    fsz = RES * RES * 3
    frames = []
    while len(frames) < DECODE_MAX:
        buf = proc.stdout.read(fsz)
        if len(buf) < fsz:
            break
        frames.append(np.frombuffer(buf, dtype=np.uint8).reshape(RES, RES, 3))
    proc.stdout.close()
    proc.wait()
    n = min(TARGET, len(frames))
    if len(frames) > TARGET:
        step = (len(frames) - 1) / (TARGET - 1)
        sel = [frames[int(round(i * step))] for i in range(TARGET)]
    else:
        sel = frames
    arr = np.stack(sel)
    out = f"{ODIR}/{name}.raw"
    arr.tofile(out)
    print(f"{name}: decoded={len(frames)} used={n} -> {out} ({os.path.getsize(out)}B)", flush=True)
print("DONE")