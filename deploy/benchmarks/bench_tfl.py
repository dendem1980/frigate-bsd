#!/usr/bin/env python3
"""TFLite YOLOv9 CPU bench on .9 (ai_edge_litert) — same methodology as bench_onnx.py.
Input: raw 0..255 float NHWC (scale baked in graph, same as source ONNX)."""
import sys, time, os, json
import numpy as np
import cv2

import os
FRAMES = os.environ.get("BENCH_FRAMES", "/tmp/opencode/bench9/test_frames_640.raw")
N_FRAMES = 60
CONF = 0.4
IOU = 0.45


def load_labels(path):
    out = []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        out.append(parts[1] if len(parts) == 2 and parts[0].isdigit() else line)
    return out


def load_frames_320():
    raw = np.fromfile(FRAMES, dtype=np.uint8)
    assert raw.size == N_FRAMES * 640 * 640 * 3
    fr = raw.reshape(N_FRAMES, 640, 640, 3)
    return np.stack([cv2.resize(f, (320, 320), interpolation=cv2.INTER_AREA) for f in fr])


def nms(boxes, scores, iou_th):
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        a1 = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        a2 = (boxes[order[1:], 2] - boxes[order[1:], 0]) * (boxes[order[1:], 3] - boxes[order[1:], 1])
        iou = inter / (a1 + a2 - inter + 1e-9)
        order = order[1:][iou <= iou_th]
    return keep


def decode(out, res=320):
    o = np.asarray(out).reshape(-1, out.shape[-1] if out.ndim > 2 else out.shape[-1])
    # expect [2100, 22] after transpose
    o = o.T if o.shape[0] != 2100 else o
    cx, cy, w, h = o[:, 0], o[:, 1], o[:, 2], o[:, 3]
    cls = o[:, 4:]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    return boxes, cls.max(axis=1), cls.argmax(axis=1)


def run(model, labelmap, threads, tag):
    from ai_edge_litert.interpreter import Interpreter
    import resource

    t0 = time.monotonic()
    interp = Interpreter(model_path=model, num_threads=threads)
    interp.allocate_tensors()
    init_s = time.monotonic() - t0
    inp = interp.get_input_details()[0]
    outp = interp.get_output_details()[0]
    print(f"in: {inp['name']} {inp['shape']} {inp['dtype']} q={inp.get('quantization')}", flush=True)
    print(f"out: {outp['name']} {outp['shape']} {outp['dtype']} q={outp.get('quantization')}", flush=True)

    fr = load_frames_320()
    in_scale, in_zero = inp.get("quantization", (0.0, 0))
    per_ms = []
    det_raw = det_nms = 0
    labels = load_labels(labelmap)
    t0 = time.monotonic()
    for i in range(N_FRAMES):
        # onnx2tf output tflite: NHWC [1,320,320,3], raw 0..255 (scale baked in graph)
        x = fr[i].astype(np.float32)[None]
        if in_scale != 0.0:
            x = (x / in_scale + in_zero).astype(inp["dtype"])
        else:
            x = x.astype(inp["dtype"])
        interp.set_tensor(inp["index"], x)
        ti = time.monotonic()
        interp.invoke()
        per_ms.append((time.monotonic() - ti) * 1000.0)
        y = interp.get_tensor(outp["index"])
        o_scale, o_zero = outp.get("quantization", (0.0, 0))
        yf = (y.astype(np.float32) * o_scale + o_zero) if o_scale != 0.0 else y.astype(np.float32)
        boxes, scores, cid = decode(yf)
        m = scores > CONF
        det_raw += int(m.sum())
        if m.any():
            det_nms += len(nms(boxes[m], scores[m], IOU))
    wall = time.monotonic() - t0
    ru = resource.getrusage(resource.RUSAGE_SELF)
    ms = np.array(per_ms)
    res_dict = {
        "tag": tag, "model": os.path.basename(model), "res": 320, "threads": threads,
        "init_s": round(init_s, 2),
        "fps": round(N_FRAMES / wall, 2),
        "ms_mean": round(float(ms.mean()), 1),
        "ms_p95": round(float(np.percentile(ms, 95)), 1),
        "eff_cores": round((ru.ru_utime + ru.ru_stime) / wall, 2),
        "rss_mb": round(ru.ru_maxrss / 1024.0, 0),
        "det_raw_total": det_raw,
        "det_nms_total": det_nms,
    }
    print("RESULT " + json.dumps(res_dict), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4])