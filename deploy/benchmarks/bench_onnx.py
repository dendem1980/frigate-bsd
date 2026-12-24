#!/usr/local/bin/python3
"""ONNX YOLOv9 CPU bench on .9 — methodology from memory (mem_frigate_bench_20261224):
60 frames RGB 640x640 raw; 320 via cv2.resize INTER_AREA; honest threads via
forced SessionOptions.intra_op_num_threads; metrics fps/ms_mean/p95/eff_cores/RSS/det_total.
"""
import sys, time, os, json
import numpy as np
import cv2

import os
FRAMES = os.environ.get("BENCH_FRAMES", "/tmp/opencode/bench9/test_frames_640.raw")
N_FRAMES = 60
CONF = 0.4
IOU = 0.45


def load_labels(path):
    """frigate labelmap: 'N name' lines or bare names; return list index->name."""
    out = []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) == 2 and parts[0].isdigit():
            out.append(parts[1])
        else:
            out.append(line)
    return out


def load_frames(res):
    raw = np.fromfile(FRAMES, dtype=np.uint8)
    assert raw.size == N_FRAMES * 640 * 640 * 3, f"bad raw size {raw.size}"
    fr = raw.reshape(N_FRAMES, 640, 640, 3)
    if res != 640:
        fr = np.stack([cv2.resize(f, (res, res), interpolation=cv2.INTER_AREA) for f in fr])
    return fr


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


def decode(out, res):
    """out: [1, 22, 2100] or [1, 84, 8400] -> (boxes xyxy, scores)."""
    o = out[0].T  # [N, 4+nc]
    cx, cy, w, h = o[:, 0], o[:, 1], o[:, 2], o[:, 3]
    cls = o[:, 4:]
    scale = res / 320.0 if o.shape[1] == 22 and res != 320 else 1.0
    # ultralytics export: coords already in input-pixel units for the model's native res
    x1, y1 = cx - w / 2, cy - h / 2
    x2, y2 = cx + w / 2, cy + h / 2
    boxes = np.stack([x1, y1, x2, y2], axis=1)
    cid = cls.argmax(axis=1)
    scores = cls.max(axis=1)
    return boxes, scores, cid


def run(model, labelmap, res, threads, tag):
    import onnxruntime as ort
    import resource

    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.intra_op_num_threads = threads  # forced patch (ORT ignores env vars)
    so.inter_op_num_threads = 1
    t0 = time.monotonic()
    sess = ort.InferenceSession(model, sess_options=so, providers=["CPUExecutionProvider"])
    init_s = time.monotonic() - t0
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    fr = load_frames(res)
    # NOTE: dbro v22 + illuni -ov exports expect RAW 0..255 float input (scale baked in graph);
    # verified empirically: /255 input -> zero detections, 0..255 -> valid boxes.
    x = np.stack([f.transpose(2, 0, 1) for f in fr.astype(np.float32)])  # [60,3,H,W]

    per_ms = []
    det_raw = 0
    det_nms = 0
    labels = load_labels(labelmap)
    t0 = time.monotonic()
    for i in range(N_FRAMES):
        ti = time.monotonic()
        out = sess.run([out_name], {in_name: x[i : i + 1]})[0]
        per_ms.append((time.monotonic() - ti) * 1000.0)
        boxes, scores, cid = decode(out, res)
        m = scores > CONF
        det_raw += int(m.sum())
        if m.any():
            keep = nms(boxes[m], scores[m], IOU)
            det_nms += len(keep)
    wall = time.monotonic() - t0
    ru = resource.getrusage(resource.RUSAGE_SELF)
    ms = np.array(per_ms)
    res_dict = {
        "tag": tag, "model": os.path.basename(model), "res": res, "threads": threads,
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
    # detection class histogram (first frame sanity)
    out0 = sess.run([out_name], {in_name: x[0:1]})[0]
    boxes, scores, cid = decode(out0, res)
    m = scores > CONF
    if m.any():
        hist = {}
        for c in cid[m]:
            hist[labels[c] if c < len(labels) else str(c)] = hist.get(labels[c], 0) + 1
        print("frame0 detections:", json.dumps(hist), flush=True)


if __name__ == "__main__":
    model, labelmap, res, threads, tag = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    run(model, labelmap, res, threads, tag)