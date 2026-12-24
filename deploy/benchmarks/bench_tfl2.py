#!/usr/local/bin/python3
"""TFLite CPU bench v2 — env-driven:
  BENCH_FRAMES=/path/raw.uint8.rgb(letterboxed 320x320)  BENCH_NFRAMES=90
argv: model labelmap threads tag [preproc]
preproc:
  raw255  — dbro yolo tflite fp32/fp16: float32 input 0..255 (norm baked in graph)
  mobiledet — ssdlite_mobiledet QAT: RGB -> [-1,1] -> uint8 quant (scale 1/128, zp 128)
Output decode:
  yolo [1,2100,22] / [1,84,8400] single-output, or
  mobiledet 4 outputs: boxes[1,10,4] (ymin,xmin,ymax,xmax norm), classes[1,10],
  scores[1,10], num[1]
Adds: rss_init_mb, conf stats, class histogram."""
import sys, time, os, json
import numpy as np
import cv2
import psutil
from ai_edge_litert.interpreter import Interpreter

CONF = float(os.environ.get("BENCH_CONF", "0.4"))
IOU = 0.45
FRAMES = os.environ.get("BENCH_FRAMES", "/tmp/opencode/bench9/test_frames_640.raw")
N_FRAMES = int(os.environ.get("BENCH_NFRAMES", "60"))
PROC = psutil.Process()


def load_labels(path):
    out = []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        out.append(parts[1] if len(parts) == 2 and parts[0].isdigit() else line)
    return out


def load_frames():
    raw = np.fromfile(FRAMES, dtype=np.uint8)
    assert raw.size % (320 * 320 * 3) == 0, f"bad raw size {raw.size}"
    total = raw.size // (320 * 320 * 3)
    assert total >= N_FRAMES, f"raw has only {total} frames, need {N_FRAMES}"
    return raw.reshape(total, 320, 320, 3)[:N_FRAMES]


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


def make_input(fr, preproc):
    if preproc == "mobiledet":
        norm = fr.astype(np.float32) / 127.5 - 1.0  # [-1,1]
        q = np.clip(np.round(norm * 128.0) + 128.0, 0, 255).astype(np.uint8)
        return np.stack(q)
    if preproc == "raw255":
        # legacy saturated mode, kept for reproducing old (invalid) results
        return np.stack([f.astype(np.float32) for f in fr])
    # norm01: CORRECT for dbro tflite (matches prod float /255)
    return np.stack([f.astype(np.float32) / 255.0 for f in fr])


def decode_yolo(out):
    o = out[0] if out.ndim == 3 else out  # [22,2100] channel-first or [2100,22]
    if o.shape[0] in (22, 84):
        o = o.T  # -> [N, 4+nc]
    cx, cy, w, h = o[:, 0], o[:, 1], o[:, 2], o[:, 3]
    cls = o[:, 4:]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    return boxes, cls.max(axis=1), cls.argmax(axis=1)


def decode_ssd(boxes_n, classes, scores, num, res):
    if boxes_n.ndim == 3:
        boxes_n = boxes_n[0]
    if classes.ndim > 1:
        classes = classes[0]
    if scores.ndim > 1:
        scores = scores[0]
    n = int(num[0])
    boxes_n, classes, scores = boxes_n[:n], classes[:n], scores[:n]
    if n == 0:
        return np.zeros((0, 4)), np.zeros(0, np.int32), np.zeros(0)
    y1, x1, y2, x2 = boxes_n[:, 0], boxes_n[:, 1], boxes_n[:, 2], boxes_n[:, 3]
    boxes = np.stack([x1 * res, y1 * res, x2 * res, y2 * res], axis=1)
    return boxes, classes.astype(np.int32), scores


def run(model, labelmap, threads, tag, preproc):
    it = Interpreter(model_path=model, num_threads=threads)
    it.allocate_tensors()
    rss_init = round(PROC.memory_info().rss / 1048576.0, 1)
    ind = it.get_input_details()[0]
    outs = it.get_output_details()
    is_ssd = len(outs) == 4

    fr = load_frames()
    x = make_input(fr, preproc)

    labels = load_labels(labelmap)
    per_ms, confs = [], []
    det_raw = det_nms = 0
    hist = {}
    t0 = time.monotonic()
    for i in range(N_FRAMES):
        ti = time.monotonic()
        it.set_tensor(ind["index"], x[i : i + 1])
        it.invoke()
        per_ms.append((time.monotonic() - ti) * 1000.0)
        if is_ssd:
            b, c, s = [it.get_tensor(o["index"]) for o in outs[:3]]
            num = it.get_tensor(outs[3]["index"])
            boxes, cid, scores = decode_ssd(b, c, s, num, 320)
        else:
            out = it.get_tensor(outs[0]["index"])
            boxes, scores, cid = decode_yolo(out)
        m = scores > CONF
        det_raw += int(m.sum())
        if m.any():
            for cc in cid[m]:
                k = labels[cc] if cc < len(labels) else str(cc)
                hist[k] = hist.get(k, 0) + 1
            confs.append(scores[m])
            det_nms += len(nms(boxes[m], scores[m], IOU))
    wall = time.monotonic() - t0
    ms = np.array(per_ms)
    allconf = np.concatenate(confs) if confs else np.array([0.0])
    import resource
    ru = resource.getrusage(resource.RUSAGE_SELF)
    res_dict = {
        "tag": tag, "model": os.path.basename(model), "res": 320, "threads": threads,
        "video": os.path.basename(FRAMES).replace(".raw", ""),
        "engine": "ssd" if is_ssd else "yolo",
        "init_s": None,
        "fps": round(N_FRAMES / wall, 2),
        "ms_mean": round(float(ms.mean()), 1),
        "ms_p95": round(float(np.percentile(ms, 95)), 1),
        "eff_cores": round((ru.ru_utime + ru.ru_stime) / wall, 2),
        "rss_init_mb": rss_init,
        "rss_mb": round(PROC.memory_info().rss / 1048576.0, 1),
        "det_raw_total": det_raw,
        "det_nms_total": det_nms,
        "conf_mean": round(float(allconf.mean()), 3),
        "conf_max": round(float(allconf.max()), 3),
        "class_hist": dict(sorted(hist.items(), key=lambda kv: -kv[1])),
    }
    print("RESULT " + json.dumps(res_dict), flush=True)


if __name__ == "__main__":
    model, labelmap, threads, tag = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    preproc = sys.argv[5] if len(sys.argv) > 5 else "raw255"
    run(model, labelmap, threads, tag, preproc)