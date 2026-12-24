#!/usr/local/bin/python3
"""ONNX YOLOv9 CPU bench v2 — env-driven:
  BENCH_FRAMES=/path/raw.uint8.rgb  BENCH_NFRAMES=90
argv: model labelmap res threads tag
Adds: rss_init_mb (after model load), conf_mean/conf_max, full class histogram.
Input: RAW 0..255 float (dbro v22 has normalization baked into graph)."""
import sys, time, os, json
import numpy as np
import cv2
import psutil

CONF = 0.4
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


def load_frames(res):
    raw = np.fromfile(FRAMES, dtype=np.uint8)
    assert raw.size % (320 * 320 * 3) == 0, f"bad raw size {raw.size}"
    total = raw.size // (320 * 320 * 3)
    assert total >= N_FRAMES, f"raw has only {total} frames, need {N_FRAMES}"
    fr = raw.reshape(total, 320, 320, 3)[:N_FRAMES]
    if res != 320:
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
    o = out[0] if out.ndim == 3 else out  # [22,2100] channel-first or [2100,22]
    if o.shape[0] in (22, 84):
        o = o.T  # -> [N, 4+nc]
    cx, cy, w, h = o[:, 0], o[:, 1], o[:, 2], o[:, 3]
    cls = o[:, 4:]
    x1, y1 = cx - w / 2, cy - h / 2
    x2, y2 = cx + w / 2, cy + h / 2
    boxes = np.stack([x1, y1, x2, y2], axis=1)
    cid = cls.argmax(axis=1)
    scores = cls.max(axis=1)
    return boxes, scores, cid


def run(model, labelmap, res, threads, tag):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    t0 = time.monotonic()
    sess = ort.InferenceSession(model, sess_options=so, providers=["CPUExecutionProvider"])
    init_s = time.monotonic() - t0
    rss_init = round(PROC.memory_info().rss / 1048576.0, 1)
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    fr = load_frames(res)
    # CORRECT normalization for dbro/illuni YOLOv9 exports: /255 -> [0,1].
    # Raw 0..255 input saturates the graph (thousands of anchors, score=1.0,
    # person-dominant garbage). Verified against bus.jpg gold standard and
    # matches frigate prod input_dtype: float (_transform_input divides by 255).
    x = np.stack([f.transpose(2, 0, 1) for f in fr.astype(np.float32) / 255.0])

    labels = load_labels(labelmap)
    per_ms, confs = [], []
    det_raw = det_nms = 0
    hist = {}
    t0 = time.monotonic()
    for i in range(N_FRAMES):
        ti = time.monotonic()
        out = sess.run([out_name], {in_name: x[i : i + 1]})[0]
        per_ms.append((time.monotonic() - ti) * 1000.0)
        boxes, scores, cid = decode(out, res)
        m = scores > CONF
        det_raw += int(m.sum())
        if m.any():
            for c in cid[m]:
                k = labels[c] if c < len(labels) else str(c)
                hist[k] = hist.get(k, 0) + 1
            confs.append(scores[m])
            det_nms += len(nms(boxes[m], scores[m], IOU))
    wall = time.monotonic() - t0
    ms = np.array(per_ms)
    allconf = np.concatenate(confs) if confs else np.array([0.0])
    res_dict = {
        "tag": tag, "model": os.path.basename(model), "res": res, "threads": threads,
        "video": os.path.basename(FRAMES).replace(".raw", ""),
        "init_s": round(init_s, 2),
        "fps": round(N_FRAMES / wall, 2),
        "ms_mean": round(float(ms.mean()), 1),
        "ms_p95": round(float(np.percentile(ms, 95)), 1),
        "eff_cores": None,
        "rss_init_mb": rss_init,
        "rss_mb": round(PROC.memory_info().rss / 1048576.0, 1),
        "det_raw_total": det_raw,
        "det_nms_total": det_nms,
        "conf_mean": round(float(allconf.mean()), 3),
        "conf_max": round(float(allconf.max()), 3),
        "class_hist": dict(sorted(hist.items(), key=lambda kv: -kv[1])),
    }
    import resource
    ru = resource.getrusage(resource.RUSAGE_SELF)
    res_dict["eff_cores"] = round((ru.ru_utime + ru.ru_stime) / wall, 2)
    print("RESULT " + json.dumps(res_dict), flush=True)


if __name__ == "__main__":
    model, labelmap, res, threads, tag = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    run(model, labelmap, res, threads, tag)