#!/usr/local/bin/python3
"""YOLO26 end-to-end ONNX bench (separate matrix).
Env: BENCH_FRAMES (640x640 letterboxed raw uint8 RGB), BENCH_NFRAMES
argv: model labelmap res threads tag
Contract: input pixel_values [1,3,640,640] float (0..1 normalized, NCHW);
outputs: logits [1,300,80] raw class logits (sigmoid -> scores),
         pred_boxes [1,300,4] normalized coords (cx,cy,w,h in 0..1)."""
import sys, time, os, json
import numpy as np
import cv2
import psutil

CONF = float(os.environ.get("BENCH_CONF", "0.4"))
FRAMES = os.environ.get("BENCH_FRAMES", "")
N_FRAMES = int(os.environ.get("BENCH_NFRAMES", "90"))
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
    side = 640
    assert raw.size % (side * side * 3) == 0, f"bad raw size {raw.size}"
    total = raw.size // (side * side * 3)
    assert total >= N_FRAMES, f"raw has only {total} frames, need {N_FRAMES}"
    fr = raw.reshape(total, side, side, 3)[:N_FRAMES]
    if res != side:
        fr = np.stack([cv2.resize(f, (res, res), interpolation=cv2.INTER_AREA) for f in fr])
    return fr


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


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
    out_names = [o.name for o in sess.get_outputs()]

    fr = load_frames(res)
    x = np.stack([f.transpose(2, 0, 1) for f in fr.astype(np.float32) / 255.0])

    labels = load_labels(labelmap)
    per_ms, confs = [], []
    det_raw = det_nms = 0
    hist = {}
    t0 = time.monotonic()
    for i in range(N_FRAMES):
        ti = time.monotonic()
        outs = sess.run(out_names, {in_name: x[i : i + 1]})
        per_ms.append((time.monotonic() - ti) * 1000.0)
        logits = outs[0][0]          # [300, 80]
        boxes_n = outs[1][0]         # [300, 4] normalized cx,cy,w,h
        scores_all = sigmoid(logits)
        cid = scores_all.argmax(axis=1)
        scores = scores_all.max(axis=1)
        cx, cy, w, h = boxes_n[:, 0] * res, boxes_n[:, 1] * res, boxes_n[:, 2] * res, boxes_n[:, 3] * res
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
        m = scores > CONF
        det_raw += int(m.sum())
        if m.any():
            for c in cid[m]:
                k = labels[c] if c < len(labels) else str(c)
                hist[k] = hist.get(k, 0) + 1
            confs.append(scores[m])
    wall = time.monotonic() - t0
    ms = np.array(per_ms)
    allconf = np.concatenate(confs) if confs else np.array([0.0])
    import resource
    ru = resource.getrusage(resource.RUSAGE_SELF)
    res_dict = {
        "tag": tag, "model": os.path.basename(model), "res": res, "threads": threads,
        "video": os.path.basename(FRAMES).replace(".raw", ""),
        "engine": "yolo26_e2e",
        "init_s": round(init_s, 2),
        "fps": round(N_FRAMES / wall, 2),
        "ms_mean": round(float(ms.mean()), 1),
        "ms_p95": round(float(np.percentile(ms, 95)), 1),
        "eff_cores": round((ru.ru_utime + ru.ru_stime) / wall, 2),
        "rss_init_mb": rss_init,
        "rss_mb": round(PROC.memory_info().rss / 1048576.0, 1),
        "det_raw_total": det_raw,
        "det_nms_total": det_raw,  # e2e: no NMS needed
        "conf_mean": round(float(allconf.mean()), 3),
        "conf_max": round(float(allconf.max()), 3),
        "class_hist": dict(sorted(hist.items(), key=lambda kv: -kv[1])),
    }
    print("RESULT " + json.dumps(res_dict), flush=True)


if __name__ == "__main__":
    model, labelmap, res, threads, tag = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    run(model, labelmap, res, threads, tag)