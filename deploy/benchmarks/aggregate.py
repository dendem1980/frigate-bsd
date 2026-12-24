#!/usr/local/bin/python3
"""Aggregate matrix bench results: jsonl -> markdown tables.
Usage: aggregate.py matrix9_results.jsonl [matrix15_results.jsonl]"""
import json, sys
from collections import defaultdict

HOST = {"matrix9": ".9 (Xeon E5-2680v4 2.4GHz, AVX2)", "matrix15": ".15 (Xeon E5-2620v2 2.1GHz, no AVX2)"}

def load(path):
    rows = []
    for line in open(path):
        line = line.strip()
        if not line.startswith("RESULT "):
            continue
        rows.append(json.loads(line[7:]))
    return rows

def fmt_table(rows, host):
    # key: (config, threads) -> list of rows
    agg = defaultdict(list)
    for r in rows:
        cfg = r["tag"].rsplit("_t", 1)[0]
        agg[(cfg, r["threads"])].append(r)
    out = [f"### {host}", "",
           "| Конфигурация | Потoki | fps (ср/мин/макс) | ms_mean | det raw/кадр | det nms/кадр | conf ср | conf макс | RSS init МБ | RSS peak МБ |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    order = ["dbro_onnx_fp32", "dbro_onnx_fp16", "dbro_tfl_fp32", "dbro_tfl_fp16", "mobiledet"]
    for cfg in order:
        for t in (1, 4, 6):
            rs = agg.get((cfg, t))
            if not rs:
                continue
            n = len(rs)
            fps = [r["fps"] for r in rs]
            nfr = {"ultralytics_ci_demo": 62}
            raw_pf = sum(r["det_raw_total"] / nfr.get(r["video"], 90) for r in rs) / n
            nms_pf = sum(r["det_nms_total"] / nfr.get(r["video"], 90) for r in rs) / n
            cm = sum(r["conf_mean"] for r in rs) / n
            cx = max(r["conf_max"] for r in rs)
            ri = sum(r["rss_init_mb"] for r in rs) / n
            rp = max(r["rss_mb"] for r in rs)
            out.append(f"| {cfg} | {t} | {sum(fps)/n:.1f} / {min(fps):.1f} / {max(fps):.1f} | "
                       f"{sum(r['ms_mean'] for r in rs)/n:.1f} | {raw_pf:.0f} | {nms_pf:.1f} | "
                       f"{cm:.3f} | {cx:.3f} | {ri:.0f} | {rp:.0f} |")
    out.append("")
    # per-video fps for each config at t4 (reference thread count)
    out += ["#### fps по видео (4 потока)", "",
            "| Видео | " + " | ".join(order) + " |", "|---|" + "---|" * len(order)]
    videos = []
    for r in rows:
        if r["video"] not in videos:
            videos.append(r["video"])
    for v in videos:
        cells = []
        for cfg in order:
            m = [r for r in rows if r["video"] == v and r["threads"] == 4 and r["tag"].rsplit("_t", 1)[0] == cfg]
            cells.append(f"{m[0]['fps']:.1f}" if m else "—")
        out.append(f"| {v} | " + " | ".join(cells) + " |")
    out.append("")
    # accuracy per video (dbro onnx fp32 t4 as reference engine)
    out += ["#### Точность по видео (dbro onnx fp32, 4 потока)", "",
            "| Видео | det raw/кадр | det nms/кадр | conf ср | conf макс | топ-классы |",
            "|---|---|---|---|---|---|"]
    for r in rows:
        if r["tag"] == "dbro_onnx_fp32_t4":
            nf = 62 if r["video"] == "ultralytics_ci_demo" else 90
            top = ", ".join(f"{k}×{v2}" for k, v2 in list(r["class_hist"].items())[:3])
            out.append(f"| {r['video']} | {r['det_raw_total']/nf:.0f} | {r['det_nms_total']/nf:.1f} | "
                       f"{r['conf_mean']:.3f} | {r['conf_max']:.3f} | {top} |")
    out.append("")
    return "\n".join(out)

for path in sys.argv[1:]:
    host = HOST.get(path.split("/")[-1].replace("_results.jsonl", ""), path)
    print(fmt_table(load(path), host))