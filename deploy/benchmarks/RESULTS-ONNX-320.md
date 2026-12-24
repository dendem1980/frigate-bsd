# ONNX 320 benchmark results (jail frigate, FreeBSD 15.1, E5-2620 v2)

Method: 60 frames 640x640 (camera "doroga"), resize INTER_AREA to 320, NCHW float.
Threading: ORT SessionOptions.intra_op_num_threads patch (plugin passes its own
sess_options, so env OMP_NUM_THREADS is ignored). eff_cores verified: 1.00 / 4.00.
detections_total = 1200 on every run (same frames, same NMS behaviour).

## YOLOv9 v2.2 (dbro, surveillance-trained, 18 classes)
| model | threads | fps | ms_mean | ms_p95 | eff_cores | peak RSS MB |
|-------|---------|------|---------|--------|-----------|-------------|
| dbro-t | 1 | 13.68 | 73.1 | 75.0 | 1.00 | 578 |
| dbro-t | 4 | 29.17 | 34.3 | 44.1 | 3.99 | 578 |
| dbro-s | 1 | 4.54 | 220.1 | 223.0 | 1.00 | 595 |
| dbro-s | 4 | 10.42 | 96.0 | 125.8 | 4.00 | 596 |
| dbro-m | 1 | 1.24 | 808.1 | 819.3 | 1.00 | 776 |
| dbro-m | 4 | 3.39 | 295.3 | 436.1 | 3.99 | 777 |
| dbro-c | 1 | 1.11 | 897.5 | 902.9 | 1.00 | 798 |
| dbro-c | 4 | 2.95 | 339.1 | 508.9 | 4.00 | 795 |

## YOLOv9 v11 dynamic (illuni, COCO-80) @ 320
| model | threads | fps | ms_mean | ms_p95 | eff_cores | peak RSS MB |
|-------|---------|------|---------|--------|-----------|-------------|
| v11-t | 1 | 11.02 | 90.7 | 93.0 | 1.00 | 578 |
| v11-t | 4 | 25.53 | 39.2 | 54.6 | 3.99 | 578 |
| v11-s | 1 | 3.94 | 253.8 | 257.0 | 1.00 | 615 |
| v11-s | 4 | 9.54 | 104.8 | 143.8 | 4.00 | 612 |
| v11-m | 1 | 1.41 | 708.8 | 750.2 | 1.00 | 744 |
| v11-m | 4 | 3.73 | 268.4 | 388.7 | 4.00 | 750 |
| v11-c | 1 | 1.10 | 905.9 | 921.9 | 1.00 | 797 |
| v11-c | 4 | 3.22 | 310.8 | 510.9 | 3.99 | 798 |

## Notes
- init_s ~4.2-5.6 s (ORT session create, includes model load).
- Scaling 1->4 threads: 2.0-2.7x (t best, c worst — memory-bandwidth bound).
- dbro 320 is ~2.4x faster than 640-static ONNX at equal threads (640: t@4 7.4 fps).
- Earlier "unfair" run (env-only threads, eff_cores ~6) inflated fps ~2.3x;
  corrected harness forces intra_op_num_threads.
