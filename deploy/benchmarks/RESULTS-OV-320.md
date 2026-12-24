# OpenVINO 320 benchmark results (fair threads, jail frigate)

Method: 60 frames 640x640 -> INTER_AREA 320, NCHW float.
Threads: OV 2026.1 renamed the key -> core.set_property("CPU", ("INFERENCE_NUM_THREADS", N))
("THREAD_NUMBER" no longer exists; env vars ignored). Verified eff_cores 1.0 / ~3.0.
NOTE: live frigate process runs on same machine -> occasional noise (see anomalies).

## YOLOv9 v2.2 (dbro, static 320 ONNX fed to OV)
| model | threads | fps | ms_mean | ms_p95 | eff_cores | peak RSS MB |
|-------|---------|------|---------|--------|-----------|-------------|
| dbro-t | 1 | 6.30 | 158.7 | 222.2 | 1.00 | 702 |
| dbro-t | 4 | 6.46 | 154.9 | 181.0 | 3.20 | 703 |
| dbro-s | 1 | 2.68 | 373.5 | 443.4 | 1.00 | 736 |
| dbro-s | 4 | 2.96 | 337.7 | 399.7 | 2.96 | 738 |
| dbro-m | 1 | 0.42 | 2356.3 | 4811.5 | 0.66 | 900 |
| dbro-m | 4 | 1.10 | 911.3 | 980.2 | 2.79 | 901 |
| dbro-c | 1 | 0.76 | 1307.7 | 1641.9 | 1.00 | 961 |
| dbro-c | 4 | 1.05 | 951.9 | 997.4 | 2.96 | 962 |

## YOLOv9 v11 (illuni dynamic -> static-320 workaround, see below)
| model | threads | fps | ms_mean | ms_p95 | eff_cores | peak RSS MB |
|-------|---------|------|---------|--------|-----------|-------------|
| v11-t | 1 | 5.80 | 172.4 | 173.8 | 0.98 | 729 |
| v11-t | 4 | 2.06 | 484.4 | 1611.9 | 2.84 | 728 |
| v11-s | 1 | 2.39 | 418.4 | 497.6 | 0.99 | 771 |
| v11-s | 4 | 2.58 | 387.9 | 456.3 | 3.21 | 773 |
| v11-m | 1 | 1.04 | 965.5 | 1000.4 | 1.00 | 897 |
| v11-m | 4 | 1.34 | 745.6 | 819.1 | 3.03 | 898 |
| v11-c | 1 | 0.78 | 1280.4 | 1372.2 | 1.00 | 964 |
| v11-c | 4 | 1.06 | 944.6 | 1024.3 | 2.98 | 965 |

## Findings
- OV 2026.1 (FreeBSD port): thread key = INFERENCE_NUM_THREADS (RW). THREAD_NUMBER/
  THREAD_NUM/INFERENCE_THREADS_NUMBER do not exist; env OV_CPU_THREAD_NUM ignored.
- illuni v11 DYNAMIC onnx FAILS OV compile: "Unexpected operation type in the Convolution
  shape inference factory" (same models fine in ORT). Workaround: pin dims to static
  [1,3,320,320] via onnx pkg -> yolov9{t,s,m,c}-v11-320-static.onnx -> OV compiles OK.
- OV thread scaling poor: 1.0-1.4x @4 threads (t: none). ORT scales 2.0-2.7x.
- ORT beats OV 2-5x on every size (e.g. dbro-t@4: 29.2 vs 6.5 fps).
- Anomalies (noise from live frigate on same host): dbro-m@1 eff_cores 0.66; v11-t@4
  p95 1612ms (3x slower than @1). Rerun if precise m/c OV numbers needed.
