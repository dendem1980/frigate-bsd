# cpu_tfl benchmark results (ssdlite_mobiledet 320, jail frigate)

Method: 60 frames 640x640 -> INTER_AREA 320, NHWC uint8, CpuTfl(num_threads=N).
TFLite honours num_threads natively (eff_cores verified 1.00 / 3.66).
detect_raw: 4-output postprocess model, threshold 0.4, max 20 det/frame.

| threads | fps | ms_mean | ms_p95 | eff_cores | peak RSS MB | det_total |
|---------|------|---------|--------|-----------|-------------|-----------|
| 1 | 6.07 | 164.8 | 166.9 | 1.00 | 340 | 1200 |
| 4 | 20.88 | 47.9 | 56.9 | 3.66 | 340 | 1200 |

- Lightest backend by memory (340 MB vs 578-798 MB for YOLOv9 320).
- Scaling 1->4: 3.4x (best of all backends so far).
- model_type must be "ssd" (ssd-mobilenet not in ModelTypeEnum); detect_raw is
  type-agnostic (reads 4 outputs directly).
