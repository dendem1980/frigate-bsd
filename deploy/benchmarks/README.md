# CPU Benchmarks: YOLOv9 onnx vs tflite (FreeBSD)

Bench harness for video-detector backends on CPU, used to pick the production
backend for frigate on FreeBSD (jail 192.168.0.9).

## Test platform

- **CPU: Intel Xeon E5-2680 v4 @ 2.40 GHz** (Broadwell-EP, 14 cores / 28 threads,
  base 2.4 GHz, turbo up to 3.3 GHz; AVX2, **no AVX-512**), running at
  2401 MHz (`dev.cpu.0.freq`).
- Jail cpuset 14-26 (14 logical CPUs available to the bench).
- RAM: host ZFS, no limits on the jail.
- Comparison host for earlier runs (jail 109): Intel Xeon E5-2620 v2 @ 2.1 GHz
  (Ivy Bridge-EP) — roughly 2x slower per core than the E5-2680 v4.

## Methodology

- 60 frames (RGB, 640x640) captured from a real RTSP camera stream, stored as
  raw `test_frames_640.raw` (uint8, 60*640*640*3 bytes).
- Model input resized with `cv2.resize(..., INTER_AREA)` to the model resolution.
- **Honest threading**: onnxruntime ignores `OMP_NUM_THREADS` on FreeBSD —
  threads must be forced via `SessionOptions.intra_op_num_threads=N,
  inter_op_num_threads=1`. TFLite: `Interpreter(num_threads=N)`.
  Sanity check: reported `eff_cores` (RUSAGE cpu / wall) must be ~= thread count.
- Metrics per run: `fps`, `ms_mean`, `ms_p95`, `eff_cores`, peak RSS, and
  detection totals (`conf=0.4`, NMS `iou=0.45`) as a decode/sanity check —
  a backend that reports 0 detections is misconfigured, not "fast".

## Input normalization caveat (important)

dbro v22 ONNX exports (and the illuni `-ov` exports) expect **raw 0..255 float
input** — the /255 scaling is baked into the graph. Feeding 0..1 yields zero
detections. Verified empirically on frame data. The tflite models converted
from them keep the same contract (input NHWC, raw 0..255).

## Usage

```sh
# env (defaults shown):
#   BENCH_FRAMES  path to test_frames_640.raw
#   BENCH_MODELS  directory with models + label files
#   BENCH_PY      python with onnxruntime / ai_edge_litert + numpy + cv2

sh run_matrix.sh        # ONNX (onnxruntime CPU)
sh run_matrix_tfl.sh    # TFLite (ai_edge_litert, XNNPACK)
```

Single run:

```sh
$BENCH_PY bench_onnx.py models/yolov9t-v22-best_320.onnx models/dbro-labels18.txt 320 4 tag_t4
$BENCH_PY bench_tfl.py  models/yolov9t-v22-best_320_float32.tflite models/dbro-labels18.txt 4 tag_t4
```

## Cross-CPU comparison (dbro yolov9t v22-320, 60 frames, honest threads)

| backend | threads | E5-2680 v4 @ 2.4 (`.9`) | E5-2620 v2 @ 2.1 (`.15`) | speedup |
|---|---|---|---|---|
| ONNX fp32 | 1 | 27.6 fps | 13.7 fps | 2.0x |
| ONNX fp32 | 4 | 47.5 fps | 29.2 fps | 1.6x |

The 2x per-core gap far exceeds the 1.14x clock ratio: the E5-2680 v4
(Broadwell) has AVX2 (the E5-2620 v2 / Ivy Bridge does not), so MLAS/XNNPACK
use 256-bit GEMM kernels there. fp16/tflite were not run on the Ivy Bridge
host (no AVX2 -> most fp16/int8 kernel paths inactive).

## Results (dbro yolov9t-v22-best 320, 60 frames, CPU jail)

| backend | threads | fps | ms_mean | ms_p95 | eff_cores | RSS MB | det raw/NMS |
|---|---|---|---|---|---|---|---|
| onnxruntime 1.32 | 1 | 27.6 | 32.2 | 32.7 | 1.22 | 292 | 22370/4900 |
| onnxruntime 1.32 | 4 | 47.5 | 16.2 | 19.1 | 4.43 | 294 | 22370/4900 |
| **tflite fp32 (XNNPACK)** | 1 | 27.3 | 32.1 | 32.1 | 1.16 | 215 | 22370/4900 |
| **tflite fp32 (XNNPACK)** | 4 | **65.5** | **10.7** | **11.1** | 3.33 | 215 | 22370/4900 |
| tflite fp16 | 4 | 62.9 | 10.9 | 12.1 | 3.22 | 213 | 22404/4912 |
| tflite w8 (dynamic range) | 4 | 66.8 | 14.3 | 14.6 | 3.19 | 204 | 0 (quality broken) |
| tflite i8 (full int8) | 4 | 57.5 | 16.4 | 16.9 | 2.86 | 203 | 0 (quality broken) |
| ORT fp16 (fp16 weights, fp32 IO) | 4 | 63.6 | 11.2 | 11.5 | 4.64 | 296 | 22394/4961 |
| ORT int8 dynamic (QInt8 weights) | 4 | 7.7 | 126.5 | 151.9 | 4.08 | 290 | 13571/3723 (−39% quality) |

fp16 ONNX is produced with `onnxconverter_common.float16.convert_float_to_float16(keep_io_types=True)`
(model 5.8→2.9 MB). ORT 1.32 CPU EP executes fp16 ops via MLAS kernels: +34% over
fp32 ONNX at 4 threads, on par with tflite fp32, valid detections with a small
numerical drift (~0.1% boxes). RSS unchanged (workspace stays fp32).

ORT int8 dynamic quantization (`onnxruntime.quantization.quantize_dynamic`,
QInt8, no calibration) is an anti-pattern on this platform: 6x SLOWER than fp32
(no efficient int8 Conv kernels for this graph topology) plus detection
degradation. int16/int32 quantization does not exist in ORT or TFLiteConverter.

Conclusions:

1. **tflite fp32 via XNNPACK wins on x86 CPU**: +38% fps over onnxruntime at
   4 threads, lower RSS. At 1 thread they are on par.
2. **ORT fp16 is the cheapest prod upgrade**: same runtime, +34% fps, model
   half the size.
3. **int8/w8 is pointless on x86 CPU**: PTQ destroyed detection quality
   (0 detections even with in-domain calibration frames) and gave no speedup
   (weights are dequantized on the fly); ORT int8 dynamic is 6x slower.
   int8 tflite only makes sense for EdgeTPU/ARM delegates.
4. fp32 tflite reproduces the ONNX detections exactly (22370/4900), i.e. the
   conversion is numerically faithful.

## ONNX -> TFLite conversion recipe (onnx2tf, TensorFlow jail)

Done in a Linux TF jail (TensorFlow 2.21); the resulting .tflite runs fine on
FreeBSD via ai_edge_litert.

1. Dependencies inside the jail:
   - `pkg install py312-onnx` (FreeBSD pkg repo has onnx; **do not** pip-install
     onnx — it tries to build from source and takes forever).
   - `pip install onnx2tf tf_keras onnx_graphsurgeon sng4onnx`.
2. onnx2tf downloads a demo file
   `calibration_image_sample_data_20x128x128x3_float32.npy` from GitHub and
   crashes on numpy 2.x. Workarounds:
   - put your own `calibration_image_sample_data_20x128x128x3_float32.npy`
     (shape `(20,128,128,3)`, float32) into the CWD of the onnx2tf run;
   - patch `np.load(f)` -> `np.load(f, allow_pickle=True)` in
     `onnx2tf/utils/common_functions.py`.
3. Convert: `python3 -m onnx2tf -i model.onnx -o ./out`
   -> saved_model + fp32/fp16 tflite.
   **Input is NHWC `[1,H,W,3]`** (onnx2tf transposes NCHW), raw 0..255.
4. PTQ int8 (optional, see quality warning above):
   `python3 ptq_int8.py <saved_model_dir> <calib.npy> <out_w8.tflite> <out_i8.tflite>`
   - calibration npy: frames in the **NHWC** layout the tflite expects
     (feeding NCHW makes the converter fail with
     `input_channel % filter_input_channel != 0`);
   - variant A: `optimizations=[DEFAULT]` (float IO);
   - variant B: `TFLITE_BUILTINS_INT8`, uint8 input / float32 output.

## Files

- `bench_onnx.py` — onnxruntime bench (argv: model labelmap res threads tag)
- `bench_tfl.py` — ai_edge_litert bench (argv: model labelmap threads tag)
- `run_matrix.sh` / `run_matrix_tfl.sh` — matrix runners
- `ptq_int8.py` — post-training quantization from onnx2tf saved_model
- `mk_calib.py` — build calibration npy from a raw frame file