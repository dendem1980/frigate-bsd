# CPU Benchmarks: YOLOv9 onnx vs tflite (FreeBSD)

Bench harness for video-detector backends on CPU, used to pick the production
backend for frigate on FreeBSD (jail 192.168.0.9).

## Frigate 0.18 model description format

Since 0.17/0.18 the detector model is described in `config.yml` with explicit
input contract fields (see `frigate/detectors/detector_config.py`):

```yaml
model:
  path: /path/to/model.onnx          # model file (or plus://<id> for Frigate+)
  model_type: yolo-generic           # ssd | yolox | yolonas | yolo-generic | rfdetr | dfine
  width: 320                         # model input width (default 320)
  height: 320                        # model input height
  input_tensor: nchw                 # nchw | nhwc | hwnc | hwcn (default nhwc)
  input_pixel_format: rgb            # rgb | bgr | yuv (default rgb)
  input_dtype: float_denorm          # int (uint8) | float (0..1) | float_denorm (raw 0..255)
  labelmap_path: /path/labels.txt    # "N name" lines; optional `labelmap:` dict merges overrides
```

`_transform_input()` in `frigate/object_detection/base.py` applies it:
`float` -> `astype(float32) / 255`; `float_denorm` -> `astype(float32)` only;
`int` -> passed through as uint8.

Consequences for the dbro v22 exports used in these benches:

- dbro ONNX (`yolov9t-v22-best_320.onnx`): `input_tensor: nchw`,
  `input_dtype: float` (0..1, frigate divides by 255),
  `input_pixel_format: rgb`, `model_type: yolo-generic`, 18-class labelmap.
  Raw 0..255 input saturates the graph (see normalization section below).
- dbro TFLite (onnx2tf output): NHWC `[1,320,320,3]` float32, same
  `float` (0..1) contract.
- mobiledet (`ssdlite_mobiledet_coco_qat_postprocess.tflite`):
  `model_type: ssd`, NHWC uint8 input quantized `(scale=1/128, zp=128)`
  (i.e. RGB normalized to -1..1), 4 postprocessed SSD outputs, COCO-80 map.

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

## Input normalization (important, corrected)

The correct normalization for the dbro v22 / illuni YOLOv9 exports is
**/255 -> [0,1] float input** (frigate `input_dtype: float`; `_transform_input`
divides by 255). There is NO /255 divide node baked into the ONNX graph (0
Div/Mul nodes; input goes straight into Conv).

An earlier note in this file claimed the opposite (raw 0..255 expected). That
was wrong: raw 0..255 input SATURATES the graph (thousands of anchors with
score=1.000, person-dominant garbage on any footage, including birds/geese).
The "0..255 gives detections, 0..1 gives zero" impression came from testing
on an empty night-road clip with no objects at all.

Gold-standard verification (bus.jpg, Ultralytics demo, bus + people):
illuni-640 /255 -> bus @0.947 + person @0.883; dbro-t-v22-320 /255 ->
bus @0.917 + person @0.756, boxes correct. The tflite models converted from
them keep the same contract (input NHWC, float 0..1).

Corollary: speed/RSS/eff_cores measurements are input-independent and stay
valid regardless of normalization; detection totals and quality conclusions
are only valid with /255 input.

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

## Multi-video detection-quality + performance campaign (Dec 2026)

Methodology (upgrade of the single-clip bench above):

- 9 calibration videos (62..498 source frames each), decoded with system
  ffmpeg (the frigate venv OpenCV build has no h264 decoder):
  `ultralytics_ci_demo` (640x360, 62f), `kitti-inference-vid` (1226x370, 498f),
  `dashboard_sample`, `ground-vehicles-airport`, `parking-management`,
  `People-counting`, `birds-track` (1280x720), plus animals
  `goose_swimming` (4K vp9) and `chicken_hypnosis` (1080p vp9) from Wikimedia.
  Mixkit direct downloads are dead (HTTP 200 with 16 KB stubs); the
  ultralytics GitHub releases asset set and Wikimedia Commons are the working
  sources.
- Per video: up to 90 evenly spaced frames (within the 60..120 requirement),
  letterboxed to 320x320 (pad value 114), stored as raw uint8 RGB
  (`frames320/<name>.raw`, 27.6 MB per video).
- 5 configs x threads {1,4,6} x 9 videos on each host; frigate + go2rtc
  stopped on `.9` for the duration.
- Bench v2 scripts (`bench_onnx2.py`, `bench_tfl2.py`): env `BENCH_FRAMES` /
  `BENCH_NFRAMES`, `rss_init_mb` (RSS right after model load) and `rss_mb`
  (peak), accuracy stats (`conf_mean`, `conf_max`, full class histogram over
  all frames), mobiledet 4-output SSD decode (boxes/classes/scores/num,
  threshold 0.4, NMS IoU 0.45).

Results on `.9` (mean over the 7 main videos, corrected normalization /255;
see the normalization section: the first wave of this campaign ran with raw
0..255 input which saturates the model and inflates both the detection
totals and the post-processing time; those numbers were superseded by the
rerun below):

| config | threads | fps mean | ms_mean | RSS init MB | RSS peak MB | det raw/frame | conf_mean |
|---|---|---|---|---|---|---|---|
| dbro onnx fp32 | 1 | 30.3 | 32.6 | 99 | 351 | 13 | 0.457 |
| dbro onnx fp32 | 4 | 79.1 | 12.3 | 100 | 352 | 13 | 0.457 |
| dbro onnx fp32 | 6 | 91.5 | 10.6 | 100 | 352 | 13 | 0.457 |
| dbro onnx fp16 | 1 | 30.8 | 32.2 | 101 | 355 | 13 | 0.457 |
| dbro onnx fp16 | 4 | 87.1 | 11.1 | 103 | 356 | 13 | 0.457 |
| dbro onnx fp16 | 6 | 103.3 | 9.3 | 103 | 355 | 13 | 0.457 |
| dbro tflite fp32 | 1 | 30.1 | 33.1 | 85 | 328 | 13 | 0.457 |
| dbro tflite fp32 | 4 | **90.4** | 10.7 | 86 | 328 | 13 | 0.457 |
| dbro tflite fp32 | 6 | **104.1** | 9.2 | 86 | 328 | 13 | 0.457 |
| dbro tflite fp16 | 1 | 30.4 | 32.5 | 84 | 327 | 13 | 0.457 |
| dbro tflite fp16 | 4 | 90.1 | 10.7 | 84 | 327 | 13 | 0.457 |
| dbro tflite fp16 | 6 | **104.9** | 9.2 | 84 | 327 | 13 | 0.457 |
| mobiledet (QAT int8) | 1 | 13.5 | 73.8 | 78 | 424 | 6 (cap 10/frame) | 0.574 |
| mobiledet (QAT int8) | 4 | 45.6 | 21.6 | 78 | 424 | 6 (cap 10/frame) | 0.574 |
| mobiledet (QAT int8) | 6 | 61.0 | 16.1 | 78 | 424 | 6 (cap 10/frame) | 0.574 |

Per-video accuracy (dbro onnx fp32, 4 threads, conf 0.4):

| video | det raw/frame | det NMS/frame | conf mean/max | top classes |
|---|---|---|---|---|
| kitti-inference-vid | 14 | 2.5 | 0.612 / 0.911 | car x1193, bus x12, truck x8 |
| dashboard_sample | 62 | 10.4 | 0.596 / 0.910 | car x5617 |
| ultralytics_ci_demo | 7 | 3.1 | 0.461 / 0.638 | person x378, bird x79 |
| ground-vehicles-airport | 6 | 1.0 | 0.576 / 0.792 | person x431, truck x122 |
| People-counting | 1 | 0.2 | 0.526 / 0.727 | person x112 |
| parking-management | 0 | 0.2 | - | (near-empty) |
| birds-track | 0 | 0.0 | - | model misses small distant birds |
| goose_swimming (4K) | 0 | 0.0 | - | idem |
| chicken_hypnosis | 11 | 1.2 | 0.619 / 0.881 | person x987 (spurious) |

Findings:

1. **Accuracy is identical across all dbro configs** (onnx fp32/fp16, tflite
   fp32/fp16 produce the exact same detection totals and histograms): the
   fp16 conversion and the onnx->tflite conversion lose nothing.
2. **tflite fp32 (XNNPACK) is the speed winner**: 90.4 fps at 4 threads,
   104.1 at 6 (+14% / +14% over ORT fp32), with low RSS init (86 MB).
3. **ORT fp16 is a real upgrade now**: +10% at 4 threads, +13% at 6 (103.3
   vs 91.5 fps at 6). The first-wave "+2%" figure was an artifact of the
   saturated-input post-processing overhead masking the kernel gains.
4. **mobiledet is the slowest** (45.6 fps at 4 threads) and caps at 10
   detections/frame, but has the lowest model RSS init (78 MB).
5. dbro v22 quality: with correct normalization the detections are plausible
   on traffic footage (car/person/bus classes, conf up to 0.91), but the
   model misses small distant objects (birds/geese: 0 detections) and shows
   one spurious person cluster on the chicken clip. Out-of-domain for
   general footage; fine for relative runtime comparison.

Results on `.15` (jail 109, Xeon E5-2620 v2 @ 2.1 GHz, Ivy Bridge, no AVX2;
mean over the 7 main videos, corrected normalization):

| config | threads | fps mean | ms_mean | RSS init MB | RSS peak MB | det raw/frame | conf_mean |
|---|---|---|---|---|---|---|---|
| dbro onnx fp32 | 1 | 13.5 | 73.3 | 156 | 406 | 13 | 0.457 |
| dbro onnx fp32 | 4 | 31.6 | 31.3 | 157 | 408 | 13 | 0.457 |
| dbro onnx fp32 | 6 | 31.0 | 31.5 | 158 | 407 | 13 | 0.457 |
| dbro onnx fp16 | 4 | 30.9 | 31.9 | 160 | 414 | 13 | 0.457 |
| dbro onnx fp16 | 6 | 29.7 | 32.9 | 160 | 415 | 13 | 0.457 |
| dbro tflite fp32 | 1 | 12.8 | 77.3 | 141 | 385 | 13 | 0.457 |
| dbro tflite fp32 | 4 | **41.1** | 23.6 | 141 | 385 | 13 | 0.457 |
| dbro tflite fp32 | 6 | **48.6** | 19.9 | 141 | 385 | 13 | 0.457 |
| dbro tflite fp16 | 4 | 41.2 | 23.5 | 144 | 388 | 13 | 0.457 |
| dbro tflite fp16 | 6 | 48.0 | 20.1 | 144 | 388 | 13 | 0.457 |
| mobiledet (QAT int8) | 1 | 6.0 | 165.8 | 133 | 480 | 6 (cap 10/frame) | 0.574 |
| mobiledet (QAT int8) | 4 | 20.8 | 47.3 | 133 | 480 | 6 (cap 10/frame) | 0.574 |
| mobiledet (QAT int8) | 6 | 26.1 | 37.7 | 133 | 480 | 6 (cap 10/frame) | 0.574 |

`.15` findings:

1. Detection totals and histograms are identical to `.9` (13 raw/frame,
   conf 0.457/0.911): full cross-host reproducibility.
2. tflite fp32/fp16 win big: 41.1 fps at 4 threads (+30% over ORT fp32),
   48.6 at 6 (+57%), a larger relative gap than on `.9`.
3. ORT fp16 is on par or slightly SLOWER than fp32 here (29.7 vs 31.0 at 6
   threads): without AVX2 the MLAS fp16 kernels give no benefit. The fp16
   upgrade only makes sense on AVX2+ hosts.
4. Cross-CPU gap at 4 threads: `.9` is 2.2-2.5x faster (tflite 90.4 vs
   41.1, onnx 79.1 vs 31.6), far above the 1.14x clock ratio, due to AVX2
   256-bit GEMM kernels on Broadwell.

## New models (separate matrix, `.9` only)

Added per request, as separate matrices (old configs not rerun).

### dbro small: yolov9s-v22-320 (ONNX, 320x320, 18 classes)

| config | threads | fps mean | ms_mean | RSS init MB | RSS peak MB | det raw/frame | conf mean/max |
|---|---|---|---|---|---|---|---|
| small onnx fp32 | 1 | 10.5 | 94.8 | 133 | 381 | 32 | 0.483 / 0.937 |
| small onnx fp32 | 4 | 22.8 | 43.6 | 134 | 381 | 32 | 0.483 / 0.937 |
| small onnx fp32 | 6 | 32.2 | 31.0 | 135 | 382 | 32 | 0.483 / 0.937 |
| small onnx fp16 | 1 | 10.8 | 91.9 | 137 | 384 | 32 | 0.483 / 0.937 |
| small onnx fp16 | 4 | 24.4 | 41.0 | 137 | 388 | 32 | 0.483 / 0.937 |
| small onnx fp16 | 6 | 34.9 | 28.7 | 138 | 391 | 32 | 0.483 / 0.937 |

3.5x slower than the tiny variant at equal resolution (22.8 vs 79.1 fps at
4 threads) for a 3.6x larger model (20.7 vs 5.8 MB); fp16 gives +7-8%;
accuracy identical between fp32/fp16 (32 raw/frame after NMS 4.7).

### YOLO26 n/s (onnx-community exports, 640x640, end-to-end, COCO-80)

"YOLO23" does not exist; the current Ultralytics family (8.4.255, Dec 2026)
is YOLO26. Weights from HuggingFace `onnx-community/yolo26{n,s}-ONNX`
(`model.onnx` fp32, `model_fp16.onnx`). Contract: input `pixel_values`
[1,3,640,640] float 0..1 NCHW; outputs `logits` [1,300,80] (raw logits,
sigmoid applied in the bench) + `pred_boxes` [1,300,4] normalized cx,cy,w,h.
End-to-end: no NMS needed (`bench_yolo26.py`). Frames extracted fresh at
640x640 letterbox from the source videos (`frames640/`).

| config | threads | fps mean | ms_mean | RSS init MB | RSS peak MB | det raw/frame | conf mean/max |
|---|---|---|---|---|---|---|---|
| yolo26n fp32 | 1 | 9.4 | 105.7 | 106 | 1103 | 5 | 0.531 / 0.944 |
| yolo26n fp32 | 4 | 30.4 | 32.6 | 107 | 1100 | 5 | 0.531 / 0.944 |
| yolo26n fp32 | 6 | 37.1 | 26.9 | 107 | 1101 | 5 | 0.531 / 0.944 |
| yolo26n fp16 | 4 | 27.9 | 35.5 | 109 | 1112 | 5 | 0.531 / 0.944 |
| yolo26n fp16 | 6 | 35.0 | 28.3 | 109 | 1113 | 5 | 0.531 / 0.944 |
| yolo26s fp32 | 1 | 3.1 | 326.9 | 169 | 1154 | 5 | 0.564 / 0.964 |
| yolo26s fp32 | 4 | 11.2 | 88.8 | 169 | 1153 | 5 | 0.564 / 0.964 |
| yolo26s fp32 | 6 | 13.9 | 72.1 | 168 | 1153 | 5 | 0.564 / 0.964 |
| yolo26s fp16 | 4 | 10.5 | 94.8 | 172 | 1153 | 5 | 0.564 / 0.964 |
| yolo26s fp16 | 6 | 13.4 | 74.8 | 173 | 1155 | 5 | 0.564 / 0.964 |

Findings:

1. YOLO26n at 640x640 (30.4 fps at 4 threads) is 2.6x slower in absolute
   fps than dbro tiny at 320x320, i.e. ~1.5x slower per megapixel; the
   end-to-end head removes the NMS step entirely.
2. YOLO26s is 2.7x slower than n (11.2 vs 30.4 fps at 4 threads).
3. ORT fp16 is slightly SLOWER than fp32 on both YOLO26 sizes on this
   Broadwell host (-8% n, -6% s at 4 threads), unlike the dbro graph where
   fp16 gives +10-13%. Graph-topology dependent.
4. Peak RSS is very high (~1.1 GB for n, ~1.15 GB for s) vs ~350 MB for the
   dbro models: the 640x640 activations plus the 300-query head dominate.
   Init RSS is modest (107/170 MB).
5. Accuracy: plausible COCO detections (dashboard -> car, conf up to 0.94/0.96),
   ~5 detections/frame at conf 0.4 averaged over the 9 videos.

Campaign totals: 432 runs (main 9 videos x 5 configs x 3 threads x 2 hosts =
270; small 2 configs x 3 threads x 9 videos = 54; YOLO26 4 configs x 3
threads x 9 videos = 108).

## Files

- `bench_onnx.py` / `bench_tfl.py` — v1 benches (single clip, 640x640)
- `bench_onnx2.py` / `bench_tfl2.py` — v2 benches (env-driven frames, memory
  init/peak, accuracy stats, mobiledet SSD decode, /255 normalization)
- `bench_yolo26.py` — YOLO26 end-to-end bench (sigmoid logits + normalized
  cx,cy,w,h boxes, no NMS)
- `extract_frames320.py` / `extract_frames640.py` / `extract_animals.py` —
  calibration frame extraction (letterbox, raw uint8 RGB)
- `matrix9.sh` / `matrix15.sh` (+ `*_anim.sh`) — campaign matrix runners for
  `.9` and jail 109 on `.15`
- `matrix9_small.sh` / `matrix9_yolo26.sh` — separate-matrix runners for the
  small dbro variant and YOLO26 n/s
- `aggregate.py` — jsonl results -> markdown tables
- `run_matrix.sh` / `run_matrix_tfl.sh` — v1 matrix runners
- `ptq_int8.py` — post-training quantization from onnx2tf saved_model
- `mk_calib.py` — build calibration npy from a raw frame file