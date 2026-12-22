# OpenVINO on FreeBSD — yolov9t object detector recipe

Target: OpenVINO 2026.1.2 on FreeBSD (Ivy Bridge, AVX-only), frigate 0.18.3.
Everything below was fixed **without downgrades**; each root cause was
reproduced and verified.

## Model provenance

* Source: `illuni/YOLOv9.onnx_v11` — `yolov9t.onnx`
  SHA256 `b801acad974ea469dee8debc2fa8df634d6c1ad9445d44a110e08f6cd15d92e9`
* 80 COCO classes, matches frigate's default labelmap.
* `Kalray/yolov9t` was **rejected**: its export has 140 classes, which does
  not match the 80-class labelmap frigate uses for post-processing.

## Root cause 1 — dynamic-dim Conv throws in the CPU plugin

Same as the YAMNet issue (see `README-openvino-yamnet.md`): the OV CPU
plugin's Conv shape-inference factory throws for any Conv with a dynamic
input dimension. Ultralytics-exported yolov9 ONNX has dynamic
batch/height/width on the `images` input → compilation/inference fails
(`convolution.cpp:121`).

**Fix:** pin `images` to `[1, 3, 640, 640]`, run shape inference, drop
symbolic dims from the output.

```sh
python3 deploy/scripts/yolov9_ov_fix.py \
    /usr/local/share/frigate/models/yolov9t.onnx \
    /usr/local/share/frigate/models/yolov9t-640-ov.onnx 640
```

Config then uses `model.path: /usr/local/share/frigate/models/yolov9t-640-ov.onnx`
with `model_type: yolo-generic`, `width/height: 640`.

## Root cause 2 — `ov.Tensor(type, shape)` is broken on FreeBSD

On OpenVINO 2026.1.2 / FreeBSD, the two-argument constructor

```python
ov.Tensor(input_element_type, input_shape)   # RuntimeError:
    # Could not activate conditional_keep_alive!
```

raises, while `ov.Tensor(np.ndarray)` works and **copies** the array data
into the tensor. frigate's `OpenVINOModelRunner` used the broken form in
two places (pre-allocated input in `__init__`, and the multi-input branch
of `infer`). In `__init__` the failure was silently swallowed
(`input_tensor = None`), and the runner then crashed in the multi-input
branch on the first frame. A detector-process crash trips frigate's
watchdog (*"Detection appears to have stopped. Exiting Frigate..."*),
which kills the whole frigate process.

**Fix (applied to `frigate/detectors/detection_runners.py`):**

* `__init__` pre-allocation: `ov.Tensor(np.zeros(input_shape, dtype=...))`
* multi-input branch: `input_tensor = ov.Tensor(input_data)` directly
  (the constructor copies, so the old `np.copyto(tensor.data, ...)` is
  unnecessary)

Standalone verification: maxdiff 0.0 vs. direct `infer(dict)` results,
repeatable across runs.

## Config gotcha — `detect.enabled` defaults to false

In frigate 0.18.3 `DetectConfig.enabled` defaults to `False`. If the
camera's `detect:` section does not set `enabled: true`, detection is
silently off for that camera: no regions are computed, the detector is
never called, and no object events are ever produced. The deploy config
sets it explicitly.

## Verification (measured)

* Pinned model vs. original under onnxruntime: outputs maxdiff 0.00116
  (float32 reshape noise, no semantic change).
* OV-compiled pinned model on COCO subset images
  (`docker/rockchip/COCO/subset/*.jpg`): raw max class scores 0.82–0.98,
  `post_process_yolo` returns 2–12 detections per image with correct
  classes (person, car, dog, ...).
* Live pipeline: go2rtc 704×576 H264 → capture ffmpeg `fps=5,scale=704:576`
  → SHM frames → `create_tensor_input` resize to 640×640 → NCHW float32
  in [0,1] (`input_dtype: float`) → OV `detect_raw` shape `(1,3,640,640)`.