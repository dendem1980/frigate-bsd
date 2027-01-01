# frigate-face-daemon — hi-res face + plate recognition for Frigate 0.18.3 ("schema B")

Frigate core runs face recognition only on **detect-stream** frames. On a
street camera the detect stream is ~640×720, faces there are ~15 px and
face recognition never works. Frigate core has no hook to pull a hi-res
frame for an event.

This daemon adds exactly that, **without modifying Frigate**:

```
Frigate event (person @ doroga, detect stream)          [pipeline: face]
  → wait for the hi-res archive (doroga_lpr, 2560×1440) segments to flush
  → decode ~20 sampled frames (ffmpeg)
  → YuNet face detection (same model as frigate: facedet.onnx)
  → FaceNet embedding (same model + preprocessing: facenet.tflite)
  → cosine match vs enrolled faces (FACE_DIR/<name>/*.jpg)
  → POST /events/{id}/sub_label  (native UI field)

Frigate event (car @ doroga, detect stream)             [pipeline: lpr]
  → wait for the hi-res archive segments to flush
  → decode ~10 sampled frames (ffmpeg)
  → YOLOv9 plate detection (yolov9-256-license-plates.onnx, 256 letterbox)
  → crop +5% expand, 2× upscale
  → PaddleOCR recognition_v4 + greedy CTC decode (ppocr_keys_v1.txt)
  → format filter (Russian plates by default)
  → POST /events/{id}/recognized_license_plate  (native event data field)
```

Why not `type: lpr`-style dedicated camera: that scheme runs the detector
continuously at hi-res; this one only spends CPU on actual events.

## Install

```sh
# files
install -d /usr/local/frigate-face-daemon
install -m 0755 frigate_face_daemon.py /usr/local/frigate-face-daemon/
install -m 0644 frigate_faced.yaml /usr/local/etc/
install -m 0755 frigate_faced.rc /usr/local/etc/rc.d/frigate_faced

# enable
sysrc frigate_faced_enable=yes
service frigate_faced start
tail -f /var/log/frigate_faced.log
```

Requirements (all already present on the live host):
- `/usr/local/frigate-venv` (frigate venv: opencv, ai-edge-litert, onnxruntime, requests, joserfc, yaml)
- models in `/config/model_cache/facedet/` (facedet.onnx, facenet.tflite)
- models for the lpr pipeline in `/config/model_cache/yolov9_license_plate/`
  (yolov9-256-license-plates.onnx) and `/config/model_cache/paddleocr-onnx/`
  (recognition_v4.onnx, ppocr_keys_v1.txt)
- hi-res camera recording to `/media/frigate/recordings/.../<hires_camera>/`
  (here: `doroga_lpr`, 2560×1440 from camera .113 stream1)
- `/config/.jwt_secret` readable (daemon mints an admin JWT; local root trust)

## Enrollment

Put face photos per person:

```sh
mkdir -p /media/frigate/clips/faces/<name>
cp face1.jpg face2.jpg /media/frigate/clips/faces/<name>/
```

1–5 frontal photos, face ≥ 100 px. The daemon rebuilds embeddings
automatically when the directory changes. This is the same FACE_DIR
(`/media/frigate/clips/faces`) Frigate core uses.

Note: the venv opencv has no contrib `cv2.face` module, so Frigate core's
own face alignment cannot run here; this daemon does alignment with YuNet
eye landmarks (same geometry, enrollment and matching are consistent).

## Test without waiting for a real event

```sh
# process an archive range as a synthetic event (no API write):
/usr/local/frigate-venv/bin/python3 /usr/local/frigate-face-daemon/frigate_face_daemon.py \
  --config /usr/local/etc/frigate_faced.yaml \
  --test "$(date -d 'today 12:00' +%s),$(date -d 'today 12:30' +%s)" --verbose
# run the lpr pipeline instead of face:
/usr/local/frigate-venv/bin/python3 /usr/local/frigate-face-daemon/frigate_face_daemon.py \
  --test "$(date -d 'today 12:00' +%s),$(date -d 'today 12:30' +%s)" --test-pipeline lpr
```

Best face crop is saved to `/media/frigate/clips/face-daemon/<event_id>.jpg`
(best plate crop to `<event_id>_plate.jpg`).

## OpenCV requirements (production swap 2027-01-01)

Frigate core face recognition needs `cv2.face.createFacemarkLBF` (contrib
`face` module) — the stock `py312-opencv-python-headless` pkg does not ship
it. On .9 the local headless build was replaced with the **official
`graphics/opencv` pkg (4.14.0_2)**, which includes contrib face and python
3.12 bindings; its `ONNX: off` option is only the ONNX Runtime inference
backend — the `.onnx` model importer (`FaceDetectorYN`/YuNet) is compiled
unconditionally, so Frigate's face stack works. The frigate venv uses
`--system-site-packages` and has no own cv2, so the system pkg is picked up
directly. The venv also runs on the **system numpy 2.4.6** (the venv-local
pip numpy 1.26.4 is disabled by renaming it to `_disabled_numpy-1.26.4`;
reversible, no pip involved).

Daemon enrollment note: frigate's `POST /faces/{name}/register` saves a tight
face crop (~92×76); YuNet scores such crops below the lenient 0.3 threshold
at native size. `_largest_face()` now upscales images with max dimension
< 200 px by ×2 before detection (measured 0.117 → 0.375 on a real crop).

## Limits / notes

- Result lands in the event **sub_label** (native UI field) ~5–30 s after
  the event ends (archive flush latency).
- FOV differs between detect (640×720) and hi-res (2560×1440) streams, so
  the detector runs over the whole hi-res frame, not a person-box crop;
  the event box is only a trigger.
- Events already carrying a non-face sub_label are not overwritten by
  Frigate core; the daemon writes only on confident matches (≥ unknown_score).
