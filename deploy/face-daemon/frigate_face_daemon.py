#!/usr/local/frigate-venv/bin/python3
"""
Frigate face-recognition daemon ("schema B").

Watches Frigate events (e.g. person on `doroga` detected on the cheap detect
stream), then pulls hi-res frames from the camera's RECORD archive (the
`doroga_lpr` 2560x1440 segments), runs YuNet face detection + FaceNet
embedding (same models and preprocessing as Frigate core) and matches faces
against enrolled images in FACE_DIR (/media/frigate/clips/faces/<name>/*.jpg).
The result is written back to the event as a native sub_label via the
Frigate API.

Why a daemon: Frigate core only runs face recognition on detect-stream frames
(too low-res for street cameras) and has no "grab hi-res frame for an event"
hook. This daemon adds that without touching Frigate code.

Auth: mints an admin JWT from /config/.jwt_secret (same-host root trust).
Alignment: uses YuNet eye landmarks (venv opencv has no contrib cv2.face).

Enrollment: put 1-5 frontal face photos (face >= 100 px) into
/media/frigate/clips/faces/<person_name>/ — picked up automatically.
"""

import argparse
import glob
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import requests
import yaml
from scipy import stats
from joserfc import jwt as joserfc_jwt
from joserfc.jwk import OctKey

sys.path.insert(0, "/usr/local/frigate-src")

from frigate.const import FACE_DIR, MODEL_CACHE_DIR  # noqa: E402
from frigate.embeddings.onnx.face_embedding import FaceNetEmbedding  # noqa: E402

log = logging.getLogger("frigate_faced")


# --- copied verbatim from frigate/data_processing/common/face/model.py -----
# (that module cannot be imported directly: circular import via
#  frigate.embeddings -> maintainer -> real_time.face -> model)


def build_class_mean(
    embs: list[np.ndarray],
    trim: float = 0.15,
    outlier_threshold: float = 0.30,
    min_keep_frac: float = 0.7,
    max_iters: int = 3,
) -> np.ndarray:
    """Class-mean embedding with outlier protection (frigate core copy)."""
    arr = np.stack(embs, axis=0)

    if len(arr) < 5:
        return np.asarray(stats.trim_mean(arr, trim, axis=0))

    keep = np.ones(len(arr), dtype=bool)
    floor = max(5, int(np.ceil(min_keep_frac * len(arr))))

    for _ in range(max_iters):
        mean = stats.trim_mean(arr[keep], trim, axis=0)
        m_norm = mean / (np.linalg.norm(mean) + 1e-9)
        e_norms = arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-9)
        cos = e_norms @ m_norm
        new_keep = cos >= outlier_threshold

        if new_keep.sum() < floor:
            top = np.argsort(-cos)[:floor]
            new_keep = np.zeros(len(arr), dtype=bool)
            new_keep[top] = True

        if np.array_equal(new_keep, keep):
            break
        keep = new_keep

    return np.asarray(stats.trim_mean(arr[keep], trim, axis=0))


def similarity_to_confidence(
    cosine_similarity: float,
    median: float = 0.3,
    range_width: float = 0.6,
    slope_factor: float = 12,
) -> float:
    """Sigmoid mapping cosine similarity -> confidence (frigate core copy)."""
    slope = slope_factor / range_width
    bias = median
    confidence: float = 1 / (1 + np.exp(-slope * (cosine_similarity - bias)))
    return confidence


DEFAULT_CONFIG = "/usr/local/etc/frigate-face-daemon.yaml"
STATE_FILE = "/var/db/frigate-face-daemon.processed"
MAX_DETECTION_HEIGHT = 1080  # same as frigate core

DEFAULTS = {
    "frigate_url": "http://127.0.0.1:5001",
    "jwt_secret_file": "/config/.jwt_secret",
    "poll_interval": 3,
    "recordings_dir": "/media/frigate/recordings",
    "face_dir": FACE_DIR,
    "crops_dir": "/media/frigate/clips/face-daemon",
    "write_sub_label": True,
    "unknown_score": 0.8,
    # YuNet on a full hi-res frame scores lower than on frigate's 320x320
    # detect-stream crops, so the effective threshold is lowered here;
    # false positives are harmless (they only yield "unknown", never a write)
    "detection_threshold": 0.4,
    "min_face_area": 2500,         # px^2 (~50x50); tiny blurry crops make degenerate embeddings
    "segment_wait_timeout": 60,
    "ffmpeg": "/usr/local/bin/ffmpeg",
    "blur_confidence_filter": True,
    "watch": [
        {
            "camera": "doroga",
            "labels": ["person"],
            "hires_camera": "doroga_lpr",
            "frame_sample_fps": 2,
            "max_frames": 20,
        }
    ],
}


def load_config(path):
    cfg = dict(DEFAULTS)
    if os.path.isfile(path):
        with open(path) as f:
            user_cfg = yaml.safe_load(f) or {}
        for k, v in user_cfg.items():
            if k == "watch" and isinstance(v, list):
                # merge per-camera overrides onto defaults by camera name
                by_cam = {w["camera"]: w for w in cfg["watch"]}
                for w in v:
                    base = by_cam.get(w.get("camera"), {})
                    base.update(w)
                    by_cam[w.get("camera")] = base
                cfg["watch"] = list(by_cam.values())
            else:
                cfg[k] = v
    return cfg


# ---------------------------------------------------------------- auth / API


class FrigateAPI:
    def __init__(self, cfg):
        self.cfg = cfg
        self.base = cfg["frigate_url"].rstrip("/")
        self.session = requests.Session()
        self.token = None
        self.token_exp = 0

    def _mint_token(self):
        with open(self.cfg["jwt_secret_file"]) as f:
            secret = f.readline().strip()
        key = OctKey.import_key(secret.encode("utf-8"))
        now = int(time.time())
        self.token = joserfc_jwt.encode(
            {"alg": "HS256"},
            {"sub": "frigate-face-daemon", "role": "admin", "exp": now + 3600, "iat": now},
            key,
        )
        self.token_exp = now + 3600

    def _headers(self):
        # Frigate 0.18 API auth model: endpoints check remote-user/remote-role
        # headers (normally injected by the proxy after /auth JWT validation);
        # direct internal-port requests with role=admin are trusted.
        # The minted JWT is sent along for endpoints that validate it.
        if self.token is None or time.time() > self.token_exp - 60:
            self._mint_token()
        return {
            "remote-user": "frigate-face-daemon",
            "remote-role": "admin",
            "Authorization": f"Bearer {self.token}",
        }

    def get_events(self, camera, label, after=None, limit=100):
        params = {"camera": camera, "label": label, "limit": limit}
        if after:
            params["after"] = after
        r = self.session.get(
            f"{self.base}/events", params=params, headers=self._headers(), timeout=15
        )
        if r.status_code == 401:
            self._mint_token()
            r = self.session.get(
                f"{self.base}/events", params=params, headers=self._headers(), timeout=15
            )
        r.raise_for_status()
        return r.json()

    def set_sub_label(self, event_id, sub_label, score):
        r = self.session.post(
            f"{self.base}/events/{event_id}/sub_label",
            json={"subLabel": sub_label, "subLabelScore": round(float(score), 3)},
            headers=self._headers(),
            timeout=15,
        )
        return r.status_code, r.text[:200]


# ---------------------------------------------------------------- face models


class FacePipeline:
    """YuNet detect + FaceNet embed + cosine match (frigate-core equivalent)."""

    def __init__(self, cfg):
        self.cfg = cfg
        facedet_onnx = os.path.join(MODEL_CACHE_DIR, "facedet", "facedet.onnx")
        self.detector = cv2.FaceDetectorYN.create(
            facedet_onnx,
            "",
            input_size=(320, 320),
            score_threshold=0.5,
            nms_threshold=0.3,
        )
        self.embedder = FaceNetEmbedding()
        self.mean_embs = {}
        self.reload_faces()

    # -- enrollment ---------------------------------------------------------
    def reload_faces(self):
        """(Re)build class mean embeddings from FACE_DIR/<name>/*.jpg."""
        self.mean_embs = {}
        face_dir = self.cfg["face_dir"]
        if not os.path.isdir(face_dir):
            log.warning("face dir missing: %s", face_dir)
            return
        for name in sorted(os.listdir(face_dir)):
            if name == "train":
                continue
            d = os.path.join(face_dir, name)
            if not os.path.isdir(d):
                continue
            embs = []
            for img_name in sorted(os.listdir(d)):
                img = cv2.imread(os.path.join(d, img_name))
                if img is None:
                    continue
                aligned = self._align_by_landmarks(img, self._largest_face(img))
                if aligned is None:
                    log.warning("enroll: no face in %s/%s, skipped", name, img_name)
                    continue
                emb = self.embedder([aligned])[0].squeeze()
                embs.append(emb)
            if embs:
                self.mean_embs[name] = build_class_mean(embs)
                log.info("enrolled %s: %d face(s)", name, len(embs))
        log.info("face model ready: %d enrolled identity(ies)", len(self.mean_embs))

    # -- detection ----------------------------------------------------------
    def _resize_for_detection(self, frame):
        if frame.shape[0] > MAX_DETECTION_HEIGHT:
            scale = MAX_DETECTION_HEIGHT / frame.shape[0]
            new_w = int(scale * frame.shape[1])
            frame = cv2.resize(frame, (new_w, MAX_DETECTION_HEIGHT))
            return frame, scale
        return frame, 1.0

    def detect_faces(self, frame_bgr):
        """Return list of (x1, y1, x2, y2, landmarks Nx2, score) in frame coords."""
        resized, scale = self._resize_for_detection(frame_bgr)
        self.detector.setInputSize((resized.shape[1], resized.shape[0]))
        faces = self.detector.detect(resized)
        out = []
        if faces is None or faces[1] is None:
            return out
        for f in faces[1]:
            score = float(f[-1])
            if score < self.cfg["detection_threshold"]:
                continue
            x, y, w, h = (int(v / scale) for v in f[0:4])
            landmarks = (f[4:14].reshape(5, 2) / scale).astype(np.float32)
            out.append((x, y, x + int(w), y + int(h), landmarks, score))
        return out

    @staticmethod
    def _largest_face(frame_bgr):
        """YuNet-detect the largest face in an enrollment image.
        Lenient threshold (0.3): enrollment crops may come from weak detections."""
        det = cv2.FaceDetectorYN.create(
            os.path.join(MODEL_CACHE_DIR, "facedet", "facedet.onnx"),
            "",
            input_size=(320, 320),
            score_threshold=0.3,
            nms_threshold=0.3,
        )
        resized, scale = (
            (frame_bgr, 1.0)
            if frame_bgr.shape[0] <= MAX_DETECTION_HEIGHT
            else (
                cv2.resize(
                    frame_bgr,
                    (
                        int(MAX_DETECTION_HEIGHT / frame_bgr.shape[0] * frame_bgr.shape[1]),
                        MAX_DETECTION_HEIGHT,
                    ),
                ),
                MAX_DETECTION_HEIGHT / frame_bgr.shape[0],
            )
        )
        det.setInputSize((resized.shape[1], resized.shape[0]))
        faces = det.detect(resized)
        if faces is None or faces[1] is None or len(faces[1]) == 0:
            return None
        best = max(faces[1], key=lambda f: f[2] * f[3])
        return (best[4:14].reshape(5, 2) / scale).astype(np.float32)

    def _align_by_landmarks(self, frame_bgr, landmarks):
        """Replicates frigate FaceRecognizer.align_face geometry, but the two
        eye centers come from YuNet landmarks instead of cv2.face LBF
        (venv opencv has no contrib). YuNet landmark order: right eye, left
        eye, nose, mouth corners. Frigate's template puts the eye centers on
        the horizontal at y=0.35h with 0.3w spacing, so orientation is
        normalized by image x here — consistent between enroll and match."""
        if landmarks is None:
            return None
        eyes = landmarks[:2]
        # frigate: leftEyeCenter = image-right eye (LBF 42:48), rightEyeCenter = image-left
        if eyes[0][0] <= eyes[1][0]:
            right_eye, left_eye = eyes[0], eyes[1]  # image-left eye = frigate "right"
        else:
            right_eye, left_eye = eyes[1], eyes[0]
        h, w = frame_bgr.shape[:2]
        dY = float(right_eye[1] - left_eye[1])
        dX = float(right_eye[0] - left_eye[0])
        dist = float(np.sqrt(dX**2 + dY**2))
        if dist < 4:
            return None
        angle = np.degrees(np.arctan2(dY, dX)) - 180
        desired_dist = (1.0 - 0.35 - 0.35) * w
        scale = desired_dist / dist
        eyes_center = (
            int((left_eye[0] + right_eye[0]) // 2),
            int((left_eye[1] + right_eye[1]) // 2),
        )
        M = cv2.getRotationMatrix2D(eyes_center, angle, scale)
        M[0, 2] += w * 0.5 - eyes_center[0]
        M[1, 2] += h * 0.35 - eyes_center[1]
        return cv2.warpAffine(frame_bgr, M, (w, h), flags=cv2.INTER_CUBIC)

    # -- matching -----------------------------------------------------------
    def _blur_reduction(self, img):
        if not self.cfg["blur_confidence_filter"]:
            return 0.0
        variance = cv2.Laplacian(img, cv2.CV_64F).var()
        if variance < 120:
            return 0.06
        if variance < 160:
            return 0.04
        if variance < 200:
            return 0.02
        if variance < 250:
            return 0.01
        return 0.0

    def classify(self, face_crop_bgr, landmarks):
        """Return (label, score) or None. Same math as frigate classify()."""
        if not self.mean_embs:
            return None
        aligned = self._align_by_landmarks(face_crop_bgr, landmarks)
        if aligned is None:
            return None
        embedding = self.embedder([aligned])[0].squeeze()
        score, label = 0.0, ""
        for name, mean_emb in self.mean_embs.items():
            cos = float(
                np.dot(embedding, mean_emb)
                / (np.linalg.norm(embedding) * np.linalg.norm(mean_emb))
            )
            conf = similarity_to_confidence(cos, median=0.5, range_width=0.6)
            if conf > score:
                score, label = conf, name
        return label, max(0, round(score - self._blur_reduction(face_crop_bgr), 2))


# ---------------------------------------------------------------- archive


def find_segments(recordings_dir, hires_camera, start_epoch, end_epoch):
    """Recorded segment files overlapping the event window.

    A segment starts at its filename timestamp and runs ~10-20 s, so keep
    segments starting in [start-20, end+2]."""
    lo, hi = start_epoch - 20, end_epoch + 2
    found = []
    day_re = re.compile(r"^\d{4}-\d{2}-\d{2}$")
    hour_re = re.compile(r"^\d{2}$")
    seg_re = re.compile(r"^(\d{2})\.(\d{2})\.mp4$")
    for day in sorted(os.listdir(recordings_dir)):
        day_path = os.path.join(recordings_dir, day)
        if not day_re.match(day) or not os.path.isdir(day_path):
            continue
        day_base = datetime.strptime(day, "%Y-%m-%d")
        for hour in sorted(os.listdir(day_path)):
            hour_path = os.path.join(day_path, hour, hires_camera)
            if not hour_re.match(hour) or not os.path.isdir(hour_path):
                continue
            hour_base = day_base.replace(hour=int(hour))
            for seg in sorted(os.listdir(hour_path)):
                m = seg_re.match(seg)
                if not m:
                    continue
                seg_start = hour_base + timedelta(
                    minutes=int(m.group(1)), seconds=int(m.group(2))
                )
                seg_epoch = seg_start.timestamp()
                if seg_epoch >= lo and seg_epoch <= hi:
                    found.append((seg_epoch, os.path.join(hour_path, seg)))
    found.sort()
    return [p for _, p in found]


def extract_frames(ffmpeg, segment, out_dir, fps, max_frames, prefix):
    """Decode hi-res segment to sampled jpgs (downscaled to <=1080p)."""
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        "-i", segment,
        "-vf", f"fps={fps},scale=-2:{MAX_DETECTION_HEIGHT}:flags=bicubic",
        "-frames:v", str(max_frames),
        "-q:v", "3",
        os.path.join(out_dir, f"{prefix}_%03d.jpg"),
    ]
    try:
        subprocess.run(cmd, check=True, timeout=60, capture_output=True)
    except subprocess.CalledProcessError as e:
        log.warning("ffmpeg failed on %s: %s", segment, e.stderr[-200:] if e.stderr else e)
    except subprocess.TimeoutExpired:
        log.warning("ffmpeg timeout on %s", segment)
    return sorted(glob.glob(os.path.join(out_dir, f"{prefix}_*.jpg")))


# ---------------------------------------------------------------- event loop


class Daemon:
    def __init__(self, cfg):
        self.cfg = cfg
        self.api = FrigateAPI(cfg)
        self.pipe = FacePipeline(cfg)
        self.processed = self._load_state()
        os.makedirs(cfg["crops_dir"], exist_ok=True)

    # -- state ----------------------------------------------------------
    def _load_state(self):
        try:
            with open(STATE_FILE) as f:
                return set(json.load(f))
        except Exception:
            return set()

    def _save_state(self):
        try:
            with open(STATE_FILE, "w") as f:
                json.dump(list(self.processed)[-500:], f)
        except Exception as e:
            log.warning("state save failed: %s", e)

    # -- face dir watcher -------------------------------------------------
    def _face_dir_mtime(self):
        latest = 0
        try:
            for root, _, files in os.walk(self.cfg["face_dir"]):
                for name in files:
                    try:
                        latest = max(latest, os.path.getmtime(os.path.join(root, name)))
                    except OSError:
                        pass
        except OSError:
            pass
        return latest

    # -- main event handling ----------------------------------------------
    def handle_event(self, event, watch):
        event_id = event.get("id")
        start = event.get("start_time")
        end = event.get("end_time") or start
        if not start:
            return
        log.info(
            "event %s: %s on %s [%.0f..%.0f]",
            event_id, event.get("label"), event.get("camera"), start, end,
        )

        # wait for archive segments covering the event to be flushed
        deadline = time.time() + self.cfg["segment_wait_timeout"]
        segments = []
        while time.time() < deadline:
            segments = find_segments(
                self.cfg["recordings_dir"], watch["hires_camera"], start, end
            )
            if segments:
                break
            time.sleep(3)
        if not segments:
            log.warning("event %s: no %s segments found", event_id, watch["hires_camera"])
            return

        budget = watch["max_frames"]
        tmp_dir = tempfile.mkdtemp(prefix="faced_")
        best = None  # (score, label, crop, frame)
        n_frames = 0
        n_faces = 0
        try:
            for i, seg in enumerate(segments):
                if budget <= 0:
                    break
                # sample sparsely across the WHOLE segment (a face may appear
                # seconds in), then subsample evenly to the per-segment budget
                per_seg = max(1, budget // max(1, len(segments) - i))
                frames = extract_frames(
                    self.cfg["ffmpeg"], seg, tmp_dir,
                    watch.get("frame_sample_fps", 0.5), 40, f"s{i}",
                )
                if len(frames) > per_seg:
                    idxs = np.linspace(0, len(frames) - 1, per_seg).astype(int)
                    frames = [frames[j] for j in sorted(set(idxs.tolist()))]
                budget -= len(frames)
                n_frames += len(frames)
                for frame in frames:
                    img = cv2.imread(frame)
                    if img is None:
                        continue
                    for (x1, y1, x2, y2, landmarks, _score) in self.pipe.detect_faces(img):
                        n_faces += 1
                        area = (x2 - x1) * (y2 - y1)
                        if area < self.cfg["min_face_area"]:
                            continue
                        crop = img[y1:y2, x1:x2]
                        if crop.size == 0:
                            continue
                        # landmarks are frame coords; classify aligns within
                        # the crop, so shift them into crop-local coords
                        crop_landmarks = landmarks - np.array([x1, y1], dtype=np.float32)
                        res = self.pipe.classify(crop, crop_landmarks)
                        if res is None:
                            continue
                        label, score = res
                        log.debug("event %s face: %s (%.2f)", event_id, label, score)
                        if best is None or score > best[0]:
                            best = (score, label, crop.copy(), frame)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        log.info(
            "event %s: %d segment(s), %d frame(s), %d face(s) detected",
            event_id, len(segments), n_frames, n_faces,
        )
        if best is None:
            log.info("event %s: no face recognized", event_id)
            return

        score, label, crop, _frame = best
        crop_path = os.path.join(self.cfg["crops_dir"], f"{event_id}.jpg")
        cv2.imwrite(crop_path, crop)
        if label == "unknown" or score < self.cfg["unknown_score"]:
            log.info("event %s: best match %s below threshold (%.2f), crop saved", event_id, label, score)
            return

        if self.cfg["write_sub_label"]:
            code, body = self.api.set_sub_label(event_id, label, score)
            log.info(
                "event %s: sub_label=%s score=%.2f -> API %s %s",
                event_id, label, score, code, body,
            )
        else:
            log.info("event %s: sub_label=%s score=%.2f (write disabled)", event_id, label, score)

    def run(self, test_range=None, test_write=False):
        if test_range:
            self._run_test(test_range, test_write)
            return
        watch_by_cam = {w["camera"]: w for w in self.cfg["watch"]}
        # rolling 1h window; dedupe via processed-id set (survives restarts)
        after = time.time() - 3600
        face_mtime = self._face_dir_mtime()
        log.info("daemon started, watching: %s", ", ".join(watch_by_cam))
        while True:
            try:
                after = time.time() - 3600  # rolling 1h window
                if self._face_dir_mtime() != face_mtime:
                    log.info("face dir changed, rebuilding embeddings")
                    self.pipe.reload_faces()
                    face_mtime = self._face_dir_mtime()
                for cam, watch in watch_by_cam.items():
                    for label in watch.get("labels", ["person"]):
                        events = self.api.get_events(cam, label, after=after)
                        for ev in events:
                            eid = ev.get("id")
                            if eid in self.processed or ev.get("in_progress"):
                                continue
                            if not ev.get("end_time"):
                                continue  # event still open
                            self.processed.add(eid)
                            self.handle_event(ev, watch)
                self._save_state()
            except KeyboardInterrupt:
                raise
            except Exception as e:
                log.exception("loop error: %s", e)
            time.sleep(self.cfg["poll_interval"])

    def _run_test(self, test_range, test_write):
        """Process an archive time range as one synthetic event (no API write
        unless test_write). Range: 'START,EPOCH' or 'HH:MM-HH:MM' today."""
        start, end = test_range
        watch = self.cfg["watch"][0]
        synthetic = {
            "id": f"test-{int(start)}",
            "camera": watch["camera"],
            "label": "person",
            "start_time": start,
            "end_time": end,
        }
        old_write = self.cfg["write_sub_label"]
        self.cfg["write_sub_label"] = test_write
        try:
            self.handle_event(synthetic, watch)
        finally:
            self.cfg["write_sub_label"] = old_write


def parse_args():
    p = argparse.ArgumentParser(description="Frigate hi-res face daemon")
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--test", metavar="START,END",
                   help="one-shot: process epoch range START,END from archive")
    p.add_argument("--test-write", action="store_true",
                   help="with --test: also write sub_label to the (fake) event")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = load_config(args.config)
    if args.test:
        parts = args.test.split(",")
        daemon = Daemon(cfg)
        daemon._run_test((float(parts[0]), float(parts[1])), args.test_write)
        return
    daemon = Daemon(cfg)
    daemon.run()


if __name__ == "__main__":
    main()
