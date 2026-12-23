#!/bin/sh
# Install frigate runtime deps in the jail from pkg.
# Override LOG_FILE or PKG_REPO to keep the log elsewhere or select a repo.
set -eu

LOG_FILE="${LOG_FILE:-/tmp/deps_install.log}"
mkdir -p "$(dirname "$LOG_FILE")"
exec 3>&2
exec >>"$LOG_FILE" 2>&1

cleanup() {
    rc=$?
    if [ "$rc" -ne 0 ]; then
        echo "=== FAILED rc=$rc $(date) ==="
        echo "--- last 30 log lines ($LOG_FILE) ---" >&3
        tail -n 30 "$LOG_FILE" >&3
    else
        echo "dependencies installed successfully (log: $LOG_FILE)" >&3
    fi
    exit "$rc"
}
trap cleanup EXIT

log() {
    echo "$*"
}

log "=== START $(date) ==="
if [ -n "${PKG_REPO:-}" ]; then
    log "pkg repo: $PKG_REPO"
    PKG_REPO_ARGS="-r $PKG_REPO"
else
    log "pkg repo: configured default"
    PKG_REPO_ARGS=""
fi

# shellcheck disable=SC2086
if ! pkg $PKG_REPO_ARGS rquery '%n-%v depends on: %dd' py312-fastapi; then
    log "WARN: pkg rquery py312-fastapi failed"
fi

# shellcheck disable=SC2086
pkg $PKG_REPO_ARGS install -y \
  ffmpeg \
  py312-opencv-python-headless py312-av py312-pillow py312-scipy \
  py312-pydantic-core py312-pydantic2 \
  py312-starlette-context py312-regex py312-filelock \
  py312-matplotlib py312-pygments py312-markdown-it-py \
  py312-ciso8601 py312-rapidfuzz py312-shapely py312-pyclipper \
  py312-peewee py312-peewee_migrate py312-prometheus-client \
  py312-aiohttp py312-cryptography py312-websockets py312-uvloop py312-httptools \
  py312-pytz py312-psutil py312-requests py312-pyyaml py312-orjson py312-msgpack \
  py312-pandas py312-pyzmq py312-setproctitle py312-ruamel.yaml py312-tzlocal \
  py312-unidecode py312-click py312-aiofiles py312-starlette py312-fastapi \
  py312-uvicorn py312-slowapi py312-joserfc py312-pathvalidate py312-markupsafe \
  py312-multipart py312-zeep py312-py3nvml \
  py312-onnxruntime py312-librosa py312-soundfile py312-paho-mqtt \
  py312-attrs py312-isodate py312-lxml py312-platformdirs \
  py312-requests-toolbelt py312-requests-file py312-packaging \
  py312-yarl py312-httpx \
nginx
# shellcheck disable=SC2086
pkg $PKG_REPO_ARGS install -y go

# py312-sherpa-onnx is provided by the local port (not in the default repo).
REPO_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
if ! pkg info -e py312-sherpa-onnx >/dev/null 2>&1; then
    log "py312-sherpa-onnx missing; installing from deploy/ports/audio/py-sherpa-onnx"
    make -C "$REPO_DIR/deploy/ports/audio/py-sherpa-onnx" install
fi

# onvif-zeep-async is provided by the local port (not in the default repo).
if ! pkg info -e py312-onvif-zeep-async >/dev/null 2>&1; then
    log "py312-onvif-zeep-async missing; installing from deploy/ports/net/py-onvif-zeep-async"
    make -C "$REPO_DIR/deploy/ports/net/py-onvif-zeep-async" install
fi

log "=== DONE $(date) ==="
