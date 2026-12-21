#!/bin/sh
# Install frigate runtime deps in jail from pkg. Log to /tmp/deps_install.log
exec >> /tmp/deps_install.log 2>&1
echo "=== START $(date) ==="
echo "--- deps of py312-fastapi (check pydantic version) ---"
pkg rquery '%n-%v depends on: %dd' py312-fastapi
pkg install -y \
  ffmpeg \
  py312-opencv-python-headless py312-av py312-pillow py312-scipy \
  py312-pydantic-core py312-ciso8601 py312-rapidfuzz py312-shapely py312-pyclipper \
  py312-peewee py312-peewee_migrate py312-prometheus-client \
  py312-aiohttp py312-cryptography py312-websockets py312-uvloop py312-httptools \
  py312-pytz py312-psutil py312-requests py312-pyyaml py312-orjson py312-msgpack \
  py312-pandas py312-pyzmq py312-setproctitle py312-ruamel.yaml py312-tzlocal \
  py312-unidecode py312-click py312-aiofiles py312-starlette py312-fastapi \
  py312-uvicorn py312-slowapi py312-joserfc py312-pathvalidate py312-markupsafe \
  py312-multipart py312-zeep py312-py3nvml \
  py312-onnxruntime py312-librosa py312-soundfile py312-paho-mqtt \
  nginx
echo "=== main pkg install exit=$? $(date) ==="
pkg install -y go
echo "=== go install exit=$? $(date) ==="
echo "=== DONE $(date) ==="
