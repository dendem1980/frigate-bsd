#!/bin/sh
set -x
exec >> /tmp/venv_setup.log 2>&1
echo "=== START $(date) ==="
VENV=/usr/local/frigate-venv
[ -d $VENV ] || python3.12 -m venv --system-site-packages $VENV
VP=$VENV/bin
$VP/python --version
$VP/pip install --upgrade pip setuptools wheel || exit 1
# pydantic v2 (pure python); compiled core = pkg py312-pydantic-core from system site-packages
$VP/pip install --no-deps 'pydantic==2.14.*' || exit 1
# pure-python deps not available/needed as exact pins (small, stable)
$VP/pip install --no-deps \
  'norfair==2.3.0' \
  'ws4py==0.5.1' \
  'titlecase==2.4.1' \
  'filterpy==1.4.5' \
  'rich==14.3.4' \
  'zeep==4.3.3' \
  'pywebpush==2.5.0' \
  'py-vapid==1.9.6' \
  'http-ece==1.2.3' || exit 1
# generated version file
REPO_DIR="${REPO_DIR:-/root/frigate-bsd}"
echo 'VERSION = "0.18.3"' > "$REPO_DIR/frigate/version.py"
# stubs for modules absent from pkg (only when stub dir is provided)
SP=$($VP/python -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
echo "SP=$SP"
if [ -d /tmp/stubs ] && ls /tmp/stubs/* >/dev/null 2>&1; then
  cp -r /tmp/stubs/* $SP/
fi
ls $SP | grep -E 'transformers|tflite|ai_edge|faster_whisper' || true
# core import smoke
export PYTHONPATH="${REPO_DIR:-/root/frigate-bsd}"
$VP/python - <<'PY'
import pydantic, cv2, numpy
print('pydantic', pydantic.VERSION)
print('cv2', cv2.__version__)
print('numpy', numpy.__version__)
import fastapi, starlette, uvicorn
print('fastapi', fastapi.__version__, 'starlette', starlette.__version__)
import peewee, aiohttp, cryptography, websockets, uvloop, httptools
import onnxruntime, librosa, soundfile, av
import norfair, ws4py, titlecase
print('core deps OK')
PY
echo "=== core import exit=$? ==="
$VP/python -c "import frigate; print('frigate pkg OK', frigate.__file__)"
echo "=== frigate import exit=$? ==="
echo "=== DONE $(date) ==="
