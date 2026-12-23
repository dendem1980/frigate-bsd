#!/bin/sh
# Create/update the Frigate venv inside the jail with pinned dependencies.
# Paths and versions can be overridden through the environment.
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_DIR="${REPO_DIR:-$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)}"
DEPLOY_DIR="$REPO_DIR/deploy"
VENV="${VENV:-/usr/local/frigate-venv}"
PYTHON="${PYTHON:-python3.12}"
STUBS_DIR="${STUBS_DIR:-$DEPLOY_DIR/stubs}"
LOG_FILE="${LOG_FILE:-/tmp/venv_setup.log}"
FRIGATE_VERSION="${FRIGATE_VERSION:-0.18.3}"
PIP_VERSION="${PIP_VERSION:-26.3.1}"
SETUPTOOLS_VERSION="${SETUPTOOLS_VERSION:-84.2.1}"
WHEEL_VERSION="${WHEEL_VERSION:-0.48.0}"

mkdir -p "$(dirname "$LOG_FILE")" "$(dirname "$VENV")"
exec 3>&2
exec >>"$LOG_FILE" 2>&1

cleanup() {
    rc=$?
    if [ "$rc" -ne 0 ]; then
        echo "=== FAILED rc=$rc $(date) ==="
        echo "--- last 30 log lines ($LOG_FILE) ---" >&3
        tail -n 30 "$LOG_FILE" >&3
    else
        echo "venv setup completed successfully (log: $LOG_FILE)" >&3
    fi
    exit "$rc"
}
trap cleanup EXIT

echo "=== START $(date) ==="
echo "REPO_DIR=$REPO_DIR"
echo "VENV=$VENV"

[ -d "$REPO_DIR/frigate" ] || { echo "ERROR: repo not found: $REPO_DIR/frigate" >&2; exit 1; }
[ -d "$STUBS_DIR" ] || { echo "ERROR: stubs directory not found: $STUBS_DIR" >&2; exit 1; }

if [ ! -d "$VENV" ]; then
    "$PYTHON" -m venv --system-site-packages "$VENV"
fi
VP="$VENV/bin"
"$VP/python" --version
"$VP/pip" install --upgrade \
    "pip==$PIP_VERSION" \
    "setuptools==$SETUPTOOLS_VERSION" \
    "wheel==$WHEEL_VERSION"

# Pure-python packages that are not provided by pkg/system.
# Transitive requirements are supplied by the system site-packages
# (numpy, scipy, matplotlib, pygments, markdown-it-py, etc.).
"$VP/pip" install --no-deps \
    'norfair==2.3.0' \
    'ws4py==0.5.1' \
    'titlecase==2.4.1' \
    'onvif-zeep-async==4.0.4' \
    'filterpy==1.4.5' \
    'rich==14.3.4' \
    'zeep==4.3.3' \
    'pywebpush==2.5.0' \
    'py-vapid==1.9.6' \
    'http-ece==1.2.3'

# generated version file for the real importable package
printf 'VERSION = "%s"\n' "$FRIGATE_VERSION" > "$REPO_DIR/frigate/frigate/version.py"

# Stubs are installed only when the real module is absent.
# sherpa_onnx has no stub: the real py312-sherpa-onnx package is required.
SP=$("$VP/python" -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
echo "SP=$SP"
for name in transformers tflite_runtime ai_edge_litert faster_whisper; do
    if ! "$VP/python" -c "import $name" >/dev/null 2>&1; then
        if [ ! -d "$STUBS_DIR/$name" ] && [ ! -f "$STUBS_DIR/$name.py" ]; then
            echo "ERROR: stub for $name not found in $STUBS_DIR" >&2
            exit 1
        fi
        cp -R "$STUBS_DIR/$name" "$SP/"
    fi
done

# core import smoke test
export PYTHONPATH="$REPO_DIR/frigate"
export NCNN_FORCE_CPU=1
"$VP/python" - <<'EOF'
import pydantic, cv2, numpy, ncnn
print('pydantic', pydantic.VERSION)
print('cv2', cv2.__version__)
print('numpy', numpy.__version__)
import fastapi, starlette, uvicorn
print('fastapi', fastapi.__version__, 'starlette', starlette.__version__)
import peewee, aiohttp, cryptography, websockets, uvloop, httptools
import onnxruntime, librosa, soundfile, av
import sherpa_onnx
assert hasattr(sherpa_onnx, 'OnlineRecognizer'), 'sherpa_onnx real package missing'
import norfair, ws4py, titlecase, starlette_context, onvif_zeep_async
import regex, filelock, pywebpush, py_vapid, http_ece, zeep, rich, filterpy
print('core deps OK')
EOF

"$VP/python" - <<'EOF'
import frigate
import frigate.version
assert frigate.__file__ and frigate.__file__.endswith('/frigate/__init__.py'), frigate.__file__
print('frigate pkg OK', frigate.__file__, frigate.version.VERSION)
EOF

echo "=== DONE $(date) ==="
