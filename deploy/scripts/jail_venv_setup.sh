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

NCNN_WHEEL="${NCNN_WHEEL:-/tmp/wheels/ncnn-1.0.20261221-cp312-cp312-freebsd_15_1_release_p8_amd64.whl}"
NCNN_WHEEL_SHA256="${NCNN_WHEEL_SHA256-28bd313bbb995e5f633ce7e145596e8ec5432bd6db26a80d79b8019e0b2b3192}"
SHERPA_WHEEL="${SHERPA_WHEEL:-}"
SHERPA_WHEEL_SHA256="${SHERPA_WHEEL_SHA256-dee14fdfb8b27b67b225a8501d477d9127031be1f10e8eab7b66acaf00d047ba}"
WHEELS_DIR="${WHEELS_DIR:-/root/wheels}"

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

sha256_file() {
    if command -v sha256 >/dev/null 2>&1; then
        sha256 -q "$1"
    elif command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        echo "ERROR: neither sha256 nor sha256sum is available" >&2
        return 1
    fi
}

verify_sha256() {
    path=$1
    expected=$2
    actual=$(sha256_file "$path")
    if [ "$actual" != "$expected" ]; then
        echo "ERROR: SHA256 mismatch for $path: expected $expected, got $actual" >&2
        return 1
    fi
    echo "SHA256 OK: $path"
}

echo "=== START $(date) ==="
echo "REPO_DIR=$REPO_DIR"
echo "VENV=$VENV"

[ -d "$REPO_DIR/frigate" ] || { echo "ERROR: repo not found: $REPO_DIR/frigate" >&2; exit 1; }
[ -d "$STUBS_DIR" ] || { echo "ERROR: stubs directory not found: $STUBS_DIR" >&2; exit 1; }
[ -f "$NCNN_WHEEL" ] || { echo "ERROR: ncnn wheel not found: $NCNN_WHEEL" >&2; exit 1; }
verify_sha256 "$NCNN_WHEEL" "$NCNN_WHEEL_SHA256"

if [ -z "$SHERPA_WHEEL" ]; then
    matches=0
    for candidate in "$WHEELS_DIR"/sherpa_onnx-*-freebsd_*.whl; do
        [ -f "$candidate" ] || continue
        matches=$((matches + 1))
        SHERPA_WHEEL=$candidate
    done
    if [ "$matches" -ne 1 ]; then
        echo "ERROR: expected exactly one sherpa_onnx wheel in $WHEELS_DIR (set SHERPA_WHEEL)" >&2
        exit 1
    fi
fi
[ -f "$SHERPA_WHEEL" ] || { echo "ERROR: sherpa_onnx wheel not found: $SHERPA_WHEEL" >&2; exit 1; }
verify_sha256 "$SHERPA_WHEEL" "$SHERPA_WHEEL_SHA256"

if [ ! -d "$VENV" ]; then
    "$PYTHON" -m venv --system-site-packages "$VENV"
fi
VP="$VENV/bin"
"$VP/python" --version
"$VP/pip" install --upgrade \
    "pip==$PIP_VERSION" \
    "setuptools==$SETUPTOOLS_VERSION" \
    "wheel==$WHEEL_VERSION"

# pydantic v2 (pure python); compiled core = pkg py312-pydantic-core from system site-packages
"$VP/pip" install --no-deps 'pydantic==2.14.4'
# pure-python deps not available in pkg
"$VP/pip" install \
    'norfair==2.3.0' \
    'ws4py==0.5.1' \
    'titlecase==2.4.1' \
    'starlette-context==0.4.0' \
    'onvif-zeep-async==4.0.4'
# wheels built natively in the jail
"$VP/pip" install "$NCNN_WHEEL"
"$VP/pip" install --no-deps "$SHERPA_WHEEL"

# generated version file for the real importable package
printf 'VERSION = "%s"\n' "$FRIGATE_VERSION" > "$REPO_DIR/frigate/frigate/version.py"

# stubs for modules absent from pkg (transformers, tflite_runtime, ai_edge_litert, faster_whisper, sherpa_onnx)
SP=$("$VP/python" -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
echo "SP=$SP"
cp -R "$STUBS_DIR"/. "$SP/"
# the real sherpa_onnx wheel installs the package directory; remove the stub
if [ ! -d "$SP/sherpa_onnx" ]; then
    echo "ERROR: real sherpa_onnx package is missing in $SP" >&2
    exit 1
fi
rm -f "$SP/sherpa_onnx.py"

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
assert hasattr(sherpa_onnx, 'OnlineRecognizer'), 'sherpa_onnx stub? real wheel missing'
import norfair, ws4py, titlecase, starlette_context, onvif_zeep_async
print('core deps OK')
EOF

"$VP/python" - <<'EOF'
import frigate
import frigate.version
assert frigate.__file__ and frigate.__file__.endswith('/frigate/__init__.py'), frigate.__file__
print('frigate pkg OK', frigate.__file__, frigate.version.VERSION)
EOF

echo "=== DONE $(date) ==="
