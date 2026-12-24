#!/bin/sh
set -x
exec >> /tmp/venv_setup.log 2>&1
echo "=== START $(date) ==="
VENV=/usr/local/frigate-venv
[ -d $VENV ] || python3.12 -m venv --system-site-packages $VENV
VP=$VENV/bin
$VP/python --version
$VP/pip install --upgrade pip setuptools wheel || exit 1
# pydantic v2 (pure python); compiled core = pkg py312-pydantic-core 2.50.5 from system site-packages
$VP/pip install --no-deps 'pydantic==2.14.*' || exit 1
# pure-python deps not available in pkg
$VP/pip install 'norfair==2.3.*' 'ws4py==0.5.*' 'titlecase==2.4.*' 'starlette-context==0.4.*' 'onvif-zeep-async==4.0.*' || exit 1
# ncnn wheel (built natively in jail)
$VP/pip install /tmp/wheels/ncnn-1.0.20261221-cp312-cp312-freebsd_15_1_release_p8_amd64.whl || exit 1
# sherpa_onnx comes from the system pkg py312-sherpa-onnx (visible via
#  --system-site-packages); the old locally-built cp312 wheel that shadowed
#  it in the venv was removed.
# generated version file
echo 'VERSION = "0.18.3"' > /root/frigate-bsd/frigate/version.py
# stubs only for modules with no FreeBSD implementation at all:
#  faster_whisper (adapter over openai-whisper/torch; torch absent by design)
#  transformers  (jina embeddings only; unused in current config)
# tflite_runtime and ai_edge_litert are NOT stubbed anymore: frigate's
#  "try tflite_runtime except ai_edge_litert" imports resolve to the system
#  pkg py312-ai-edge-litert (a stub would silently shadow the real package).
SP=$($VP/python -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
echo "SP=$SP"
cp -r /tmp/stubs/faster_whisper /tmp/stubs/transformers $SP/
ls $SP | grep -E 'transformers|tflite|ai_edge|faster_whisper|sherpa'
# core import smoke
export PYTHONPATH=/root/frigate-bsd NCNN_FORCE_CPU=1
$VP/python - <<'EOF'
import pydantic, cv2, numpy, ncnn
print('pydantic', pydantic.VERSION)
print('cv2', cv2.__version__)
print('numpy', numpy.__version__)
import fastapi, starlette, uvicorn
print('fastapi', fastapi.__version__, 'starlette', starlette.__version__)
import peewee, aiohttp, cryptography, websockets, uvloop, httptools
import onnxruntime, librosa, soundfile, av
import sherpa_onnx
assert hasattr(sherpa_onnx, 'OnlineRecognizer'), 'sherpa_onnx broken (system pkg?)'
import norfair, ws4py, titlecase, starlette_context, onvif_zeep_async
print('core deps OK')
EOF
echo "=== core import exit=$? ==="
$VP/python -c "import frigate; print('frigate pkg OK', frigate.__file__)"
echo "=== frigate import exit=$? ==="
echo "=== DONE $(date) ==="
