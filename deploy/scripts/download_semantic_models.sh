#!/bin/sh
# Скачивание моделей semantic search (jinav2) для Frigate 0.18.
# Без pip: curl + tokenizer через уже установленный py312-transformers из pkg.
#
# Использование: sh download_semantic_models.sh [CONFIG_DIR]
# По умолчанию CONFIG_DIR=/config.
set -e
CONFIG_DIR="${1:-/config}"
VENV_PY="${VENV_PY:-/usr/local/frigate-venv/bin/python3}"
D="$CONFIG_DIR/model_cache/jinaai/jina-clip-v2"
B=https://huggingface.co/jinaai/jina-clip-v2/resolve/main

mkdir -p "$D/tokenizer"

# unified ONNX-модель (small = quantized; large = model_fp16.onnx ~1.7GB)
if [ ! -f "$D/model_quantized.onnx" ]; then
  echo "downloading model_quantized.onnx (874 MB)..."
  curl -sL -o "$D/model_quantized.onnx" "$B/onnx/model_quantized.onnx"
fi
curl -sfL -o "$D/preprocessor_config.json" "$B/preprocessor_config.json"

# tokenizer: frigate грузит его через
# AutoTokenizer.from_pretrained("jinaai/jina-clip-v2", cache_dir=$D/tokenizer),
# поэтому нужен HF-cache layout внутри $D/tokenizer + плоские файлы.
"$VENV_PY" << EOF
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(
    "jinaai/jina-clip-v2",
    trust_remote_code=True,
    cache_dir="$D/tokenizer",
    clean_up_tokenization_spaces=True,
)
tok.save_pretrained("$D/tokenizer")
print("tokenizer saved:", type(tok).__name__)
EOF

ls -la "$D"
echo "Готово. В config.yaml: semantic_search: {enabled: true, model: jinav2, model_size: small}"