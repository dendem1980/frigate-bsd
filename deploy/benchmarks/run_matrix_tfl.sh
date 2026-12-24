#!/bin/sh
# TFLite CPU bench matrix (ai_edge_litert / XNNPACK, 60 frames).
# Env: BENCH_DIR (default /tmp/opencode/bench9), BENCH_PY, BENCH_MODELS.
set -e
D=${BENCH_DIR:-/tmp/opencode/bench9}
PY=${BENCH_PY:-/usr/local/frigate-venv/bin/python3}
M=${BENCH_MODELS:-$D/models}
LM=$M/dbro-labels18.txt
cd "$D"
echo "start: $(date)"
for V in float32 float16 w8 i8; do
  F=$M/yolov9t-v22-best_320_$V.tflite
  [ -f "$F" ] || continue
  for T in 1 4; do
    $PY bench_tfl.py "$F" $LM $T tfl_dbro_t_320_${V}_t$T
  done
done
echo "done: $(date)"