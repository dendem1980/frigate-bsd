#!/bin/sh
# ONNX CPU bench matrix (60 frames, honest intra_op threads).
# Env: BENCH_DIR (default /tmp/opencode/bench9), BENCH_PY (frigate venv python),
#      BENCH_MODELS (dir with onnx models + label files).
set -e
D=${BENCH_DIR:-/tmp/opencode/bench9}
PY=${BENCH_PY:-/usr/local/frigate-venv/bin/python3}
M=${BENCH_MODELS:-$D/models}
LM18=$M/dbro-labels18.txt
cd "$D"
echo "start: $(date)"
$PY bench_onnx.py $M/yolov9t-v22-best_320.onnx        $LM18 320 1 onnx_dbro_t_320_t1
$PY bench_onnx.py $M/yolov9t-v22-best_320.onnx        $LM18 320 4 onnx_dbro_t_320_t4
$PY bench_onnx.py $M/yolov9t-v22-best_320_fp16.onnx   $LM18 320 1 onnx_dbro_t_320_fp16_t1
$PY bench_onnx.py $M/yolov9t-v22-best_320_fp16.onnx   $LM18 320 4 onnx_dbro_t_320_fp16_t4
echo "done: $(date)"