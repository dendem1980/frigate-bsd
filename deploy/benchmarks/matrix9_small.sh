#!/bin/sh
# Small model (yolov9s-v22-320) matrix on .9: 2 configs x 3 threads x 9 videos
VENV=/usr/local/frigate-venv/bin/python3
D=/tmp/opencode/bench9
M=$D/models
F=$D/frames320
LOG=$D/matrix9_small_results.jsonl
: > $LOG
VIDEOS="ultralytics_ci_demo kitti-inference-vid dashboard_sample ground-vehicles-airport parking-management-compressed People-counting-compressed birds-track-compressed goose_swimming chicken_hypnosis"
for T in 1 4 6; do
  for V in $VIDEOS; do
    export BENCH_FRAMES=$F/$V.raw
    export BENCH_NFRAMES=90
    [ "$V" = "ultralytics_ci_demo" ] && export BENCH_NFRAMES=62
    echo "### video=$V threads=$T $(date +%H:%M:%S)" >&2
    $VENV $D/bench_onnx2.py $M/yolov9s-v22-320.onnx      $M/dbro-labels18.txt 320 $T "small_onnx_fp32_t$T" >> $LOG 2>/dev/null
    $VENV $D/bench_onnx2.py $M/yolov9s-v22-320_fp16.onnx $M/dbro-labels18.txt 320 $T "small_onnx_fp16_t$T" >> $LOG 2>/dev/null
  done
done
echo "SMALL9 DONE lines=$(grep -c RESULT $LOG)" >&2