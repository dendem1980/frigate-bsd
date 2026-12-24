#!/bin/sh
# YOLO26 separate matrix on .9: 4 configs x 3 threads x 9 videos, frames 640x640
VENV=/usr/local/frigate-venv/bin/python3
D=/tmp/opencode/bench9
M=$D/models
F=$D/frames640
LOG=$D/matrix9_yolo26_results.jsonl
: > $LOG
VIDEOS="ultralytics_ci_demo kitti-inference-vid dashboard_sample ground-vehicles-airport parking-management-compressed People-counting-compressed birds-track-compressed goose_swimming chicken_hypnosis"
for T in 1 4 6; do
  for V in $VIDEOS; do
    export BENCH_FRAMES=$F/$V.raw
    export BENCH_NFRAMES=90
    [ "$V" = "ultralytics_ci_demo" ] && export BENCH_NFRAMES=62
    echo "### video=$V threads=$T $(date +%H:%M:%S)" >&2
    $VENV $D/bench_yolo26.py $M/yolo26n.onnx      $M/labelmap-coco80.txt 640 $T "yolo26n_onnx_fp32_t$T" >> $LOG 2>/dev/null
    $VENV $D/bench_yolo26.py $M/yolo26n_fp16.onnx $M/labelmap-coco80.txt 640 $T "yolo26n_onnx_fp16_t$T" >> $LOG 2>/dev/null
    $VENV $D/bench_yolo26.py $M/yolo26s.onnx      $M/labelmap-coco80.txt 640 $T "yolo26s_onnx_fp32_t$T" >> $LOG 2>/dev/null
    $VENV $D/bench_yolo26.py $M/yolo26s_fp16.onnx $M/labelmap-coco80.txt 640 $T "yolo26s_onnx_fp16_t$T" >> $LOG 2>/dev/null
  done
done
echo "YOLO26_9 DONE lines=$(grep -c RESULT $LOG)" >&2