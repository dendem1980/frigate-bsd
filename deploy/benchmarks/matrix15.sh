#!/bin/sh
# Matrix bench inside jail 109 on .15: 5 configs x threads {1,4,6} x 7 videos
VENV=python3
D=/tmp/bench15
M=$D/models
F=$D/frames320
TFL=/tmp/conv9/out
LOG=$D/matrix15_results.jsonl
: > $LOG
VIDEOS="ultralytics_ci_demo kitti-inference-vid dashboard_sample ground-vehicles-airport parking-management-compressed People-counting-compressed birds-track-compressed"
nframes() {
  case "$1" in
    ultralytics_ci_demo) echo 62 ;;
    *) echo 90 ;;
  esac
}
for T in 1 4 6; do
  for V in $VIDEOS; do
    export BENCH_FRAMES=$F/$V.raw
    export BENCH_NFRAMES=$(nframes $V)
    echo "### video=$V threads=$T $(date +%H:%M:%S)" >&2
    $VENV $D/bench_onnx2.py $M/yolov9t-v22-best_320.onnx        $M/dbro-labels18.txt 320 $T "dbro_onnx_fp32_t$T"     >> $LOG 2>/dev/null
    $VENV $D/bench_onnx2.py $M/yolov9t-v22-best_320_fp16.onnx   $M/dbro-labels18.txt 320 $T "dbro_onnx_fp16_t$T"     >> $LOG 2>/dev/null
    $VENV $D/bench_tfl2.py  $TFL/yolov9t-v22-best_320_float32.tflite $M/dbro-labels18.txt $T "dbro_tfl_fp32_t$T" raw255 >> $LOG 2>/dev/null
    $VENV $D/bench_tfl2.py  $TFL/yolov9t-v22-best_320_float16.tflite $M/dbro-labels18.txt $T "dbro_tfl_fp16_t$T" raw255 >> $LOG 2>/dev/null
    $VENV $D/bench_tfl2.py  $M/ssdlite_mobiledet_coco_qat_postprocess.tflite $M/labelmap-coco80.txt $T "mobiledet_t$T" mobiledet >> $LOG 2>/dev/null
  done
done
echo "MATRIX15 DONE $(date +%H:%M:%S) lines=$(grep -c RESULT $LOG)" >&2