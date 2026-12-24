#!/bin/sh
# Animal videos matrix on .9: 2 videos x 5 configs x threads {1,4,6}
VENV=/usr/local/frigate-venv/bin/python3
D=/tmp/opencode/bench9
M=$D/models
F=$D/frames320
LOG=$D/matrix9_anim_results.jsonl
: > $LOG
for T in 1 4 6; do
  for V in goose_swimming chicken_hypnosis; do
    export BENCH_FRAMES=$F/$V.raw
    export BENCH_NFRAMES=90
    echo "### video=$V threads=$T $(date +%H:%M:%S)" >&2
    $VENV $D/bench_onnx2.py $M/yolov9t-v22-best_320.onnx        $M/dbro-labels18.txt 320 $T "dbro_onnx_fp32_t$T"     >> $LOG 2>/dev/null
    $VENV $D/bench_onnx2.py $M/yolov9t-v22-best_320_fp16.onnx   $M/dbro-labels18.txt 320 $T "dbro_onnx_fp16_t$T"     >> $LOG 2>/dev/null
    $VENV $D/bench_tfl2.py  $M/yolov9t-v22-best_320_float32.tflite $M/dbro-labels18.txt $T "dbro_tfl_fp32_t$T" raw255 >> $LOG 2>/dev/null
    $VENV $D/bench_tfl2.py  $M/yolov9t-v22-best_320_float16.tflite $M/dbro-labels18.txt $T "dbro_tfl_fp16_t$T" raw255 >> $LOG 2>/dev/null
    $VENV $D/bench_tfl2.py  $M/ssdlite_mobiledet_coco_qat_postprocess.tflite $M/labelmap-coco80.txt $T "mobiledet_t$T" mobiledet >> $LOG 2>/dev/null
  done
done
echo "ANIM9 DONE lines=$(grep -c RESULT $LOG)" >&2