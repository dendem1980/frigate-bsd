#!/bin/sh
# Полная матрица бенчей детекторов, строго последовательно (60 кадров 640x640
# с клипа камеры doroga; для 320 — cv2.resize INTER_AREA).
# Результат каждого прогона: строка RESULT {json} в stdout; полный лог /tmp/bench_full.log.
VP=/usr/local/frigate-venv/bin/python3
FULL=/tmp/bench_full.log
: > $FULL
run() {
  desc="$*"
  echo "--- RUN $desc ---"
  tmp=/tmp/_run_out.log
  "$@" > $tmp 2>&1
  rc=$?
  grep -a "RESULT\|Traceback\|Error\|FAIL" $tmp | tail -5
  cat $tmp >> $FULL
  echo "RC=$rc"
}
M=/usr/local/share/frigate/models

for th in 1 4; do run $VP /tmp/bench_tfl.py $th; done
for sz in t s m c; do
  for th in 1 4; do run $VP /tmp/bench_ncnn.py $sz $th; done
done
for sz in t s m c; do
  for th in 1 4; do
    run $VP /tmp/bench_320.py onnx $M/yolov9${sz}-v22-320.onnx $M/dbro-labels18.txt 320 $th dbro-${sz}
    run $VP /tmp/bench_320.py openvino $M/yolov9${sz}-v22-320.onnx $M/dbro-labels18.txt 320 $th dbro-${sz}
    run $VP /tmp/bench_320.py onnx $M/yolov9${sz}-dyn.onnx $M/labelmap.txt 320 $th v11-${sz}
    run $VP /tmp/bench_320.py openvino $M/yolov9${sz}-dyn.onnx $M/labelmap.txt 320 $th v11-${sz}
  done
done
echo "MATRIX_ALL_DONE"
